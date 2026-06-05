#!/usr/bin/env python3
"""
高收益选股预测系统
- 模型: ImprovedStockTransformer + LambdaRank 损失
- 风控: 4维市场信号 + 波动率过滤 + 质量加分 + 不等权分配
- 输入: data/train_updated.csv
- 输出: Top 5 股票 + 权重
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code', 'src'))

import torch, joblib, numpy as np, pandas as pd
import multiprocessing as mp
from tqdm import tqdm

from train import _build_label_and_clean, feature_cloums_map
from train_v3 import (fillna_by_stock, add_cross_sectional_features,
                       ImprovedStockTransformer, compute_risk_mask)
from utils import engineer_features_158plus39

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model', 'v3_disk')
DATA_FILE = os.path.join(os.path.dirname(__file__), 'data', 'train_updated.csv')


class Predictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        with open(os.path.join(MODEL_DIR, 'config.json')) as f:
            self.cfg = json.load(f)
        self.features = self.cfg['feature_list']
        self.num_stocks = self.cfg['num_stocks']
        self.stockid2idx = self.cfg['stockid2idx']
        self.seq_len = self.cfg['sequence_length']
        self.fc_orig = [c for c in feature_cloums_map['158+39'] if c != 'instrument']

        self.scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        self.model = ImprovedStockTransformer(
            len(self.features), self.cfg, self.num_stocks
        ).to(self.device)
        self.model.load_state_dict(torch.load(
            os.path.join(MODEL_DIR, 'best_model.pth'), map_location=self.device
        ))
        self.model.eval()

        self.raw = None
        self.processed = None

    def load_data(self):
        self.raw = pd.read_csv(DATA_FILE, dtype={'股票代码': str})
        self.raw['日期'] = pd.to_datetime(self.raw['日期'])

        df = self.raw.sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g.reset_index(drop=True) for _, g in
                  df.groupby('股票代码', sort=False) if len(g) >= self.seq_len + 10]

        with mp.Pool(min(6, mp.cpu_count())) as pool:
            plist = list(tqdm(pool.imap(engineer_features_158plus39, groups),
                             total=len(groups), desc='特征工程'))
        p = pd.concat(plist).reset_index(drop=True)
        p['instrument'] = p['股票代码'].map(self.stockid2idx)
        p = p.dropna(subset=['instrument'])
        p['instrument'] = p['instrument'].astype(np.int64)
        p['日期'] = pd.to_datetime(p['日期'])
        p = _build_label_and_clean(p, drop_small_open=False)
        p[self.fc_orig] = p[self.fc_orig].replace([np.inf, -np.inf], np.nan)
        p = fillna_by_stock(p, self.fc_orig)
        p = add_cross_sectional_features(p, self.fc_orig)

        available = [f for f in self.features if f in p.columns]
        p[available] = p[available].fillna(0)
        p[available] = self.scaler.transform(p[available])
        self.processed = p
        self.available_features = available

    def market_risk(self, cutoff_dt):
        """4维风控: 返回 (风险等级, 详情)"""
        dates = sorted(self.raw['日期'].unique())
        recent = [d for d in dates if d <= cutoff_dt][-20:]
        rd = self.raw[self.raw['日期'].isin(recent)]
        daily = rd.groupby('日期').agg({'涨跌幅': ['mean', 'std']})
        avg_ret = daily[('涨跌幅', 'mean')]

        trend_5d = avg_ret.iloc[-5:].mean() if len(avg_ret) >= 5 else 0
        up_ratio = (rd.groupby('日期')['涨跌幅']
                    .apply(lambda x: (x > 0).mean())).iloc[-5:].mean()
        consec = (len(avg_ret) >= 3 and (avg_ret.iloc[-3:] < 0).all()
                  and avg_ret.iloc[-1] < avg_ret.iloc[-3:].mean())
        vol5 = avg_ret.iloc[-5:].std()
        vol20 = avg_ret.iloc[-20:].std() if len(avg_ret) >= 20 else 1
        vol_ratio = vol5 / (vol20 + 0.01)
        recovery = len(avg_ret) >= 2 and avg_ret.iloc[-2:].mean() > 0.8

        score = 0
        if trend_5d < -0.3: score += 1
        if up_ratio < 0.45: score += 1
        if consec: score += 1
        if vol_ratio > 1.8: score += 1

        if score >= 3 and not recovery:
            return '空仓', 0, []
        cautious = (score >= 2 and not recovery)
        return ('谨慎' if cautious else '正常',
                3 if cautious else 5,
                [0.28, 0.25, 0.20] if cautious else [0.28, 0.24, 0.20, 0.16, 0.12])

    def quality_bonus(self, cutoff_dt):
        """个股近10日夏普-like质量分"""
        dates = sorted(self.raw['日期'].unique())
        recent10 = [d for d in dates if d <= cutoff_dt][-10:]
        rd10 = self.raw[self.raw['日期'].isin(recent10)]
        bonus = {}
        for sid in self.raw['股票代码'].unique():
            sd = rd10[rd10['股票代码'] == sid]
            if len(sd) >= 5:
                rets = sd.sort_values('日期')['涨跌幅'] / 100
                cum = (1 + rets).prod() - 1
                vol = rets.std()
                bonus[sid] = cum / (vol + 0.01)
        return bonus

    def predict(self, as_of_date=None):
        """
        预测 Top N 股票
        as_of_date: 截止日期 (None=最新)
        返回: [(股票代码, 权重, 综合分数), ...]
        """
        if self.processed is None:
            self.load_data()

        dates = sorted(self.processed['日期'].unique())
        if as_of_date:
            cutoff = pd.to_datetime(as_of_date)
        else:
            cutoff = dates[-1]
        cutoff = max(d for d in dates if d <= cutoff)

        # 风控
        risk_status, target_n, weights = self.market_risk(cutoff)
        if target_n == 0:
            return [], risk_status

        # 推理
        stock_ids = sorted(self.raw['股票代码'].unique())
        seqs, seq_ids = [], []
        for sid in stock_ids:
            hist = (self.processed[(self.processed['股票代码'] == sid) &
                    (self.processed['日期'] <= cutoff)]
                    .sort_values('日期').tail(self.seq_len))
            if len(hist) == self.seq_len:
                vals = hist[self.available_features].values.astype(np.float32)
                seqs.append(vals)
                seq_ids.append(sid)

        x = torch.from_numpy(np.asarray(seqs, dtype=np.float32))
        x = x.unsqueeze(0).to(self.device)
        with torch.no_grad():
            scores = self.model(x).squeeze(0).cpu().numpy()

        # 过滤 + 加分
        exclude = compute_risk_mask(
            self.processed[self.processed['日期'] <= cutoff], exclude_pct=0.15)
        quality = self.quality_bonus(cutoff)

        for i, sid in enumerate(seq_ids):
            if sid in exclude:
                scores[i] = -1e9
            elif sid in quality:
                scores[i] += 0.35 * quality[sid]

        order = np.argsort(scores)[::-1]
        result = []
        for i in range(target_n):
            idx = order[i]
            w = weights[i] if i < len(weights) else 0.2
            result.append((seq_ids[idx], w, float(scores[idx])))

        return result, risk_status


def main():
    print('=' * 55)
    print('  高收益选股预测系统')
    print('=' * 55)

    predictor = Predictor()
    print(f'  设备: {predictor.device}')
    print(f'  模型: v3_disk (ImprovedStockTransformer)')
    print(f'  数据: {DATA_FILE}')

    predictor.load_data()
    stocks, risk = predictor.predict()
    cutoff = predictor.processed['日期'].max()

    print(f'\n  预测基准日: {cutoff.date()}')
    print(f'  风控模式: {risk}')
    header = '  {:6} {:10} {:12} {:8}'.format('排名', '股票代码', '综合分数', '权重')
    print(f'\n{header}')
    print('  ' + '-' * 38)
    for i, (code, weight, score) in enumerate(stocks):
        print('  {:<6} {:<10} {:+.4f}        {:.2f}'.format(i+1, code, score, weight))

    # 输出比赛格式
    output_df = pd.DataFrame({
        'stock_id': [s[0] for s in stocks],
        'weight': [s[1] for s in stocks]
    })
    output_path = os.path.join(os.path.dirname(__file__), 'output', 'predict_hr.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f'\n  已保存: {output_path}')


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

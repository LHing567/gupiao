"""
高收益模型训练 —— 回归预测 + GRU + 全量数据 + 多Seed集成
目标: 测试集收益率 > 10%
"""
import os, json, shutil, random, gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from tensorboardX import SummaryWriter
import joblib, multiprocessing as mp
from collections import defaultdict

from train import feature_cloums_map, feature_engineer_func_map, _build_label_and_clean, collate_fn
from utils import engineer_features_158plus39
from train_v3 import fillna_by_stock, add_cross_sectional_features, set_seed

# ============================================================
# 配置
# ============================================================
OUTPUT_DIR = './model/hr'
SEQUENCE_LENGTH = 60
BATCH_SIZE = 8
NUM_EPOCHS = 60
LEARNING_RATE = 3e-4
SEEDS = [42, 123, 777]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 模型: GRU + CrossStockAttention + 回归头
# ============================================================
class GRUStockModel(nn.Module):
    """GRU时序编码 + 股票间注意力 + 直接回归预测收益率"""
    def __init__(self, input_dim, hidden_dim=256, num_stocks=300, dropout=0.15,
                 num_layers=2, bidirectional=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_stocks = num_stocks
        self.bidirectional = bidirectional
        D = 2 if bidirectional else 1

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # GRU 时序编码
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True, dropout=dropout, bidirectional=bidirectional)

        # 时间注意力: 学习哪些时间步更重要
        self.temporal_attn = nn.Sequential(
            nn.Linear(hidden_dim * D, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # 股票间交互注意力
        self.cross_attn = nn.MultiheadAttention(hidden_dim * D, num_heads=4,
                                                 dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden_dim * D)

        # 回归头: 直接预测收益率
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * D, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)

    def forward(self, src):
        B, N, L, F = src.shape

        # 展平 [B*N, L, F]
        x = src.view(B * N, L, F)
        x = self.input_proj(x)  # [B*N, L, H]

        # GRU 编码
        x, _ = self.gru(x)  # [B*N, L, H*D]

        # 时间注意力加权聚合
        attn_scores = self.temporal_attn(x)  # [B*N, L, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)
        x = torch.sum(x * attn_weights, dim=1)  # [B*N, H*D]

        # 股票间交互
        sf = x.view(B, N, -1)  # [B, N, H*D]
        attended, _ = self.cross_attn(sf, sf, sf)
        sf = self.cross_norm(sf + attended)

        # 回归预测
        sf = sf.view(B * N, -1)
        pred = self.regressor(sf)  # [B*N, 1]

        return pred.view(B, N)


# ============================================================
# 损失: Top-K 加权 MSE + 排序正则化
# ============================================================
class TopKWeightedMSELoss(nn.Module):
    """MSE with higher weight on top-K true returns + pairwise ranking penalty"""
    def __init__(self, k=5, topk_weight=3.0, rank_weight=0.3):
        super().__init__()
        self.k = k
        self.topk_weight = topk_weight
        self.rank_weight = rank_weight

    def forward(self, y_pred, y_true):
        # y_pred, y_true: [B, N]
        B, N = y_pred.shape
        k = min(self.k, N)

        total_loss = 0.0
        count = 0

        for b in range(B):
            pred = y_pred[b]  # [N]
            true = y_true[b]  # [N]

            # 找到真实 Top-K
            _, topk_idx = torch.topk(true, k)

            # 权重: Top-K 股票获得更高权重
            weights = torch.ones(N, device=y_pred.device)
            weights[topk_idx] = self.topk_weight

            # 加权 MSE
            mse = (weights * (pred - true) ** 2).sum() / weights.sum()

            # 排序正则化: 预测的 Top-K 应该和真实的 Top-K 有高重叠
            _, pred_topk = torch.topk(pred, k)
            _, true_topk = torch.topk(true, k)
            overlap = len(set(pred_topk.cpu().numpy()) & set(true_topk.cpu().numpy()))
            rank_penalty = (k - overlap) / k  # 0 to 1

            total_loss += mse + self.rank_weight * rank_penalty
            count += 1

        return total_loss / max(count, 1)


# ============================================================
# 数据集创建: 不受日历限制
# ============================================================
def create_dataset_disk(data, features, sequence_length, out_dir, min_window_end_date=None):
    """流式创建样本 -> 直接存盘（无日历限制）"""
    data = data.copy()
    data.rename(columns={'日期': 'datetime'}, inplace=True)
    data['datetime'] = pd.to_datetime(data['datetime'])
    data = data.sort_values(['instrument', 'datetime']).reset_index(drop=True)
    data = data.dropna(subset=['label'])

    if min_window_end_date is not None:
        min_window_end_date = pd.to_datetime(min_window_end_date)

    date_windows = defaultdict(list)
    grouped = data.groupby('instrument')
    for stock_code, group in tqdm(grouped, desc="Sliding windows"):
        if len(group) < sequence_length:
            continue
        vals = group[features].values.astype(np.float32)
        labels = group['label'].values.astype(np.float32)
        dates = group['datetime'].values
        n = len(group)
        for i in range(n - sequence_length + 1):
            end_idx = i + sequence_length - 1
            if end_idx + 5 >= n:
                continue
            end_date = pd.Timestamp(dates[end_idx])
            if min_window_end_date is not None and end_date < min_window_end_date:
                continue
            seq = vals[i : i + sequence_length]
            target = labels[end_idx]
            date_windows[end_date].append((stock_code, seq, target))

    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for date in sorted(date_windows.keys()):
        items = date_windows[date]
        if len(items) < 10:
            continue
        stocks = [it[0] for it in items]
        seqs = np.stack([it[1] for it in items]).astype(np.float16)
        targs = np.array([it[2] for it in items], dtype=np.float32)
        order = np.argsort(targs)[::-1]
        relev = np.zeros_like(targs, dtype=np.float32)
        for rank, idx in enumerate(order):
            relev[idx] = len(targs) - rank
        np.savez_compressed(
            os.path.join(out_dir, f'sample_{count:05d}.npz'),
            seqs=seqs, targs=targs, relev=relev.astype(np.int32),
            stocks=np.array(stocks, dtype=np.int32),
        )
        count += 1
        del date_windows[date]

    print(f"保存 {count} 个样本到 {out_dir}")
    return count


class DiskDataset(Dataset):
    def __init__(self, data_dir):
        import glob
        self.files = sorted(glob.glob(os.path.join(data_dir, 'sample_*.npz')))
        print(f"DiskDataset: {len(self.files)} samples")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        return {
            'sequences': torch.from_numpy(data['seqs'].astype(np.float32)),
            'targets': torch.from_numpy(data['targs'].astype(np.float32)),
            'relevance': torch.from_numpy(data['relev'].astype(np.int64)),
            'stock_indices': torch.from_numpy(data['stocks'].astype(np.int64)),
        }


# ============================================================
# 训练循环
# ============================================================
def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Train", leave=False):
        seqs = batch['sequences'].to(device)
        targs = batch['targets'].to(device)
        masks = batch['masks'].to(device)

        optimizer.zero_grad()
        with autocast():
            outputs = model(seqs)
            masked_out = outputs * masks + (1 - masks) * (-1e9)
            masked_targ = targs * masks

            bl = 0.0; cnt = 0
            for i in range(seqs.size(0)):
                vi = masks[i].nonzero(as_tuple=True)[0]
                if len(vi) < 5: continue
                bl += criterion(masked_out[i][vi].unsqueeze(0), masked_targ[i][vi].unsqueeze(0))
                cnt += 1

        if cnt > 0:
            bl = bl / cnt
            scaler.scale(bl).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += bl.item()

    return total_loss / len(loader) if len(loader) > 0 else 0


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_final = []
    all_pred_sum = []
    all_ratio = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            seqs = batch['sequences'].to(device)
            targs = batch['targets'].to(device)
            masks = batch['masks'].to(device)

            with autocast():
                outputs = model(seqs)
                masked_out = outputs * masks + (1 - masks) * (-1e9)
                masked_targ = targs * masks

                cnt = 0; bl = 0.0
                for i in range(seqs.size(0)):
                    vi = masks[i].nonzero(as_tuple=True)[0]
                    if len(vi) < 5: continue
                    bl += criterion(masked_out[i][vi].unsqueeze(0), masked_targ[i][vi].unsqueeze(0))
                    cnt += 1

                    pred = masked_out[i][vi]
                    true = masked_targ[i][vi]
                    _, top5 = torch.topk(pred, 5)
                    ps = true[top5].sum().item()
                    _, tt = torch.topk(true, 5)
                    ms = true[tt].sum().item()
                    rs = 5 * true.mean().item()
                    all_pred_sum.append(ps)
                    all_ratio.append(ps / ms if ms > 1e-6 else 0)
                    all_final.append((ps - rs) / (ms - rs + 1e-6) if abs(ms - rs) > 1e-6 else 0)

                if cnt > 0: total_loss += bl.item() / cnt

    return (total_loss / len(loader) if len(loader) > 0 else 0,
            np.mean(all_final) if all_final else 0,
            np.mean(all_ratio) if all_ratio else 0,
            np.mean(all_pred_sum) if all_pred_sum else 0)


def train_single_seed(seed, train_data, val_data, all_features, stockid2idx,
                       num_stocks, val_start, out_dir):
    """单seed训练"""
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 存盘
    train_dir = os.path.join(out_dir, 'train'); val_dir = os.path.join(out_dir, 'val')
    shutil.rmtree(train_dir, ignore_errors=True); shutil.rmtree(val_dir, ignore_errors=True)
    n_tr = create_dataset_disk(train_data, all_features, SEQUENCE_LENGTH, train_dir)
    n_vl = create_dataset_disk(val_data, all_features, SEQUENCE_LENGTH, val_dir,
                                min_window_end_date=val_start.strftime('%Y-%m-%d'))
    print(f'[Seed {seed}] 训练:{n_tr} 验证:{n_vl}')

    tr_ds = DiskDataset(train_dir); vl_ds = DiskDataset(val_dir)
    tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    vl_ld = DataLoader(vl_ds, BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = GRUStockModel(len(all_features), hidden_dim=256, num_stocks=num_stocks).to(device)
    print(f'[Seed {seed}] 参数: {sum(p.numel() for p in model.parameters()):,}')

    criterion = TopKWeightedMSELoss(k=5, topk_weight=3.0, rank_weight=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    amp_scaler = GradScaler()

    best_score = -float('inf')
    best_path = os.path.join(out_dir, 'best.pth')

    for ep in range(NUM_EPOCHS):
        tl = train_epoch(model, tr_ld, criterion, optimizer, amp_scaler, device)
        vl, fs, ratio, ps = eval_epoch(model, vl_ld, criterion, device)
        scheduler.step()

        print(f'[S{seed}] E{ep+1}: TL={tl:.4f} VL={vl:.4f} F={fs:.4f} R={ratio:.4f} P={ps:.4f}')
        if fs > best_score:
            best_score = fs
            torch.save(model.state_dict(), best_path)
            print(f'  => BEST {best_score:.4f}')

    shutil.rmtree(train_dir, ignore_errors=True)
    shutil.rmtree(val_dir, ignore_errors=True)
    return best_path, best_score


# ============================================================
# 主流程
# ============================================================
TOP_FEATURES = ['ema_12', 'ema_26', 'sma_20', 'boll_mid', 'ema_60', 'sma_5',
    'VWAP0', 'IMXD30', 'volume_ma_20', 'atr_14', 'IMXD60', 'MIN30',
    'boll_std', 'BETA30', 'QTLD30', 'IMXD20', 'STD30', 'MA30', 'ROC30',
    'STD20', 'MIN60', 'RESI60', 'STD60', 'IMIN60', 'macd', 'SUMP60',
    'CORR60', 'ROC60', 'MIN20', 'CORR20', 'MA60', 'RESI30', 'IMIN30',
    'MAX60', 'IMIN20', 'MA20', 'RSQR60', 'SUMP30', 'QTLU30', 'SUMP20',
    'ROC20', 'CORR10', 'SUMN60', 'BETA10', 'IMIN10', 'CORD20', 'STD10',
    'CORD60', 'RSV60', 'MAX30', 'QTLU60', 'ROC10', 'VMA60', 'CNTD60',
    'RSV20', 'CORR30', 'BETA60', 'MIN10', 'QTLU20', 'MA10', 'BETA20',
    'MAX20', 'IMAX60', 'CORD30', 'RSQR30', 'rsi', 'STD5', 'MA5', 'ROC5',
    'RSV30', 'CNTD30', 'VMA20', 'QTLU10', 'RANK60', 'IMAX30', 'CORD10',
    'CORR5', 'QTLD20', 'QTLD60', 'VMA30', 'QTLU5', 'SUMD60', 'CNTD20']


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 数据加载
    full_df = pd.read_csv('./data/train_updated.csv', dtype={'股票代码': str})
    full_df['日期'] = pd.to_datetime(full_df['日期'])
    last_date = full_df['日期'].max()
    val_start = last_date - pd.DateOffset(months=3)
    val_ctx = val_start - pd.tseries.offsets.BDay(SEQUENCE_LENGTH)

    train_df = full_df[full_df['日期'] < val_start].copy()
    val_df = full_df[full_df['日期'] >= val_ctx].copy()
    train_cutoff = train_df['日期'].max() - pd.DateOffset(months=18)
    train_df = train_df[train_df['日期'] >= train_cutoff]

    print(f"训练: {train_df['日期'].min().date()} ~ {train_df['日期'].max().date()}")
    print(f"验证: {val_df['日期'].min().date()} ~ {val_df['日期'].max().date()}")

    all_stocks = sorted(full_df['股票代码'].unique())
    stockid2idx = {s: i for i, s in enumerate(all_stocks)}
    num_stocks = len(stockid2idx)

    # 特征工程
    fe = engineer_features_158plus39
    fc_orig = [c for c in feature_cloums_map['158+39'] if c != 'instrument']
    used = [f for f in TOP_FEATURES if f in fc_orig]

    def process(df, desc):
        df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g.reset_index(drop=True) for _, g in df.groupby('股票代码', sort=False)
                  if len(g) >= SEQUENCE_LENGTH + 10]
        with mp.Pool(min(6, mp.cpu_count())) as pool:
            plist = list(tqdm(pool.imap(fe, groups), total=len(groups), desc=desc))
        p = pd.concat(plist).reset_index(drop=True)
        p['instrument'] = p['股票代码'].map(stockid2idx)
        p = p.dropna(subset=['instrument']); p['instrument'] = p['instrument'].astype(np.int64)
        p['日期'] = pd.to_datetime(p['日期'])
        p = _build_label_and_clean(p, drop_small_open=False)
        p[fc_orig] = p[fc_orig].replace([np.inf, -np.inf], np.nan)
        p = fillna_by_stock(p, fc_orig)
        p = add_cross_sectional_features(p, fc_orig)
        return p

    train_data = process(train_df, "训练特征")
    val_data = process(val_df, "验证特征")
    cs_cols = [c for c in train_data.columns if c.startswith('CS_')]
    all_features = used + cs_cols
    print(f"特征: {len(all_features)}")

    scaler = StandardScaler()
    train_data[all_features] = scaler.fit_transform(train_data[all_features])
    val_data[all_features] = scaler.transform(val_data[all_features])
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))

    # 多Seed训练
    results = []
    for seed in SEEDS:
        out_dir = os.path.join(OUTPUT_DIR, f'seed_{seed}')
        path, score = train_single_seed(seed, train_data, val_data, all_features,
                                         stockid2idx, num_stocks, val_start, out_dir)
        results.append((seed, path, score))
        gc.collect()
        torch.cuda.empty_cache()

    best_idx = max(range(len(results)), key=lambda i: results[i][2])
    print(f'\n最佳 Seed: {results[best_idx][0]}, score={results[best_idx][2]:.4f}')

    # 保存配置
    json.dump({
        'all_features': all_features, 'num_stocks': num_stocks,
        'stockid2idx': stockid2idx, 'sequence_length': SEQUENCE_LENGTH,
        'input_dim': len(all_features), 'hidden_dim': 256,
        'seeds': [(s, p, float(sc)) for s, p, sc in results],
    }, open(os.path.join(OUTPUT_DIR, 'config.json'), 'w'), indent=2, ensure_ascii=False)

    return results


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

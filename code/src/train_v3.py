"""
改进版训练脚本 V3 - 解决核心缺陷
- LambdaRank 损失: 专注 Top-K 排序
- 截面特征归一化: 日内 z-score
- 正确的 NaN 处理: 按股票前向填充
- 时间衰减注意力: 指数加权近大远小
- 修复 Scaler 泄漏: 只在训练集 fit
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from tensorboardX import SummaryWriter
import joblib, os, json, random
import multiprocessing as mp
from functools import partial

# 复用现有代码
from config import config
from model import StockTransformer
from utils import engineer_features_39, engineer_features_158plus39


# ============================================================
# 修复 1: 正确 NaN 处理 —— 按股票 forward fill
# ============================================================
def fillna_by_stock(df, columns):
    """按股票分组 forward fill + backward fill，不再 fillna(0)"""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df.groupby('股票代码')[col].transform(
                lambda x: x.ffill().bfill()
            )
    # 仍有少量 NaN 的填 0（极少情况）
    remaining = df[columns].isna().sum().sum()
    if remaining > 0:
        df[columns] = df[columns].fillna(0)
    return df


# ============================================================
# 修复 2: 截面特征归一化
# ============================================================
CROSS_SECTIONAL_FEATURES = [
    '开盘', '收盘', '最高', '最低', '成交量', '成交额', '换手率', '涨跌幅',
    'sma_5', 'sma_20', 'ema_12', 'ema_26', 'ema_60',
    'MA5', 'MA10', 'MA20', 'MA30', 'MA60',
    'ROC5', 'ROC10', 'ROC20',
    'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60',
]

def add_cross_sectional_features(df, features):
    """对每个交易日截面做 z-score 标准化，添加 CS_ 前缀特征"""
    cs_features = [f for f in CROSS_SECTIONAL_FEATURES if f in features]
    cs_dfs = []
    for date, group in df.groupby('日期'):
        g = group.copy()
        for f in cs_features:
            vals = g[f]
            std = vals.std()
            if std > 1e-8:
                g[f'CS_{f}'] = (vals - vals.mean()) / std
            else:
                g[f'CS_{f}'] = 0.0
        cs_dfs.append(g)
    return pd.concat(cs_dfs).sort_index()


# ============================================================
# 修复 3: LambdaRank 损失 —— 专注 Top-K
# ============================================================
class LambdaRankLoss(nn.Module):
    """
    向量化 LambdaRank: 梯度由 NDCG 位置折扣加权
    只关注 Top-K 的真实排序，忽略尾部股票之间的顺序

    核心公式: λ_ij = |ΔDCG_ij| * log(1 + exp(-σ * (s_i - s_j)))
    其中 ΔDCG_ij 由标签差和位置折扣差决定
    """
    def __init__(self, k=5, sigma=1.0):
        super().__init__()
        self.k = k
        self.sigma = sigma

    def forward(self, y_pred, y_true):
        """
        y_pred: [batch, num_items]  预测分数
        y_true: [batch, num_items]  真实收益
        """
        batch_size, num_items = y_pred.shape
        k = min(self.k, num_items)

        # 预计算位置折扣: discount[pos] = 1/log2(pos+2), pos from 0
        discounts = 1.0 / torch.log2(
            torch.arange(2, k + 2, dtype=torch.float, device=y_pred.device)
        )

        total_loss = 0.0
        valid_batches = 0

        for b in range(batch_size):
            pred = y_pred[b]    # [N]
            labels = y_true[b]  # [N]

            # 找出真实 Top-K
            _, topk_idx = torch.topk(labels, k)
            topk_mask = torch.zeros(num_items, dtype=torch.bool, device=y_pred.device)
            topk_mask[topk_idx] = True

            # 构建 Top-K vs non-Top-K 的 pairwise 矩阵 [K, N-K]
            # topk_pred: [K], non_topk_pred: [N-K]
            topk_pred = pred[topk_idx]
            topk_labels = labels[topk_idx]

            non_topk_mask = ~topk_mask
            non_topk_pred = pred[non_topk_mask]
            non_topk_labels = labels[non_topk_mask]

            if len(non_topk_pred) == 0:
                continue

            # Score diff: s_i - s_j for all i in topk, j in non-topk  [K, N-K]
            score_diff = topk_pred.unsqueeze(1) - non_topk_pred.unsqueeze(0)

            # Label diff: l_i - l_j  [K, N-K]
            label_diff = topk_labels.unsqueeze(1) - non_topk_labels.unsqueeze(0)

            # 只惩罚"好股票得分低于坏股票"的情况
            valid_pairs = label_diff > 0

            if not valid_pairs.any():
                continue

            # Lambda weight: discount[pos_i] * min(label_diff, cap)
            pos_discounts = discounts.unsqueeze(1)  # [K, 1]
            lambda_weights = pos_discounts * torch.clamp(label_diff, max=0.1)

            # Pairwise logistic loss: log(1 + exp(-σ * (s_i - s_j)))
            pair_loss = F.softplus(-self.sigma * score_diff)

            # Apply weights and average over valid pairs
            weighted_loss = (lambda_weights * pair_loss * valid_pairs.float()).sum()
            num_valid = valid_pairs.float().sum()

            total_loss += weighted_loss / (num_valid + 1e-8)
            valid_batches += 1

        return total_loss / max(valid_batches, 1)


class ImprovedLambdaRankLoss(nn.Module):
    """V4: Top-K 内部也排序 + 外部区分"""
    def __init__(self, k=5, sigma=2.0, inner_weight=0.5):
        super().__init__()
        self.k = k
        self.sigma = sigma
        self.inner_weight = inner_weight

    def forward(self, y_pred, y_true):
        batch_size, num_items = y_pred.shape
        k = min(self.k, num_items)
        discounts = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float, device=y_pred.device))
        total_loss = 0.0
        valid_batches = 0

        for b in range(batch_size):
            pred = y_pred[b]
            labels = y_true[b]
            _, topk_idx = torch.topk(labels, k)
            topk_mask = torch.zeros(num_items, dtype=torch.bool, device=y_pred.device)
            topk_mask[topk_idx] = True

            # Outer: Top-K vs non-Top-K
            topk_pred = pred[topk_idx]
            non_pred = pred[~topk_mask]
            topk_labels = labels[topk_idx]
            non_labels = labels[~topk_mask]

            if len(non_pred) > 0:
                s_diff = topk_pred.unsqueeze(1) - non_pred.unsqueeze(0)
                l_diff = topk_labels.unsqueeze(1) - non_labels.unsqueeze(0)
                valid = l_diff > 0
                if valid.any():
                    w = discounts.unsqueeze(1) * torch.clamp(l_diff, max=0.1)
                    outer = (w * F.softplus(-self.sigma * s_diff) * valid.float()).sum() / valid.float().sum()
                    total_loss += outer
                    valid_batches += 1

            # Inner: Top-K 内部排序
            if k >= 2:
                inner_pred = pred[topk_idx]
                inner_labels = labels[topk_idx]
                s_diff = inner_pred.unsqueeze(1) - inner_pred.unsqueeze(0)
                l_diff = inner_labels.unsqueeze(1) - inner_labels.unsqueeze(0)
                valid = l_diff > 0
                if valid.any():
                    pos_disc = (discounts.unsqueeze(1) + discounts.unsqueeze(0)) / 2
                    inner = (pos_disc * F.softplus(-self.sigma * s_diff) * valid.float()).sum() / valid.float().sum()
                    total_loss += self.inner_weight * inner

        return total_loss / max(valid_batches, 1)


def compute_risk_mask(predict_data, exclude_pct=0.2):
    """波动率过滤器: 排除近期波动率最高的股票"""
    vols = {}
    for s in predict_data['股票代码'].unique():
        sd = predict_data[predict_data['股票代码'] == s].sort_values('日期')
        if len(sd) < 20:
            vols[s] = 0
            continue
        ret_col = 'return_1' if 'return_1' in sd.columns else '涨跌幅'
        vols[s] = sd[ret_col].tail(20).std()
    n = int(len(vols) * exclude_pct)
    exclude = set(sorted(vols, key=vols.get, reverse=True)[:n])
    return exclude


# ============================================================
# 修复 4: 时间衰减注意力
# ============================================================
class TemporalDecayAttention(nn.Module):
    """对时间维度的衰减注意力，让模型更关注近期"""
    def __init__(self, d_model, max_len=60, dropout=0.1):
        super().__init__()
        # 可学习的时间衰减参数
        self.decay = nn.Parameter(torch.tensor(-0.02))  # 初始化为缓慢衰减
        # 可学习的时间位置编码
        self.time_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B*N, seq_len, d_model]
        seq_len = x.size(1)
        # 指数衰减权重: w_t = exp(decay * t), t 从 0 (最近) 到 seq_len-1 (最远)
        pos = torch.arange(seq_len - 1, -1, -1, dtype=torch.float, device=x.device)
        w = torch.exp(self.decay * pos).view(1, -1, 1)
        x = x + self.time_emb[:, :seq_len, :]
        x = x * w
        return self.dropout(x)


# ============================================================
# 改进版 StockTransformer（集成修复 4）
# ============================================================
class ImprovedStockTransformer(nn.Module):
    """在原始 StockTransformer 基础上加入时间衰减注意力"""
    def __init__(self, input_dim, config, num_stocks):
        super().__init__()
        self.num_stocks = num_stocks
        self.config = config

        self.input_proj = nn.Linear(input_dim, config['d_model'])
        self.pos_encoder = TemporalDecayAttention(
            config['d_model'], max_len=config['sequence_length'], dropout=config['dropout']
        )

        # 时序特征提取
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'],
            nhead=config['nhead'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config['num_layers']
        )

        # 特征注意力
        self.feature_attention = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.Tanh(),
            nn.Linear(config['d_model'] // 2, 1),
            nn.Softmax(dim=1)
        )

        # 股票间交互注意力
        self.cross_stock_attention = nn.MultiheadAttention(
            config['d_model'], config['nhead'], dropout=config['dropout'], batch_first=True
        )
        self.cross_norm = nn.LayerNorm(config['d_model'])

        # 排序层
        self.ranking_layers = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.LayerNorm(config['d_model']),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.LayerNorm(config['d_model'] // 2),
            nn.ReLU(),
            nn.Dropout(config['dropout'])
        )

        self.score_head = nn.Sequential(
            nn.Linear(config['d_model'] // 2, config['d_model'] // 4),
            nn.ReLU(),
            nn.Dropout(config['dropout'] * 0.5),
            nn.Linear(config['d_model'] // 4, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, src):
        batch_size, num_stocks, seq_len, feature_dim = src.shape
        src_flat = src.view(batch_size * num_stocks, seq_len, feature_dim)

        # 输入投影 + 时间衰减位置编码
        x = self.input_proj(src_flat)
        x = self.pos_encoder(x)

        # 时序编码
        temporal = self.temporal_encoder(x)

        # 特征注意力
        attn_w = self.feature_attention(temporal)
        aggregated = torch.sum(temporal * attn_w, dim=1)

        # 股票间交互
        stock_features = aggregated.view(batch_size, num_stocks, -1)
        attended, _ = self.cross_stock_attention(stock_features, stock_features, stock_features)
        interactive = self.cross_norm(stock_features + attended)

        # 排序 + 打分
        interactive = interactive.view(batch_size * num_stocks, -1)
        ranking = self.ranking_layers(interactive)
        scores = self.score_head(ranking)

        return scores.view(batch_size, num_stocks)


# ============================================================
# 训练辅助函数
# ============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_label_and_clean(processed):
    processed['open_t1'] = processed.groupby('股票代码')['开盘'].shift(-1)
    processed['open_t5'] = processed.groupby('股票代码')['开盘'].shift(-5)
    processed['label'] = (processed['open_t5'] - processed['open_t1']) / (processed['open_t1'] + 1e-12)
    processed = processed.dropna(subset=['label'])
    processed.drop(columns=['open_t1', 'open_t5'], inplace=True)
    return processed


def create_ranking_dataset_fixed(data, features, sequence_length, min_window_end_date=None):
    """
    修复版: 移除连续自然日限制 + 内存优化（流式聚合）
    """
    from collections import defaultdict

    data = data.copy()
    data.rename(columns={'日期': 'datetime'}, inplace=True)
    data['datetime'] = pd.to_datetime(data['datetime'])
    data = data.sort_values(['instrument', 'datetime']).reset_index(drop=True)
    data = data.dropna(subset=['label'])

    if min_window_end_date is not None:
        min_window_end_date = pd.to_datetime(min_window_end_date)

    # 用 defaultdict 流式聚合，避免中间 DataFrame
    date_windows = defaultdict(list)
    grouped = data.groupby('instrument')

    for stock_code, group in tqdm(grouped, desc="Sliding windows"):
        if len(group) < sequence_length:
            continue
        vals = group[features].values.astype(np.float32)
        labels = group['label'].values.astype(np.float32)
        dates = group['datetime'].values
        n = len(group)

        for i in range(n - sequence_length - 5 + 1):
            end_idx = i + sequence_length - 1
            if end_idx + 5 >= n:
                continue
            end_date = pd.Timestamp(dates[end_idx])
            if min_window_end_date is not None and end_date < min_window_end_date:
                continue
            seq = vals[i : i + sequence_length]
            target = labels[end_idx]
            date_windows[end_date].append((stock_code, seq, target))

    # 按日期聚合
    sequences, targets, relevance_scores, stock_indices = [], [], [], []
    for date in sorted(date_windows.keys()):
        items = date_windows[date]
        if len(items) < 10:
            continue
        stocks = [it[0] for it in items]
        seqs = np.stack([it[1] for it in items])
        targs = np.array([it[2] for it in items], dtype=np.float32)

        order = np.argsort(targs)[::-1]
        relev = np.zeros_like(targs, dtype=np.float32)
        for rank, idx in enumerate(order):
            relev[idx] = len(targs) - rank

        sequences.append(seqs)
        targets.append(targs)
        relevance_scores.append(relev)
        stock_indices.append(stocks)

        # 释放中间数据
        del date_windows[date]

    print(f"创建 {len(sequences)} 个样本, 平均 {np.mean([len(s) for s in sequences]):.1f} 只股票")
    return sequences, targets, relevance_scores, stock_indices


def split_train_val_walk_forward(full_df, seq_len, val_months=2):
    """Walk-forward 训练/验证划分（无泄漏）"""
    df = full_df.copy()
    df['日期'] = pd.to_datetime(df['日期'])
    df = df.sort_values(['日期', '股票代码']).reset_index(drop=True)

    last_date = df['日期'].max()
    val_start = last_date - pd.DateOffset(months=val_months)
    val_context_start = val_start - pd.tseries.offsets.BDay(seq_len)

    train_df = df[df['日期'] < val_start].copy()
    val_df = df[df['日期'] >= val_context_start].copy()

    print(f"训练集: {train_df['日期'].min().date()} ~ {train_df['日期'].max().date()}")
    print(f"验证集: {val_df['日期'].min().date()} ~ {val_df['日期'].max().date()}")

    train_df['日期'] = train_df['日期'].dt.strftime('%Y-%m-%d')
    val_df['日期'] = val_df['日期'].dt.strftime('%Y-%m-%d')
    return train_df, val_df, val_start


# ============================================================
# 主训练函数
# ============================================================
def train_v3(config_overrides=None):
    """改进版训练主函数"""
    set_seed(42)

    cfg = {
        'sequence_length': 60,
        'd_model': 256,
        'nhead': 4,
        'num_layers': 3,
        'dim_feedforward': 512,
        'dropout': 0.12,
        'batch_size': 8,
        'num_epochs': 80,
        'learning_rate': 5e-4,
        'weight_decay': 1e-4,
        'max_grad_norm': 3.0,
        'feature_num': '158+39',
        'warmup_epochs': 5,
        'lambdarank_k': 5,
        'lambdarank_sigma': 2.0,
        'use_improved_model': False,  # True=时间衰减, False=原始架构
        'data_path': './data',
        'output_dir': './model/v3_improved',
    }
    if config_overrides:
        cfg.update(config_overrides)

    os.makedirs(cfg['output_dir'], exist_ok=True)

    # 设备
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"设备: {device}")

    # ===================================================
    # 1. 加载数据
    # ===================================================
    from train import feature_cloums_map, feature_engineer_func_map
    train_file_name = cfg.get('data_file', 'train.csv')
    data_file = os.path.join(cfg['data_path'], train_file_name)
    full_df = pd.read_csv(data_file, dtype={'股票代码': str})

    train_df, val_df, val_start = split_train_val_walk_forward(
        full_df, cfg['sequence_length'], val_months=2
    )

    all_stock_ids = sorted(full_df['股票代码'].unique())
    stockid2idx = {sid: i for i, sid in enumerate(all_stock_ids)}
    num_stocks = len(stockid2idx)
    print(f"股票数量: {num_stocks}")

    # ===================================================
    # 2. 特征工程（复用现有代码）
    # ===================================================
    feature_engineer = feature_engineer_func_map[cfg['feature_num']]
    feature_columns_orig = feature_cloums_map[cfg['feature_num']]
    # 去除 'instrument' 列（不是特征）
    fc_orig = [c for c in feature_columns_orig if c != 'instrument']

    def process_split(df_split, desc, stockid2idx):
        df = df_split.sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g.reset_index(drop=True) for _, g in df.groupby('股票代码', sort=False)]

        with mp.Pool(min(8, mp.cpu_count())) as pool:
            plist = list(tqdm(pool.imap(feature_engineer, groups),
                             total=len(groups), desc=desc))

        processed = pd.concat(plist).reset_index(drop=True)
        processed['instrument'] = processed['股票代码'].map(stockid2idx)
        processed = processed.dropna(subset=['instrument'])
        processed['instrument'] = processed['instrument'].astype(np.int64)
        processed['日期'] = pd.to_datetime(processed['日期'])
        processed = _build_label_and_clean(processed)

        # 修复 1: 按股票 forward fill（而非 fillna(0)）
        processed[fc_orig] = processed[fc_orig].replace([np.inf, -np.inf], np.nan)
        processed = fillna_by_stock(processed, fc_orig)

        # 修复 2: 添加截面特征
        processed = add_cross_sectional_features(processed, fc_orig)

        return processed

    train_data = process_split(train_df, "训练集特征工程", stockid2idx)
    val_data = process_split(val_df, "验证集特征工程", stockid2idx)

    # 更新特征列表（包含截面特征）
    cs_cols = [c for c in train_data.columns if c.startswith('CS_')]
    all_features = fc_orig + cs_cols
    print(f"特征维度: {len(all_features)} (原始 {len(fc_orig)} + 截面 {len(cs_cols)})")

    # ===================================================
    # 3. 标准化（修复 6: 只在训练集 fit）
    # ===================================================
    scaler = StandardScaler()
    train_data[all_features] = scaler.fit_transform(train_data[all_features])
    val_data[all_features] = scaler.transform(val_data[all_features])
    joblib.dump(scaler, os.path.join(cfg['output_dir'], 'scaler.pkl'))

    # ===================================================
    # 4. 构建排序样本（修复版 + 内存优化）
    # 限制训练数据到最近18个月，减少内存占用
    # ===================================================
    train_cutoff = (pd.to_datetime(train_data['日期'].max()) - pd.DateOffset(months=18)).strftime('%Y-%m-%d')
    train_data_recent = train_data[train_data['日期'] >= train_cutoff].copy()
    print(f"训练数据裁剪: {train_cutoff} ~ {train_data['日期'].max()}")

    train_sequences, train_targets, train_relevance, train_stock_indices = \
        create_ranking_dataset_fixed(train_data_recent, all_features, cfg['sequence_length'])
    val_sequences, val_targets, val_relevance, val_stock_indices = \
        create_ranking_dataset_fixed(val_data, all_features, cfg['sequence_length'],
                                     min_window_end_date=val_start.strftime('%Y-%m-%d'))

    print(f"训练样本: {len(train_sequences)}, 验证样本: {len(val_sequences)}")

    # ===================================================
    # 5. DataLoader
    # ===================================================
    from train import RankingDataset, collate_fn

    train_loader = DataLoader(
        RankingDataset(train_sequences, train_targets, train_relevance, train_stock_indices),
        batch_size=cfg['batch_size'], shuffle=True, collate_fn=collate_fn,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        RankingDataset(val_sequences, val_targets, val_relevance, val_stock_indices),
        batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_fn,
        num_workers=0, pin_memory=False
    )

    # ===================================================
    # 6. 模型 + 损失 + 优化器
    # ===================================================
    # 模型选择
    if cfg.get('use_improved_model', False):
        model = ImprovedStockTransformer(
            input_dim=len(all_features), config=cfg, num_stocks=num_stocks
        ).to(device)
    else:
        model = StockTransformer(
            input_dim=len(all_features), config=cfg, num_stocks=num_stocks
        ).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # 修复 3: 损失函数 (V3=LambdaRank, V4=改进版含Top-K内部排序)
    loss_type = cfg.get('loss_type', 'v3')
    if loss_type == 'v4':
        criterion = ImprovedLambdaRankLoss(k=cfg['lambdarank_k'], sigma=cfg['lambdarank_sigma'], inner_weight=0.5)
        print('使用 ImprovedLambdaRankLoss (V4)')
    else:
        criterion = LambdaRankLoss(k=cfg['lambdarank_k'], sigma=cfg['lambdarank_sigma'])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay']
    )

    # 学习率 warmup + cosine
    warmup_steps = cfg['warmup_epochs'] * len(train_loader)
    total_steps = cfg['num_epochs'] * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ===================================================
    # 7. 训练循环
    # ===================================================
    writer = SummaryWriter(log_dir=os.path.join(cfg['output_dir'], 'log'))
    best_score = -float('inf')
    best_epoch = 0
    global_step = 0

    for epoch in range(cfg['num_epochs']):
        # --- Train ---
        model.train()
        train_loss = 0
        train_metrics = {'pred_return_sum': [], 'ratio_pred': [], 'final_score': []}

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            sequences = batch['sequences'].to(device)
            targets = batch['targets'].to(device)
            masks = batch['masks'].to(device)

            outputs = model(sequences)
            masked_outputs = outputs * masks + (1 - masks) * (-1e9)
            masked_targets = targets * masks

            # 逐样本计算 LambdaRank 损失
            batch_loss = 0.0
            count = 0
            for i in range(sequences.size(0)):
                valid_idx = masks[i].nonzero(as_tuple=True)[0]
                if len(valid_idx) < 5:
                    continue
                valid_pred = masked_outputs[i][valid_idx]
                valid_true = masked_targets[i][valid_idx]
                batch_loss += criterion(valid_pred.unsqueeze(0), valid_true.unsqueeze(0))
                count += 1

            if count > 0:
                batch_loss = batch_loss / count
                optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
                optimizer.step()
                scheduler.step()
                train_loss += batch_loss.item()
                global_step += 1

            writer.add_scalar('train/loss', batch_loss.item() if count > 0 else 0, global_step)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)

        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0

        # --- Eval ---
        model.eval()
        eval_loss = 0
        eval_pred_sum = []
        eval_ratio = []
        eval_final = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Eval {epoch+1}"):
                sequences = batch['sequences'].to(device)
                targets = batch['targets'].to(device)
                masks = batch['masks'].to(device)

                outputs = model(sequences)
                masked_outputs = outputs * masks + (1 - masks) * (-1e9)
                masked_targets = targets * masks

                count = 0
                bl = 0.0
                for i in range(sequences.size(0)):
                    valid_idx = masks[i].nonzero(as_tuple=True)[0]
                    if len(valid_idx) < 5:
                        continue
                    valid_pred = masked_outputs[i][valid_idx]
                    valid_true = masked_targets[i][valid_idx]
                    bl += criterion(valid_pred.unsqueeze(0), valid_true.unsqueeze(0))
                    count += 1

                    # 计算 Top-5 指标
                    _, top5_idx = torch.topk(valid_pred, 5)
                    pred_sum = valid_true[top5_idx].sum().item()
                    _, true_top5_idx = torch.topk(valid_true, 5)
                    max_sum = valid_true[true_top5_idx].sum().item()
                    random_sum = 5 * valid_true.mean().item()

                    eval_pred_sum.append(pred_sum)
                    eval_ratio.append(pred_sum / max_sum if max_sum > 1e-6 else 0)
                    eval_final.append(
                        (pred_sum - random_sum) / (max_sum - random_sum + 1e-6)
                    )

                if count > 0:
                    eval_loss += bl / count
                    count += 1

        avg_eval_loss = eval_loss / len(val_loader) if len(val_loader) > 0 else 0
        mean_final = np.mean(eval_final) if eval_final else 0
        mean_ratio = np.mean(eval_ratio) if eval_ratio else 0
        mean_pred = np.mean(eval_pred_sum) if eval_pred_sum else 0

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, "
              f"Eval Loss={avg_eval_loss:.4f}, "
              f"Final={mean_final:.4f}, Ratio={mean_ratio:.4f}, "
              f"PredSum={mean_pred:.4f}")

        writer.add_scalar('eval/loss', avg_eval_loss, epoch)
        writer.add_scalar('eval/final_score', mean_final, epoch)
        writer.add_scalar('eval/ratio_pred', mean_ratio, epoch)

        # 保存最佳模型
        if mean_final > best_score:
            best_score = mean_final
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(cfg['output_dir'], 'best_model.pth'))
            print(f"  => 新最佳模型! final_score={best_score:.4f}")

    # 保存配置
    cfg['input_dim'] = len(all_features)
    cfg['num_stocks'] = num_stocks
    cfg['stockid2idx'] = stockid2idx
    cfg['feature_list'] = all_features
    with open(os.path.join(cfg['output_dir'], 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    with open(os.path.join(cfg['output_dir'], 'final_score.txt'), 'w') as f:
        f.write(f"Best epoch: {best_epoch}\nBest final_score: {best_score:.6f}\n")

    writer.close()
    print(f"\n训练完成! 最佳 epoch={best_epoch}, final_score={best_score:.4f}")
    return best_score


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    train_v3()

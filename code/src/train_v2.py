"""V2训练: 激进专家 + 布朗运动疯子专家 + 重新训练元调度器"""
import sys, os, json
sys.path.insert(0, 'code/src')
import numpy as np, pandas as pd
import torch, torch.nn.functional as F, joblib
from torch.utils.data import DataLoader
from tqdm import tqdm
import multiprocessing as mp, random

from ensemble_config import *
from ensemble_models import *
from utils import create_ranking_dataset_vectorized
from train import (
    feature_cloums_map, feature_engineer_func_map,
    _build_label_and_clean, set_seed, WeightedRankingLoss,
    calculate_ranking_metrics, RankingDataset, collate_fn
)

# ============================================================
# 数据准备（和之前一致）
# ============================================================
def prepare_data():
    full_df = pd.read_csv(TRAIN_FILE, dtype={'股票代码': str})
    full_df['股票代码'] = full_df['股票代码'].astype(str)
    full_df['日期'] = pd.to_datetime(full_df['日期'], format='mixed')

    all_stocks = sorted(full_df['股票代码'].unique())
    stockid2idx = {s: i for i, s in enumerate(all_stocks)}
    num_stocks = len(stockid2idx)

    # 全局特征工程（用全量数据训元调度器）
    fe = feature_engineer_func_map[FEATURE_NUM]
    fc = feature_cloums_map[FEATURE_NUM]

    df = full_df.sort_values(['股票代码','日期']).reset_index(drop=True)
    groups = [g.reset_index(drop=True) for _, g in df.groupby('股票代码', sort=False) if len(g) >= SEQUENCE_LENGTH + 10]

    print(f"特征工程 ({len(groups)} stocks)...")
    with mp.Pool(min(8, mp.cpu_count())) as pool:
        plist = list(tqdm(pool.imap(fe, groups), total=len(groups), desc='FE'))

    p = pd.concat(plist).reset_index(drop=True)
    p['instrument'] = p['股票代码'].map(stockid2idx)
    p = p.dropna(subset=['instrument'])
    p['instrument'] = p['instrument'].astype(np.int64)
    p = _build_label_and_clean(p, drop_small_open=True)
    p[fc] = p[fc].replace([np.inf, -np.inf], np.nan).dropna(subset=fc)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    p[fc] = scaler.fit_transform(p[fc])

    return full_df, p, fc, stockid2idx, num_stocks, scaler, SEQUENCE_LENGTH

# ============================================================
# 模型工厂（V2新增类型）
# ============================================================
def create_model(cfg, input_dim, num_stocks):
    t = cfg.get('type', 'transformer')
    if t == 'transformer':
        return StockTransformerExpert(input_dim, cfg, num_stocks)
    elif t == 'month_seasonal':
        return MonthSeasonalExpert(input_dim, cfg, num_stocks)
    elif t == 'aggressive':
        return AggressiveExpert(input_dim, cfg, num_stocks)
    elif t == 'brownian':
        return BrownianNoiseExpert(input_dim, cfg, num_stocks)
    elif t == 'statarb':
        return StatArbRegressionExpert(input_dim, cfg, num_stocks)
    elif t == 'conv':
        return ConvStockExpert(input_dim, cfg, num_stocks)
    return None

# ============================================================
# 训练函数
# ============================================================
def train_expert(model, cfg, train_data, features, seq_len, device, name):
    is_brownian = (cfg.get('type') == 'brownian')

    ts, tt, tr, tsi = create_ranking_dataset_vectorized(train_data, features, seq_len)
    if len(ts) == 0: return None

    ds = RankingDataset(ts, tt, tr, tsi)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)

    criterion = WeightedRankingLoss(
        k=5, temperature=1.0, weight_factor=TOP5_WEIGHT,
        pairwise_weight=PAIRWISE_WEIGHT, base_weight=BASE_WEIGHT
    )

    # 激进专家用更高学习率
    lr = LEARNING_RATE * (3.0 if cfg.get('type') == 'aggressive' else 1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=lr * 0.01
    )

    best_score = -float('inf')
    best_state = None
    patience = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        steps = 0

        # 布朗运动噪声进度
        noise_progress = epoch / NUM_EPOCHS if is_brownian else 0.5

        for batch in dl:
            seq = batch['sequences'].to(device)
            masks = batch['masks'].to(device)
            rel = batch['relevance'].to(device)

            optimizer.zero_grad()

            if is_brownian:
                scores = model(seq, epoch_progress=noise_progress, add_noise=True)
            else:
                scores = model(seq)

            masked = scores * masks + (1 - masks) * (-1e9)
            loss = None
            B = seq.size(0)
            for i in range(B):
                vi = masks[i].nonzero().squeeze()
                if vi.numel() <= 1: continue
                if vi.dim() == 0: vi = vi.unsqueeze(0)
                l = criterion(masked[i][vi].unsqueeze(0), rel[i][vi].float().unsqueeze(0))
                loss = loss + l if loss is not None else l

            if loss is not None:
                (loss / B).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                train_loss += loss.item() / B
            steps += 1

        scheduler.step()
        train_loss /= max(steps, 1)

        if (epoch + 1) % 5 == 0:
            noise_str = f" Noise:{noise_progress:.2f}" if is_brownian else ""
            print(f"  [{name}] E{epoch+1:2d} Loss:{train_loss:.4f}{noise_str}")

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f'expert_{name}.pth'))
    print(f"  [{name}] 已保存")
    return train_loss

# ============================================================
# 训练元调度器（使用全部专家）
# ============================================================
def train_meta_all(experts, meta, train_data, features, seq_len, device):
    ts, tt, tr, tsi = create_ranking_dataset_vectorized(train_data, features, seq_len)
    if len(ts) == 0: return

    ds = RankingDataset(ts, tt, tr, tsi)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)

    print("收集专家预测...")
    all_scores, all_tgt, all_mask = [], [], []
    with torch.no_grad():
        for batch in tqdm(dl, desc="专家推理"):
            seq = batch['sequences'].to(device)
            batch_scores = []
            for e in experts:
                e.eval()
                if hasattr(e, 'predict_with_mc_dropout'):
                    batch_scores.append(e.predict_with_mc_dropout(seq, num_samples=5))
                else:
                    batch_scores.append(e(seq))
            all_scores.append(torch.stack(batch_scores, dim=-1))
            all_tgt.append(batch['targets'])
            all_mask.append(batch['masks'])

    print(f"训练元调度器 ({META_EPOCHS} epochs)...")
    opt = torch.optim.Adam(meta.parameters(), lr=META_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=META_EPOCHS//3, T_mult=2, eta_min=META_LR*0.01)

    for epoch in range(META_EPOCHS):
        meta.train()
        total_loss = 0; nb = 0
        for i in range(len(all_scores)):
            es = all_scores[i].to(device)
            tg = all_tgt[i].to(device)
            mk = all_mask[i].to(device)

            opt.zero_grad()
            final = meta(es)
            mf = final * mk + (1 - mk) * (-1e9)

            loss = None
            B = es.size(0)
            for j in range(B):
                vi = mk[j].nonzero().squeeze()
                if vi.numel() <= 1: continue
                if vi.dim() == 0: vi = vi.unsqueeze(0)
                vp = mf[j][vi]; vt = tg[j][vi]
                _, si = torch.sort(vt, descending=True)
                r = torch.zeros_like(vt)
                r[si] = torch.arange(len(vt), 0, -1, device=device, dtype=torch.float32)
                l = F.mse_loss(vp, r)
                loss = loss + l if loss is not None else l

            if loss is not None:
                (loss / B).backward()
                opt.step()
                total_loss += loss.item() / B
                nb += 1
        sch.step()
        if (epoch + 1) % 5 == 0:
            print(f"  [Meta] E{epoch+1} Loss:{total_loss/max(nb,1):.4f}")

    torch.save(meta.state_dict(), os.path.join(OUTPUT_DIR, 'meta_aggregator.pth'))

# ============================================================
# Main
# ============================================================
def main():
    set_seed(RANDOM_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 准备数据
    print("\n=== 数据准备 ===")
    full_df, processed, features, stockid2idx, num_stocks, scaler, seq_len = prepare_data()
    input_dim = len(features)
    print(f"特征: {input_dim}, 股票: {num_stocks}, 样本: {len(processed)}")

    # 2. 训练两个新专家
    new_experts = [c for c in EXPERT_CONFIGS if c['type'] in ('aggressive', 'brownian', 'statarb')]
    print(f"\n=== 训练 {len(new_experts)} 个新专家 ===")

    for cfg in new_experts:
        name = cfg['name']
        exp_type = cfg['type']
        print(f"\n--- {name} ({exp_type}) ---")
        model = create_model(cfg, input_dim, num_stocks).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"参数量: {n_params:,}")
        train_expert(model, cfg, processed, features, seq_len, device, name)

    # 3. 加载所有专家（V1 6个 + V2 2个）
    print(f"\n=== 加载全部专家 ===")
    experts = []
    for cfg in EXPERT_CONFIGS:
        name = cfg['name']
        path = os.path.join(OUTPUT_DIR, f'expert_{name}.pth')
        if not os.path.exists(path):
            print(f"  跳过 {name}")
            continue
        m = create_model(cfg, input_dim, num_stocks).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        experts.append(m)
        print(f"  {name} ✓")
    print(f"共 {len(experts)} 个专家")

    # 4. 重新训练元调度器
    print(f"\n=== 重新训练元调度器 ===")
    meta = MetaAggregator(len(experts), num_stocks, hidden_dim=META_HIDDEN_DIM).to(device)
    train_meta_all(experts, meta, processed, features, seq_len, device)

    # 5. 保存配置
    final_cfg = {
        'sequence_length': SEQUENCE_LENGTH,
        'feature_num': FEATURE_NUM,
        'input_dim': input_dim,
        'expert_configs': EXPERT_CONFIGS,
        'num_stocks': num_stocks,
        'stockid2idx': stockid2idx,
        'feature_list': features,
        'mc_samples': MC_SAMPLES,
    }
    json.dump(final_cfg, open(os.path.join(OUTPUT_DIR, 'ensemble_config.json'), 'w'), indent=2, ensure_ascii=False)
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))

    print(f"\n=== V2训练完成! ===")
    print(f"专家: {len(experts)} 个 (6 V1 + 2 V2)")
    print(f"输出: {OUTPUT_DIR}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

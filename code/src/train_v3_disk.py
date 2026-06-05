"""
V3 磁盘版训练 —— 解决 OOM，支持大数据集
- 特征/样本保存到磁盘，DataLoader 按需加载
- Top 100 特征筛选 + AMP 混合精度
"""
import os, json, random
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
import joblib
import multiprocessing as mp
from collections import defaultdict
from functools import partial

# Existing imports
from model import StockTransformer
from train_v3 import ImprovedStockTransformer
from train import feature_cloums_map, feature_engineer_func_map, RankingDataset, collate_fn
from train_v3 import (fillna_by_stock, add_cross_sectional_features,
                       LambdaRankLoss, ImprovedLambdaRankLoss, set_seed)
from train import _build_label_and_clean
from utils import engineer_features_158plus39

BATCH_SIZE = 6
NUM_EPOCHS = 60
SEQUENCE_LENGTH = 60
OUTPUT_DIR = './model/v3_disk'
os.makedirs(OUTPUT_DIR, exist_ok=True)


class DiskRankingDataset(Dataset):
    """从磁盘加载训练样本，每次只读一个 batch"""
    def __init__(self, data_dir):
        import glob
        self.files = sorted(glob.glob(os.path.join(data_dir, 'sample_*.npz')))
        print(f"DiskDataset: {len(self.files)} 个样本")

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


def save_dataset_to_disk(sequences, targets, relevance_scores, stock_indices, out_dir):
    """保存样本到磁盘"""
    os.makedirs(out_dir, exist_ok=True)
    for i in tqdm(range(len(sequences)), desc="保存样本"):
        np.savez_compressed(
            os.path.join(out_dir, f'sample_{i:05d}.npz'),
            seqs=sequences[i],
            targs=targets[i],
            relev=relevance_scores[i],
            stocks=np.array(stock_indices[i], dtype=np.int64),
        )


def create_dataset_disk(data, features, sequence_length, out_dir, min_window_end_date=None):
    """流式创建样本并直接保存到磁盘，不占用内存"""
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
        del date_windows[date]  # free memory

    print(f"保存 {count} 个样本到 {out_dir}")
    return count


def train_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch, writer):
    """带 AMP 混合精度的训练"""
    model.train()
    total_loss = 0
    global_step = 0

    for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
        sequences = batch['sequences'].to(device)
        targets = batch['targets'].to(device)
        masks = batch['masks'].to(device)

        optimizer.zero_grad()

        with autocast():
            outputs = model(sequences)
            masked_outputs = outputs * masks + (1 - masks) * (-1e9)
            masked_targets = targets * masks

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
            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += batch_loss.item()
            global_step += 1

    return total_loss / len(dataloader) if len(dataloader) > 0 else 0


def eval_epoch(model, dataloader, criterion, device, epoch):
    model.eval()
    total_loss = 0
    eval_pred_sum = []
    eval_ratio = []
    eval_final = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Eval {epoch+1}"):
            sequences = batch['sequences'].to(device)
            targets = batch['targets'].to(device)
            masks = batch['masks'].to(device)

            with autocast():
                outputs = model(sequences)
                masked_outputs = outputs * masks + (1 - masks) * (-1e9)
                masked_targets = targets * masks

                bl = 0.0
                count = 0
                for i in range(sequences.size(0)):
                    valid_idx = masks[i].nonzero(as_tuple=True)[0]
                    if len(valid_idx) < 5:
                        continue
                    valid_pred = masked_outputs[i][valid_idx]
                    valid_true = masked_targets[i][valid_idx]
                    bl += criterion(valid_pred.unsqueeze(0), valid_true.unsqueeze(0))
                    count += 1

                    _, top5_idx = torch.topk(valid_pred, 5)
                    pred_sum = valid_true[top5_idx].sum().item()
                    _, true_top5_idx = torch.topk(valid_true, 5)
                    max_sum = valid_true[true_top5_idx].sum().item()
                    random_sum = 5 * valid_true.mean().item()
                    eval_pred_sum.append(pred_sum)
                    eval_ratio.append(pred_sum / max_sum if max_sum > 1e-6 else 0)
                    eval_final.append((pred_sum - random_sum) / (max_sum - random_sum + 1e-6))

                if count > 0:
                    total_loss += bl.item() / count

    return (total_loss / len(dataloader) if len(dataloader) > 0 else 0,
            np.mean(eval_final) if eval_final else 0,
            np.mean(eval_ratio) if eval_ratio else 0,
            np.mean(eval_pred_sum) if eval_pred_sum else 0)


def main():
    set_seed(42)

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"设备: {device}")

    # ======== 1. 数据加载 ========
    full_df = pd.read_csv('./data/train_updated.csv', dtype={'股票代码': str})
    full_df['日期'] = pd.to_datetime(full_df['日期'])

    last_date = full_df['日期'].max()
    val_start = last_date - pd.DateOffset(months=3)
    val_context_start = val_start - pd.tseries.offsets.BDay(SEQUENCE_LENGTH)

    train_df = full_df[full_df['日期'] < val_start].copy()
    val_df = full_df[full_df['日期'] >= val_context_start].copy()

    # 为节省内存，只取最近12个月训练数据
    train_cutoff = train_df['日期'].max() - pd.DateOffset(months=12)
    train_df = train_df[train_df['日期'] >= train_cutoff]

    print(f"训练集: {train_df['日期'].min().date()} ~ {train_df['日期'].max().date()}")
    print(f"验证集: {val_df['日期'].min().date()} ~ {val_df['日期'].max().date()}")

    all_stock_ids = sorted(full_df['股票代码'].unique())
    stockid2idx = {sid: i for i, sid in enumerate(all_stock_ids)}
    num_stocks = len(stockid2idx)

    # ======== 2. 特征工程 ========
    fe = engineer_features_158plus39
    fc_orig = [c for c in feature_cloums_map['158+39'] if c != 'instrument']

    # Top 100 特征（基于互信息分析）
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
        'CORR5', 'QTLD20', 'QTLD60', 'VMA30', 'QTLU5', 'SUMD60', 'CNTD20',
        'CNTP60', 'IMXD10', 'RSQR20', 'VSTD60', 'CORD5', 'SUMD30', 'IMAX20',
        'RSV10', 'macd_signal', 'volume_ratio', 'VSUMP60', 'MAX10', 'RANK30',
        'WVMA60', 'SUMN30', 'CNTP30', 'QTLD10', 'RSV5', 'SUMP10', 'VSUMN60']

    used_features = [f for f in TOP_FEATURES if f in fc_orig]
    print(f"使用 {len(used_features)} 个精选特征")

    def process_data(df, desc):
        df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
        groups = [g.reset_index(drop=True) for _, g in df.groupby('股票代码', sort=False)]
        with mp.Pool(min(6, mp.cpu_count())) as pool:
            plist = list(tqdm(pool.imap(fe, groups), total=len(groups), desc=desc))
        p = pd.concat(plist).reset_index(drop=True)
        p['instrument'] = p['股票代码'].map(stockid2idx)
        p = p.dropna(subset=['instrument'])
        p['instrument'] = p['instrument'].astype(np.int64)
        p['日期'] = pd.to_datetime(p['日期'])
        p = _build_label_and_clean(p, drop_small_open=False)
        p[fc_orig] = p[fc_orig].replace([np.inf, -np.inf], np.nan)
        p = fillna_by_stock(p, fc_orig)
        p = add_cross_sectional_features(p, fc_orig)
        return p

    train_data = process_data(train_df, "训练特征")
    val_data = process_data(val_df, "验证特征")

    cs_cols = [c for c in train_data.columns if c.startswith('CS_')]
    all_features = used_features + cs_cols
    print(f"特征维度: {len(all_features)}")

    # StandardScaler
    scaler = StandardScaler()
    train_data[all_features] = scaler.fit_transform(train_data[all_features])
    val_data[all_features] = scaler.transform(val_data[all_features])
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))

    # ======== 3. 创建磁盘数据集 ========
    import shutil
    train_dir = os.path.join(OUTPUT_DIR, 'train_samples')
    val_dir = os.path.join(OUTPUT_DIR, 'val_samples')
    shutil.rmtree(train_dir, ignore_errors=True)
    shutil.rmtree(val_dir, ignore_errors=True)

    n_train = create_dataset_disk(train_data, all_features, SEQUENCE_LENGTH, train_dir)
    n_val = create_dataset_disk(val_data, all_features, SEQUENCE_LENGTH, val_dir,
                                min_window_end_date=val_start.strftime('%Y-%m-%d'))
    print(f"训练样本: {n_train}, 验证样本: {n_val}")

    train_dataset = DiskRankingDataset(train_dir)
    val_dataset = DiskRankingDataset(val_dir)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=2, pin_memory=True)

    # ======== 4. 模型 ========
    model = ImprovedStockTransformer(input_dim=len(all_features), config={
        'sequence_length': SEQUENCE_LENGTH, 'd_model': 256,
        'nhead': 4, 'num_layers': 3, 'dim_feedforward': 512, 'dropout': 0.12,
    }, num_stocks=num_stocks).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    criterion = ImprovedLambdaRankLoss(k=5, sigma=2.0, inner_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    amp_scaler = GradScaler()

    writer = SummaryWriter(log_dir=os.path.join(OUTPUT_DIR, 'log'))
    best_score = -float('inf')
    best_epoch = 0

    # ======== 5. 训练 ========
    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, amp_scaler, device, epoch, writer)
        eval_loss, final_score, ratio, pred_sum = eval_epoch(model, val_loader, criterion, device, epoch)
        scheduler.step()

        print(f"Epoch {epoch+1}: TrainLoss={train_loss:.4f} EvalLoss={eval_loss:.4f} "
              f"Final={final_score:.4f} Ratio={ratio:.4f} Pred={pred_sum:.4f}")

        writer.add_scalar('eval/final_score', final_score, epoch)
        writer.add_scalar('eval/loss', eval_loss, epoch)

        if final_score > best_score:
            best_score = final_score
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model.pth'))
            print(f"  => 最佳模型! final_score={best_score:.4f}")

    # 保存配置
    cfg = {
        'sequence_length': SEQUENCE_LENGTH, 'd_model': 256, 'nhead': 4,
        'num_layers': 3, 'dim_feedforward': 512, 'dropout': 0.12,
        'feature_num': '158+39', 'input_dim': len(all_features),
        'feature_list': all_features, 'num_stocks': num_stocks,
        'stockid2idx': stockid2idx,
    }
    json.dump(cfg, open(os.path.join(OUTPUT_DIR, 'config.json'), 'w'), indent=2, ensure_ascii=False)

    writer.close()
    print(f"\n训练完成! 最佳 final_score={best_score:.4f} (epoch {best_epoch})")
    # 清理磁盘样本
    shutil.rmtree(train_dir, ignore_errors=True)
    shutil.rmtree(val_dir, ignore_errors=True)
    return best_score


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

import argparse
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.utils import resample
from cast.model import StrongGRNPredictor, quantile_confidence

torch.serialization.add_safe_globals([TensorDataset])

def plot_confusion_matrix(y_true_bin, y_pred_bin, k_val):
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true_bin, y_pred_bin)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Boost', 'Boost'],
                yticklabels=['No Boost', 'Boost'])
    plt.title(f"Confusion Matrix (K={k_val})")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.savefig(f"confusion_matrix_k{k_val}.png", dpi=300); plt.close()

def plot_enhanced_scatter(y_true, y_med, y_low, y_high, metrics, k_val):
    import matplotlib
    matplotlib.use('Agg')
    fig, ax = plt.subplots(figsize=(14, 8))

    best_t = metrics.get('best_t', 100)

    conf = quantile_confidence(y_low, y_med, y_high)

    pos_mask = y_true > 0
    neg_mask = y_true == 0

    false_alarms_cnt = np.sum((neg_mask) & (conf > best_t) & (y_med > 0))
    missed_cnt = np.sum((pos_mask) & ((conf <= best_t) | (y_med <= 0)))
    total_neg = np.sum(neg_mask)
    total_pos = np.sum(pos_mask)

    ax.scatter(y_true[pos_mask], y_med[pos_mask], color='blue', alpha=0.4, s=15,
                label=f'Positive Samples (Total: {total_pos})')
    ax.scatter(y_true[neg_mask], y_med[neg_mask], color='red', alpha=0.4, s=15,
                label=f'Negative Samples (Total: {total_neg})')

    max_v = max(y_true.max(), y_med.max())
    ax.plot([0, max_v], [0, max_v], '--k', alpha=0.3, label='Ideal y=x')

    info_text = (
        f"--- Metrics (K={k_val}) ---\n\n"
        f"F1-Score:    {metrics.get('f1', 0.0):.4f}\n"
        f"MCC:         {metrics.get('mcc', 0.0):.4f}\n"
        f"Precision:   {metrics.get('prec', 0.0):.4f}\n"
        f"Recall:      {metrics.get('rec', 0.0):.4f}\n"
        f"Spearman:    {metrics.get('spearman', 0.0):.4f}\n\n"
        f"--- Uncertainty & Reg ---\n\n"
        f"PICP(90%):   {metrics.get('picp', 0.0):.2%}\n"
        f"MAE(Boost):  {metrics.get('mae', 0.0):.4f}\n"
        f"MPIW(Width):  {metrics.get('mpiw', 0.0):.4f}\n\n"
        f"--- Error Analysis ---\n\n"
        f"High-Conf False Alarms:\n"
        f"  {false_alarms_cnt} / {total_neg} ({false_alarms_cnt/total_neg*100:.1f}%)\n\n"
        f"Missed Boosts:\n"
        f"  {missed_cnt} / {total_pos} ({missed_cnt/total_pos*100:.1f}%)\n\n"
        f"--- Decision Gate ---\n\n"
        f"Logic: Conf > {best_t:.2f} & q_50 > 0"
    )

    plt.subplots_adjust(right=0.72)

    fig.text(0.75, 0.5, info_text,
             fontsize=12, family='monospace', verticalalignment='center',
             bbox=dict(boxstyle='round,pad=1', facecolor='aliceblue', alpha=1, edgecolor='navy'))

    ax.set_title(f"K={k_val} Prediction Analysis (Gated)", fontsize=14)
    ax.set_xlabel("True Enhancement", fontsize=12)
    ax.set_ylabel("Predicted q50 (Median)", fontsize=12)

    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.1), ncol=2)
    ax.grid(True, alpha=0.2)

    plt.savefig(f"gated_analysis_k{k_val}.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_quantile_mean_trend(y_true, y_med, k_val):
    y_t = y_true
    y_m = y_med

    bins = np.concatenate([[-0.5, 0.5], np.arange(1, 42, 2)])
    bin_centers = []
    mean_preds = []
    std_preds = []

    for i in range(len(bins)-1):
        idx = np.where((y_t > bins[i]) & (y_t <= bins[i+1]))[0]

        if len(idx) >= 10:
            center = (bins[i] + bins[i+1]) / 2 if i > 0 else 0
            bin_centers.append(center)
            mean_preds.append(np.mean(y_m[idx]))
            std_preds.append(np.std(y_m[idx]))
        else:
            # print(f"Bin {bins[i]}~{bins[i+1]} skipped: only {len(idx)} samples.")
            continue

    plt.figure(figsize=(8, 6))

    plt.plot([-1, 40], [-1, 40], '--', color='gray', alpha=0.6, label='Ideal y=x')

    if bin_centers:
        plt.errorbar(bin_centers, mean_preds, yerr=std_preds, fmt='o',
                     color='forestgreen', ecolor='lightgreen', elinewidth=2, capsize=3,
                     markersize=6, label='Mean Predicted $q_{50}$')

    plt.xlim(-1, 40)
    plt.ylim(0, 40)
    plt.xlabel('True Value (Grouped in Bins)', fontsize=12)
    plt.ylabel('Average Predicted $q_{50}$', fontsize=12)
    plt.title(f'Mean Prediction Trend (K={k_val})', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.2)

    plt.savefig(f"mean_trend_k{k_val}.png", dpi=300)
    plt.close()

def train_model_for_k(k_val, calibration_data, negative_data, output, device_name):
    device = torch.device(device_name)
    quantiles = [0.05, 0.5, 0.95]

    print("Loading calibration and negative-sample data...")
    print("Loading data with 1:4.17 positive/negative resampling...")
    ds1 = torch.load(calibration_data, map_location='cpu', weights_only=False)
    ds2 = torch.load(negative_data, map_location='cpu', weights_only=False)

    def get_x_y(ds):
        if isinstance(ds, torch.utils.data.TensorDataset):
            return ds.tensors[0], ds.tensors[1]
        return ds['x'], ds['y']

    x1, y1 = get_x_y(ds1)
    x2, _temp_y2 = get_x_y(ds2)
    y2 = torch.zeros_like(_temp_y2)

    n_pos = len(x1)
    target_n_neg = int(n_pos * 4.17)

    if len(x2) > target_n_neg:
        indices_neg = torch.randperm(len(x2))[:target_n_neg]
        x2_sampled, y2_sampled = x2[indices_neg], y2[indices_neg]
    else:
        indices_neg = torch.randint(0, len(x2), (target_n_neg,))
        x2_sampled, y2_sampled = x2[indices_neg], y2[indices_neg]

    X_all = torch.cat([x1, x2_sampled], dim=0).float()
    y_all = torch.cat([y1, y2_sampled], dim=0).float().flatten()

    print(f"Rebalanced: pos={n_pos}, neg={len(x2_sampled)} (ratio {len(x2_sampled)/n_pos:.2f})")

    X_mean, X_std = X_all.mean(dim=0), X_all.std(dim=0)
    X_norm = (X_all - X_mean) / (X_std + 1e-6)

    indices = torch.randperm(len(X_norm))
    train_idx = indices[:int(len(indices) * 0.9)]
    val_idx = indices[int(len(indices) * 0.9):]

    train_ds = TensorDataset(X_norm[train_idx], y_all[train_idx].view(-1, 1))
    val_ds = TensorDataset(X_norm[val_idx], y_all[val_idx].view(-1, 1))

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512)

    model = StrongGRNPredictor(input_dim=1536).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

    best_MAE = 999.0
    patience, counter = 15, 0

    print(f"Start training | objective: validation MAE | K={k_val}")

    for epoch in range(1, 151):
        model.train()
        for b_x, b_y in train_loader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            optimizer.zero_grad()
            q_tensor = torch.tensor(quantiles).to(device) # [0.05, 0.5, 0.95]
            q_weights = torch.tensor([1.0, 1.0, 1.0]).to(device)

            preds = model(b_x)

            errors = b_y - preds
            individual_losses = torch.max(q_tensor * errors, (q_tensor - 1) * errors) # [batch, 3]

            loss = (individual_losses.mean(0) * q_weights).sum()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0);
            optimizer.step()

        model.eval()
        all_p, all_t = [], []
        with torch.no_grad():
            for b_x, b_y in val_loader:
                all_p.append(model(b_x.to(device)).cpu().numpy())
                all_t.append(b_y.numpy())

        preds_raw = np.concatenate(all_p)
        y_low, y_med, y_high = preds_raw[:, 0], preds_raw[:, 1], preds_raw[:, 2]
        y_true = np.concatenate(all_t).flatten()

        conf = quantile_confidence(y_low, y_med, y_high)
        binary_true = (y_true > 0).astype(int)

        best_epoch_mae = float('inf')
        best_threshold = 0.5

        for t in np.arange(0.1, 0.9, 0.02):
            y_temp_gated = np.where((conf > t) & (y_med > 0), y_med, 0.0)
            temp_mae = mean_absolute_error(y_true, y_temp_gated)

            if temp_mae < best_epoch_mae:
                best_epoch_mae = temp_mae
                best_threshold = t

        y_med_gated = np.where((conf > best_threshold) & (y_med > 0), y_med, 0.0)
        binary_pred = (y_med_gated > 0).astype(int)

        f1 = f1_score(binary_true, binary_pred, zero_division=0)

        prec = precision_score(binary_true, binary_pred, zero_division=0)
        rec = recall_score(binary_true, binary_pred, zero_division=0)
        spearman = spearmanr(y_true, y_med_gated)[0] if len(np.unique(y_med_gated)) > 1 else 0.0
        eps = 1e-3
        in_bounds = (y_true >= y_low - eps) & (y_true <= y_high + eps)
        picp = np.mean(in_bounds)

        mpiw = np.mean(y_high - y_low)

        current_val_mae = mean_absolute_error(y_true, y_med_gated)

        # 4. MCC (Matthews Correlation Coefficient)
        from sklearn.metrics import matthews_corrcoef
        mcc = matthews_corrcoef(binary_true, binary_pred) if len(np.unique(binary_pred)) > 1 else 0.0

        print(f"Ep {epoch:02d} | Thr: {best_threshold:.2f} | MAE: {current_val_mae:.3f} |F1: {f1:.3f} | MCC: {mcc:.3f} | PICP: {picp:.2%} | MPIW: {mpiw:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | Sp: {spearman:.3f}")

        if current_val_mae < best_MAE:
            best_MAE = current_val_mae
            counter = 0
            torch.save({
                'state': model.state_dict(),
                'mean': X_mean,
                'std': X_std,
                'best_threshold': best_threshold
            }, output)

            m_dict = {
                "f1": f1, "prec": prec, "rec": rec,
                "spearman": spearman, "best_t": best_threshold,
                "mcc": mcc, "picp": picp, "mae": current_val_mae, "mpiw": mpiw
            }

            plot_enhanced_scatter(y_true, y_med_gated, y_low, y_high, m_dict, k_val)
        else:
            counter += 1
            if counter >= patience: break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the CAST 1.5B calibration regressor")
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--negative-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train_model_for_k(30000000, args.calibration_data, args.negative_data, args.output, args.device)

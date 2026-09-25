import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import json

DEVICE     = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
SEQ_LEN    = 5
N_ENSEMBLE = 5
SEEDS      = [42, 7, 13, 99, 2024]

print(f"Device: {DEVICE}")


class Normalizer:
    def __init__(self):
        self.mean = None
        self.std  = None

    def fit(self, x):
        self.mean = x.mean(0)
        self.std  = x.std(0).clamp(min=1e-8)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


class SeqDataset(Dataset):
    def __init__(self, X, Yp, Yr):
        self.X, self.Yp, self.Yr = X, Yp, Yr

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Yp[i], self.Yr[i]


class ForwardLSTM(nn.Module):
    def __init__(self, input_size=4, hidden=128, n_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, n_layers,
                            batch_first=True, dropout=0.1)
        self.pos_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, 32),    nn.SiLU(),
            nn.Linear(32, 3),
        )
        self.rot_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, 32),    nn.SiLU(),
            nn.Linear(32, 6),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        return self.pos_head(h), self.rot_head(h)


def build_sequences(df, seq_len=SEQ_LEN):
    act_cols = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
    pos_cols = ['x', 'y', 'z']
    rot_cols = ['r6d_1', 'r6d_2', 'r6d_3', 'r6d_4', 'r6d_5', 'r6d_6']

    seqs, pos_t, rot_t, splits = [], [], [], []

    for case, grp in df.groupby('case'):
        grp = grp.sort_values('frame').reset_index(drop=True)
        acts = grp[act_cols].values.astype(np.float32)
        pos  = grp[pos_cols].values.astype(np.float32)
        rot  = grp[rot_cols].values.astype(np.float32)
        sp   = grp['split'].iloc[0]

        for i in range(seq_len - 1, len(grp)):
            seqs.append(acts[i - seq_len + 1: i + 1])
            pos_t.append(pos[i])
            rot_t.append(rot[i])
            splits.append(sp)

    X  = torch.tensor(np.stack(seqs), dtype=torch.float32)
    Yp = torch.tensor(np.stack(pos_t), dtype=torch.float32)
    Yr = torch.tensor(np.stack(rot_t), dtype=torch.float32)
    return X, Yp, Yr, np.array(splits)


def train_one(seed, X_tr, Yp_tr_n, Yr_tr, X_te, norm_pos):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_val = int(0.2 * len(X_tr))
    idx   = torch.randperm(len(X_tr))
    tri, vali = idx[n_val:], idx[:n_val]

    tr_loader  = DataLoader(SeqDataset(X_tr[tri],  Yp_tr_n[tri],  Yr_tr[tri]),
                            batch_size=64, shuffle=True)
    val_loader = DataLoader(SeqDataset(X_tr[vali], Yp_tr_n[vali], Yr_tr[vali]),
                            batch_size=256)

    model = ForwardLSTM().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-6)
    mse   = nn.MSELoss()

    best_val, best_state, patience, counter = 1e9, None, 60, 0

    for epoch in range(600):
        model.train()
        for xb, yp_n, yr in tr_loader:
            xb, yp_n, yr = xb.to(DEVICE), yp_n.to(DEVICE), yr.to(DEVICE)
            pp, rp = model(xb)
            loss = mse(pp, yp_n) + 5.0 * mse(rp, yr)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yp_n, yr in val_loader:
                xb, yp_n, yr = xb.to(DEVICE), yp_n.to(DEVICE), yr.to(DEVICE)
                pp, rp = model(xb)
                vl += (mse(pp, yp_n) + 5.0 * mse(rp, yr)).item()
        vl /= len(val_loader)

        if vl < best_val:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"    seed={seed} early stop epoch {epoch+1}")
                break

        if (epoch + 1) % 100 == 0:
            print(f"    seed={seed}  epoch {epoch+1:3d}  val={vl:.5f}  best={best_val:.5f}")

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    with torch.no_grad():
        p_pred, r_pred = model(X_te.to(DEVICE))
        p_mm = norm_pos.inverse(p_pred.cpu())
    return p_mm, r_pred.cpu(), best_state


def train():
    df = pd.read_csv("robot_data_new.csv")
    print(f"Total rows: {len(df)}")
    print(f"Cases: {sorted(df['case'].unique())}")

    X, Yp, Yr, splits = build_sequences(df)
    tr_idx = torch.tensor(np.where(splits == 'train')[0], dtype=torch.long)
    te_idx = torch.tensor(np.where(splits == 'test')[0],  dtype=torch.long)

    X_tr, Yp_tr, Yr_tr = X[tr_idx], Yp[tr_idx], Yr[tr_idx]
    X_te, Yp_te, Yr_te = X[te_idx], Yp[te_idx], Yr[te_idx]
    print(f"Sequences — Train: {len(X_tr)}  Test: {len(X_te)}")

    norm_pos  = Normalizer().fit(Yp_tr)
    Yp_tr_n   = norm_pos.transform(Yp_tr)

    all_p, all_r = [], []
    for i, seed in enumerate(SEEDS):
        print(f"\nModel {i+1}/{N_ENSEMBLE}  seed={seed}")
        p_mm, r_pred, state = train_one(seed, X_tr, Yp_tr_n, Yr_tr, X_te, norm_pos)
        all_p.append(p_mm)
        all_r.append(r_pred)
        torch.save(state, f"forward_lstm_{seed}.pt")

    p_ens = torch.stack(all_p).mean(0)
    r_ens = torch.stack(all_r).mean(0)

    pos_err = (p_ens - Yp_te).norm(dim=1)
    rot_mae = (r_ens - Yr_te).abs().mean(dim=1)

    print(f"\n{'='*50}")
    print(f"FK LSTM ENSEMBLE ({N_ENSEMBLE}x) TEST RESULTS")
    print(f"{'='*50}")
    print(f"Position (mm):  mean={pos_err.mean():.2f}  median={pos_err.median():.2f}  "
          f"p90={torch.quantile(pos_err,0.9):.2f}  max={pos_err.max():.2f}")
    print(f"Rotation MAE:   mean={rot_mae.mean():.4f}  median={rot_mae.median():.4f}")
    print(f"Workspace:  x=[{Yp_te[:,0].min():.0f},{Yp_te[:,0].max():.0f}]  "
          f"y=[{Yp_te[:,1].min():.0f},{Yp_te[:,1].max():.0f}]  "
          f"z=[{Yp_te[:,2].min():.0f},{Yp_te[:,2].max():.0f}] mm")

    np.save("norm_pos_lstm.npy",
            np.stack([norm_pos.mean.numpy(), norm_pos.std.numpy()]))

    try:
        with open("metrics_new.json") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        metrics = {}

    metrics.update({
        'lstm_fk_pos_mean_mm':   float(pos_err.mean()),
        'lstm_fk_pos_median_mm': float(pos_err.median()),
        'lstm_fk_pos_p90_mm':    float(torch.quantile(pos_err, 0.9)),
        'lstm_fk_pos_max_mm':    float(pos_err.max()),
        'lstm_fk_rot_mae':       float(rot_mae.mean()),
        'lstm_seq_len':          SEQ_LEN,
        'lstm_n_ensemble':       N_ENSEMBLE,
    })
    with open("metrics_new.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: forward_lstm_*.pt  norm_pos_lstm.npy  metrics_new.json")


if __name__ == '__main__':
    train()

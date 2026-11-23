import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
SEEDS  = [42, 7, 13, 99, 2024]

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


class MemorylessMLP(nn.Module):
    def __init__(self, input_size=4, hidden=256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_size, hidden), nn.SiLU(), nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden),     nn.SiLU(), nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden),     nn.SiLU(), nn.BatchNorm1d(hidden),
            nn.Linear(hidden, 128),        nn.SiLU(),
        )
        self.pos_head = nn.Sequential(
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 32),  nn.SiLU(),
            nn.Linear(32, 3),
        )
        self.rot_head = nn.Sequential(
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 32),  nn.SiLU(),
            nn.Linear(32, 6),
        )

    def forward(self, x):
        h = self.backbone(x)
        return self.pos_head(h), self.rot_head(h)


def train_one(seed, X_tr, Yp_tr_n, Yr_tr, X_te, norm_pos):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_val = int(0.2 * len(X_tr))
    idx   = torch.randperm(len(X_tr))
    tri, vali = idx[n_val:], idx[:n_val]

    tr_ds  = TensorDataset(X_tr[tri],  Yp_tr_n[tri],  Yr_tr[tri])
    val_ds = TensorDataset(X_tr[vali], Yp_tr_n[vali], Yr_tr[vali])
    tr_loader  = DataLoader(tr_ds,  batch_size=64,  shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = MemorylessMLP().to(DEVICE)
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
    return p_mm, r_pred.cpu()


def main():
    df = pd.read_csv("robot_data_new.csv")
    act_cols = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
    pos_cols = ['x', 'y', 'z']
    rot_cols = ['r6d_1', 'r6d_2', 'r6d_3', 'r6d_4', 'r6d_5', 'r6d_6']

    X   = torch.tensor(df[act_cols].values, dtype=torch.float32)
    Yp  = torch.tensor(df[pos_cols].values, dtype=torch.float32)
    Yr  = torch.tensor(df[rot_cols].values, dtype=torch.float32)
    sp  = df['split'].values

    tr = torch.tensor(np.where(sp == 'train')[0], dtype=torch.long)
    te = torch.tensor(np.where(sp == 'test')[0],  dtype=torch.long)
    X_tr,  Yp_tr,  Yr_tr  = X[tr],  Yp[tr],  Yr[tr]
    X_te,  Yp_te,  Yr_te  = X[te],  Yp[te],  Yr[te]
    print(f"Train: {len(X_tr)}  Test: {len(X_te)}")

    norm_pos = Normalizer().fit(Yp_tr)
    Yp_tr_n  = norm_pos.transform(Yp_tr)

    all_p, all_r = [], []
    for i, seed in enumerate(SEEDS):
        print(f"\nModel {i+1}/5  seed={seed}")
        p_mm, r_pred = train_one(seed, X_tr, Yp_tr_n, Yr_tr, X_te, norm_pos)
        all_p.append(p_mm)
        all_r.append(r_pred)

    p_ens = torch.stack(all_p).mean(0)
    r_ens = torch.stack(all_r).mean(0)
    pos_err = (p_ens - Yp_te).norm(dim=1)
    rot_mae = (r_ens - Yr_te).abs().mean(dim=1)

    print(f"\n{'='*50}")
    print(f"MEMORYLESS MLP BASELINE (5x ensemble) TEST RESULTS")
    print(f"{'='*50}")
    print(f"Position (mm):  mean={pos_err.mean():.2f}  median={pos_err.median():.2f}  "
          f"p90={torch.quantile(pos_err,0.9):.2f}  max={pos_err.max():.2f}")
    print(f"Rotation MAE:   mean={rot_mae.mean():.4f}  median={rot_mae.median():.4f}")


if __name__ == '__main__':
    main()

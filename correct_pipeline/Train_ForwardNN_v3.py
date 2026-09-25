import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import json

np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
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


class ForwardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(8, 128),  nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 256), nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 256), nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 64),  nn.SiLU(),
        )
        self.pos_head = nn.Sequential(
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        self.rot_head = nn.Sequential(
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 6)
        )

    def forward(self, x):
        h = self.backbone(x)
        return self.pos_head(h), self.rot_head(h)


def train():
    df = pd.read_csv("robot_data_new.csv")
    train_df = df[df['split'] == 'train'].copy()
    test_df  = df[df['split'] == 'test'].copy()
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")
    print(f"Cases: {sorted(df['case'].unique())}")

    X_cols   = ['act_A_norm','act_B_norm','act_C_norm','act_D_norm',
                'act_A_norm_t1','act_B_norm_t1','act_C_norm_t1','act_D_norm_t1']
    pos_cols = ['x','y','z']
    rot_cols = ['r6d_1','r6d_2','r6d_3','r6d_4','r6d_5','r6d_6']

    X_tr  = torch.tensor(train_df[X_cols].values,   dtype=torch.float32)
    Yp_tr = torch.tensor(train_df[pos_cols].values, dtype=torch.float32)
    Yr_tr = torch.tensor(train_df[rot_cols].values, dtype=torch.float32)
    X_te  = torch.tensor(test_df[X_cols].values,    dtype=torch.float32)
    Yp_te = torch.tensor(test_df[pos_cols].values,  dtype=torch.float32)
    Yr_te = torch.tensor(test_df[rot_cols].values,  dtype=torch.float32)

    norm_pos     = Normalizer().fit(Yp_tr)
    Yp_tr_n      = norm_pos.transform(Yp_tr)
    Yp_te_n      = norm_pos.transform(Yp_te)

    # 80/20 inner val split
    n_val = int(0.2 * len(X_tr))
    idx   = torch.randperm(len(X_tr))
    tri, vali = idx[n_val:], idx[:n_val]

    tr_loader  = DataLoader(TensorDataset(X_tr[tri], Yp_tr_n[tri], Yr_tr[tri]),
                            batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_tr[vali], Yp_tr_n[vali], Yr_tr[vali]),
                            batch_size=256)

    model = ForwardNet().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-6)
    mse   = nn.MSELoss()

    best_val, best_state, patience, counter = 1e9, None, 60, 0

    for epoch in range(600):
        model.train()
        for xb, yp, yr in tr_loader:
            xb, yp, yr = xb.to(DEVICE), yp.to(DEVICE), yr.to(DEVICE)
            p_pred, r_pred = model(xb)
            loss = mse(p_pred, yp) + 5.0 * mse(r_pred, yr)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yp, yr in val_loader:
                xb, yp, yr = xb.to(DEVICE), yp.to(DEVICE), yr.to(DEVICE)
                pp, rp = model(xb)
                vl += (mse(pp, yp) + 5.0 * mse(rp, yr)).item()
        vl /= len(val_loader)

        if vl < best_val:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"  Early stop epoch {epoch+1}")
                break

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1:3d}  val={vl:.5f}  best={best_val:.5f}  lr={opt.param_groups[0]['lr']:.2e}")

    # ── test ──────────────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    with torch.no_grad():
        p_pred, r_pred = model(X_te.to(DEVICE))
        p_mm   = norm_pos.inverse(p_pred.cpu())
        r_pred = r_pred.cpu()

    pos_err = (p_mm - Yp_te).norm(dim=1)
    rot_mae = (r_pred - Yr_te).abs().mean(dim=1)

    print(f"\n=== FK TEST RESULTS ===")
    print(f"Position (mm):  mean={pos_err.mean():.2f}  median={pos_err.median():.2f}  "
          f"p90={torch.quantile(pos_err,0.9):.2f}  max={pos_err.max():.2f}")
    print(f"Rotation MAE:   mean={rot_mae.mean():.4f}  median={rot_mae.median():.4f}")
    print(f"Workspace:      x=[{Yp_te[:,0].min():.0f},{Yp_te[:,0].max():.0f}]  "
          f"y=[{Yp_te[:,1].min():.0f},{Yp_te[:,1].max():.0f}]  "
          f"z=[{Yp_te[:,2].min():.0f},{Yp_te[:,2].max():.0f}] mm")

    torch.save(best_state, "forward_model_v3.pt")
    np.save("norm_pos_forward.npy",
            np.stack([norm_pos.mean.numpy(), norm_pos.std.numpy()]))

    metrics = {
        'fk_pos_mean_mm':   float(pos_err.mean()),
        'fk_pos_median_mm': float(pos_err.median()),
        'fk_pos_p90_mm':    float(torch.quantile(pos_err, 0.9)),
        'fk_pos_max_mm':    float(pos_err.max()),
        'fk_rot_mae':       float(rot_mae.mean()),
        'train_n': len(tri), 'test_n': len(X_te),
    }
    with open("metrics_new.json","w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: forward_model_v3.pt  metrics_new.json")


if __name__ == '__main__':
    train()

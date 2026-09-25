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


class InverseNet(nn.Module):
    def __init__(self):
        super().__init__()
        # inputs: pos(3)+pos_t1(3)+rot(6)+rot_t1(6) = 18
        self.net = nn.Sequential(
            nn.Linear(18, 128),  nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 256), nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 256), nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 64),  nn.SiLU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        return self.net(x)


def train():
    df = pd.read_csv("robot_data_new.csv")
    train_df = df[df['split'] == 'train'].copy()
    test_df  = df[df['split'] == 'test'].copy()
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    pos_cols    = ['x','y','z']
    pos_t1_cols = ['x_t1','y_t1','z_t1']
    rot_cols    = ['r6d_1','r6d_2','r6d_3','r6d_4','r6d_5','r6d_6']
    rot_t1_cols = ['r6d_1_t1','r6d_2_t1','r6d_3_t1','r6d_4_t1','r6d_5_t1','r6d_6_t1']
    act_cols    = ['act_A_norm','act_B_norm','act_C_norm','act_D_norm']

    def make_X(d):
        return np.concatenate([
            d[pos_cols].values, d[pos_t1_cols].values,
            d[rot_cols].values, d[rot_t1_cols].values,
        ], axis=1)

    X_tr = torch.tensor(make_X(train_df), dtype=torch.float32)
    Y_tr = torch.tensor(train_df[act_cols].values, dtype=torch.float32)
    X_te = torch.tensor(make_X(test_df),  dtype=torch.float32)
    Y_te = torch.tensor(test_df[act_cols].values,  dtype=torch.float32)

    norm_X  = Normalizer().fit(X_tr)
    X_tr_n  = norm_X.transform(X_tr)
    X_te_n  = norm_X.transform(X_te)

    n_val = int(0.2 * len(X_tr))
    idx   = torch.randperm(len(X_tr))
    tri, vali = idx[n_val:], idx[:n_val]

    tr_loader  = DataLoader(TensorDataset(X_tr_n[tri], Y_tr[tri]),
                            batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_tr_n[vali], Y_tr[vali]),
                            batch_size=256)

    model = InverseNet().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-6)
    mse   = nn.MSELoss()

    best_val, best_state, patience, counter = 1e9, None, 60, 0

    for epoch in range(600):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); mse(model(xb), yb).backward(); opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += mse(model(xb), yb).item()
        vl /= len(val_loader)

        if vl < best_val:
            best_val = vl; counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                print(f"  Early stop epoch {epoch+1}"); break

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1:3d}  val={vl:.5f}  best={best_val:.5f}  lr={opt.param_groups[0]['lr']:.2e}")

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    max_act = float(np.load("actuation_scaler_new.npy")[0])

    with torch.no_grad():
        pred_norm = model(X_te_n.to(DEVICE)).cpu()

    pred_mm = pred_norm * max_act
    true_mm = Y_te * max_act
    err     = (pred_mm - true_mm).abs()
    per_sample = err.mean(dim=1)

    print(f"\n=== IK TEST RESULTS ===")
    print(f"Actuation MAE (mm):  mean={per_sample.mean():.2f}  median={per_sample.median():.2f}  "
          f"p90={torch.quantile(per_sample,0.9):.2f}  max={per_sample.max():.2f}")
    print(f"Per-string MAE (mm):")
    for i, s in enumerate('ABCD'):
        print(f"  {s}: {err[:,i].mean():.2f}  (max_act={max_act:.1f}mm → {100*err[:,i].mean()/max_act:.1f}% range)")

    torch.save(best_state, "inverse_model_v3.pt")
    np.save("norm_X_inverse.npy",
            np.stack([norm_X.mean.numpy(), norm_X.std.numpy()]))

    with open("metrics_new.json") as f: metrics = json.load(f)
    metrics.update({
        'ik_mae_mean_mm':   float(per_sample.mean()),
        'ik_mae_median_mm': float(per_sample.median()),
        'ik_mae_p90_mm':    float(torch.quantile(per_sample, 0.9)),
        'ik_A_mm': float(err[:,0].mean()), 'ik_B_mm': float(err[:,1].mean()),
        'ik_C_mm': float(err[:,2].mean()), 'ik_D_mm': float(err[:,3].mean()),
        'max_act_mm': max_act,
    })
    with open("metrics_new.json","w") as f: json.dump(metrics, f, indent=2)
    print(f"\nSaved: inverse_model_v3.pt  metrics_new.json")


if __name__ == '__main__':
    train()

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import json

DEVICE     = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
N_GAUSS    = 8
N_ENSEMBLE = 5
SEEDS      = [42, 7, 13, 99, 2024]
LOG2PI     = float(np.log(2 * np.pi))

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


class InverseMDN(nn.Module):
    def __init__(self, in_dim=18, n_gauss=N_GAUSS, out_dim=4):
        super().__init__()
        self.n_gauss = n_gauss
        self.out_dim = out_dim
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128), nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 256),    nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 256),    nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128),    nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 64),     nn.SiLU(),
        )
        self.pi_head    = nn.Linear(64, n_gauss)
        self.mu_head    = nn.Linear(64, n_gauss * out_dim)
        self.log_s_head = nn.Linear(64, n_gauss * out_dim)

    def forward(self, x):
        h        = self.backbone(x)
        pi       = torch.softmax(self.pi_head(h), dim=-1)
        mu       = self.mu_head(h).view(-1, self.n_gauss, self.out_dim)
        log_sig  = self.log_s_head(h).clamp(-8, 4)
        sigma    = torch.exp(log_sig).view(-1, self.n_gauss, self.out_dim)
        return pi, mu, sigma


def mdn_loss(pi, mu, sigma, y):
    y_exp  = y.unsqueeze(1).expand_as(mu)                                # (B,K,D)
    log_p  = -0.5 * (((y_exp - mu) / sigma).pow(2) + 2 * sigma.log() + LOG2PI)
    log_p  = log_p.sum(dim=-1)                                           # (B,K)
    log_pi = torch.log(pi + 1e-8)                                        # (B,K)
    return -torch.logsumexp(log_pi + log_p, dim=-1).mean()


def mdn_predict(pi, mu):
    best = pi.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, 1, mu.shape[-1])
    return mu.gather(1, best).squeeze(1)


def train_one(seed, X_tr_n, Y_tr, X_te_n):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_val = int(0.2 * len(X_tr_n))
    idx   = torch.randperm(len(X_tr_n))
    tri, vali = idx[n_val:], idx[:n_val]

    tr_loader  = DataLoader(TensorDataset(X_tr_n[tri],  Y_tr[tri]),  batch_size=64,  shuffle=True)
    val_loader = DataLoader(TensorDataset(X_tr_n[vali], Y_tr[vali]), batch_size=256)

    model = InverseMDN().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-6)

    best_val, best_state, patience, counter = 1e9, None, 60, 0

    for epoch in range(600):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pi, mu, sigma = model(xb)
            loss = mdn_loss(pi, mu, sigma, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pi, mu, sigma = model(xb)
                vl += mdn_loss(pi, mu, sigma, yb).item()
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
        pi, mu, sigma = model(X_te_n.to(DEVICE))
        pred_norm = mdn_predict(pi.cpu(), mu.cpu())
    return pred_norm, best_state


def train():
    df = pd.read_csv("robot_data_new.csv")
    train_df = df[df['split'] == 'train'].copy()
    test_df  = df[df['split'] == 'test'].copy()
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    pos_cols    = ['x', 'y', 'z']
    pos_t1_cols = ['x_t1', 'y_t1', 'z_t1']
    rot_cols    = ['r6d_1', 'r6d_2', 'r6d_3', 'r6d_4', 'r6d_5', 'r6d_6']
    rot_t1_cols = ['r6d_1_t1', 'r6d_2_t1', 'r6d_3_t1', 'r6d_4_t1', 'r6d_5_t1', 'r6d_6_t1']
    act_cols    = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']

    def make_X(d):
        return np.concatenate([
            d[pos_cols].values, d[pos_t1_cols].values,
            d[rot_cols].values, d[rot_t1_cols].values,
        ], axis=1)

    X_tr = torch.tensor(make_X(train_df), dtype=torch.float32)
    Y_tr = torch.tensor(train_df[act_cols].values, dtype=torch.float32)
    X_te = torch.tensor(make_X(test_df),  dtype=torch.float32)
    Y_te = torch.tensor(test_df[act_cols].values,  dtype=torch.float32)

    norm_X = Normalizer().fit(X_tr)
    X_tr_n = norm_X.transform(X_tr)
    X_te_n = norm_X.transform(X_te)

    max_act = float(np.load("actuation_scaler_new.npy")[0])

    all_preds = []
    for i, seed in enumerate(SEEDS):
        print(f"\nModel {i+1}/{N_ENSEMBLE}  seed={seed}")
        pred_norm, state = train_one(seed, X_tr_n, Y_tr, X_te_n)
        all_preds.append(pred_norm)
        torch.save(state, f"inverse_mdn_{seed}.pt")

    pred_ens = torch.stack(all_preds).mean(0)

    pred_mm = pred_ens * max_act
    true_mm = Y_te   * max_act
    err     = (pred_mm - true_mm).abs()
    per_sample = err.mean(dim=1)

    print(f"\n{'='*50}")
    print(f"IK MDN ENSEMBLE ({N_ENSEMBLE}x) TEST RESULTS")
    print(f"{'='*50}")
    print(f"Actuation MAE (mm):  mean={per_sample.mean():.2f}  median={per_sample.median():.2f}  "
          f"p90={torch.quantile(per_sample,0.9):.2f}  max={per_sample.max():.2f}")
    print(f"Per-string MAE (mm):")
    for i, s in enumerate('ABCD'):
        print(f"  {s}: {err[:,i].mean():.2f}  ({100*err[:,i].mean()/max_act:.1f}% range)")

    np.save("norm_X_mdn.npy",
            np.stack([norm_X.mean.numpy(), norm_X.std.numpy()]))

    try:
        with open("metrics_new.json") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        metrics = {}

    metrics.update({
        'mdn_ik_mae_mean_mm':   float(per_sample.mean()),
        'mdn_ik_mae_median_mm': float(per_sample.median()),
        'mdn_ik_mae_p90_mm':    float(torch.quantile(per_sample, 0.9)),
        'mdn_ik_A_mm': float(err[:,0].mean()), 'mdn_ik_B_mm': float(err[:,1].mean()),
        'mdn_ik_C_mm': float(err[:,2].mean()), 'mdn_ik_D_mm': float(err[:,3].mean()),
        'mdn_n_gauss':    N_GAUSS,
        'mdn_n_ensemble': N_ENSEMBLE,
        'max_act_mm': max_act,
    })
    with open("metrics_new.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: inverse_mdn_*.pt  norm_X_mdn.npy  metrics_new.json")


if __name__ == '__main__':
    train()

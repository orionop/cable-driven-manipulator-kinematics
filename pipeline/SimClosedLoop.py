"""
Simulated closed-loop evaluation:
  target_pose  ->  IK ensemble  ->  act_pred  ->  FK ensemble  ->  pos_pred
  error = ||pos_pred - target_pose||

Uses test-set frames as targets. For each frame t:
  - IK input: (pos_t, pos_{t-1}, rot6d_t, rot6d_{t-1}, act_{t-1}_norm)
  - Replace last actuation in history with IK prediction
  - FK input: acts[t-4..t-1] + act_pred  (SEQ_LEN=5)
  - Error: ||FK(act_pred_seq) - pos_t||
"""

import numpy as np
import torch
import torch.nn as nn
import pandas as pd

SEQ_LEN = 5
SEEDS   = [42, 7, 13, 99, 2024]


# ── Models ────────────────────────────────────────────────────────────────────
class ForwardLSTM(nn.Module):
    def __init__(self, input_size=4, hidden=128, n_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, n_layers,
                            batch_first=True, dropout=0.1)
        self.pos_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, 32),    nn.SiLU(),
            nn.Linear(32, 3))
        self.rot_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, 32),    nn.SiLU(),
            nn.Linear(32, 6))

    def forward(self, x):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        return self.pos_head(h), self.rot_head(h)


class InverseMDN(nn.Module):
    def __init__(self, in_dim=22, n_gauss=8, out_dim=4):
        super().__init__()
        self.n_gauss = n_gauss; self.out_dim = out_dim
        self.backbone = nn.Sequential(
            nn.Linear(in_dim,128), nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128,256),    nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256,256),    nn.SiLU(), nn.BatchNorm1d(256),
            nn.Linear(256,128),    nn.SiLU(), nn.BatchNorm1d(128),
            nn.Linear(128,64),     nn.SiLU())
        self.pi_head    = nn.Linear(64, n_gauss)
        self.mu_head    = nn.Linear(64, n_gauss * out_dim)
        self.log_s_head = nn.Linear(64, n_gauss * out_dim)

    def forward(self, x):
        h  = self.backbone(x)
        pi = torch.softmax(self.pi_head(h), dim=-1)
        mu = self.mu_head(h).view(-1, self.n_gauss, self.out_dim)
        sigma = torch.exp(self.log_s_head(h).clamp(-8,4)).view(-1,self.n_gauss,self.out_dim)
        return pi, mu, sigma


# ── Load models ───────────────────────────────────────────────────────────────
def load_fk():
    norm = np.load("norm_pos_lstm.npy")   # shape (2, 3): [mean, std]
    pos_mean = torch.tensor(norm[0], dtype=torch.float32)
    pos_std  = torch.tensor(norm[1], dtype=torch.float32)
    models = []
    for seed in SEEDS:
        m = ForwardLSTM()
        m.load_state_dict(torch.load(f"forward_lstm_{seed}.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    return models, pos_mean, pos_std


def load_ik():
    norm    = np.load("norm_X_mdn_acthist.npy")   # shape (2, 22)
    nx_mean = torch.tensor(norm[0], dtype=torch.float32)
    nx_std  = torch.tensor(norm[1], dtype=torch.float32)
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    models = []
    for seed in SEEDS:
        m = InverseMDN()
        m.load_state_dict(torch.load(f"inverse_mdn_acthist_{seed}.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    return models, nx_mean, nx_std, max_act


# ── Inference ─────────────────────────────────────────────────────────────────
def ik_batch(models, nx_mean, nx_std, max_act, X):
    """X: (N, 22) tensor. Returns act_pred (N, 4) in mm."""
    Xn = (X - nx_mean) / nx_std
    preds = []
    with torch.no_grad():
        for m in models:
            pi, mu, _ = m(Xn)
            best = pi.argmax(-1, keepdim=True).unsqueeze(-1).expand(-1,1,4)
            preds.append(mu.gather(1, best).squeeze(1))
    return torch.stack(preds).mean(0) * max_act   # (N, 4) mm


def fk_batch(models, pos_mean, pos_std, seqs):
    """seqs: (N, SEQ_LEN, 4) normalized actuation. Returns pos (N, 3) mm."""
    preds = []
    with torch.no_grad():
        for m in models:
            pos_n, _ = m(seqs)
            preds.append(pos_n * pos_std + pos_mean)
    return torch.stack(preds).mean(0)   # (N, 3) mm


# ── Data ──────────────────────────────────────────────────────────────────────
def build_test_data(df, seq_len=SEQ_LEN):
    act_cols = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
    pos_cols = ['x', 'y', 'z']
    rot_cols = ['r6d_1','r6d_2','r6d_3','r6d_4','r6d_5','r6d_6']

    seqs, pos_t, rot_t, pos_prev, rot_prev, act_prev = [], [], [], [], [], []

    for case, grp in df[df['split']=='test'].groupby('case'):
        grp = grp.sort_values('frame').reset_index(drop=True)
        acts = grp[act_cols].values.astype(np.float32)
        pos  = grp[pos_cols].values.astype(np.float32)
        rot  = grp[rot_cols].values.astype(np.float32)

        for i in range(seq_len, len(grp)):   # i>=seq_len so prev frame exists
            seqs.append(acts[i-seq_len:i])   # last SEQ_LEN frames BEFORE t
            pos_t.append(pos[i])
            rot_t.append(rot[i])
            pos_prev.append(pos[i-1])
            rot_prev.append(rot[i-1])
            act_prev.append(acts[i-1])       # act at t-1 (normalized)

    return (torch.tensor(np.stack(seqs),     dtype=torch.float32),
            torch.tensor(np.stack(pos_t),    dtype=torch.float32),
            torch.tensor(np.stack(rot_t),    dtype=torch.float32),
            torch.tensor(np.stack(pos_prev), dtype=torch.float32),
            torch.tensor(np.stack(rot_prev), dtype=torch.float32),
            torch.tensor(np.stack(act_prev), dtype=torch.float32))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")
    df = pd.read_csv("robot_data_new.csv")
    seqs, pos_t, rot_t, pos_prev, rot_prev, act_prev = build_test_data(df)
    N = len(pos_t)
    print(f"Test frames: {N}")

    print("Loading FK ensemble...")
    fk_models, pos_mean, pos_std = load_fk()

    print("Loading IK ensemble...")
    ik_models, nx_mean, nx_std, max_act = load_ik()
    print(f"  max_act: {max_act:.1f} mm")

    # Build IK input: (pos_t, pos_prev, rot6d_t, rot6d_prev, act_prev_norm)
    # Shape: (N, 3+3+6+6+4) = (N, 22)
    X_ik = torch.cat([pos_t, pos_prev, rot_t, rot_prev, act_prev], dim=1)

    print("Running IK...")
    BATCH = 512
    act_preds = []
    for i in range(0, N, BATCH):
        act_preds.append(ik_batch(ik_models, nx_mean, nx_std, max_act,
                                  X_ik[i:i+BATCH]))
    act_pred_mm = torch.cat(act_preds, dim=0)   # (N, 4) mm
    act_pred_norm = act_pred_mm / max_act        # normalized

    # Build FK input: history seqs + predicted actuation as last frame
    # seqs shape: (N, SEQ_LEN, 4) — these are the SEQ_LEN frames BEFORE t
    # Replace last frame with IK prediction to simulate perfect execution
    fk_input = torch.cat([seqs, act_pred_norm.unsqueeze(1)], dim=1)  # (N, SEQ_LEN+1, 4)
    fk_input = fk_input[:, -SEQ_LEN:, :]                              # (N, SEQ_LEN, 4) — last 5

    print("Running FK...")
    pos_preds = []
    for i in range(0, N, BATCH):
        pos_preds.append(fk_batch(fk_models, pos_mean, pos_std, fk_input[i:i+BATCH]))
    pos_pred = torch.cat(pos_preds, dim=0)   # (N, 3) mm

    # Error — stay in torch to avoid numpy version conflict
    err = (pos_pred - pos_t).norm(dim=1)   # (N,) mm
    err_sorted, _ = err.sort()

    mean_err   = float(err.mean())
    median_err = float(err_sorted[len(err_sorted)//2])
    p90_err    = float(err_sorted[int(0.90 * len(err_sorted))])
    p95_err    = float(err_sorted[int(0.95 * len(err_sorted))])

    print("\n" + "="*50)
    print("SIMULATED CLOSED-LOOP (IK -> FK roundtrip)")
    print("="*50)
    print(f"N frames : {N}")
    print(f"Mean  err: {mean_err:.2f} mm")
    print(f"Median   : {median_err:.2f} mm")
    print(f"p90      : {p90_err:.2f} mm")
    print(f"p95      : {p95_err:.2f} mm")

    torch.save(err, "sim_closedloop_errors.pt")
    print("\nSaved: sim_closedloop_errors.pt")


if __name__ == "__main__":
    main()

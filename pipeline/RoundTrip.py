"""
Load the trained FK and IK ensembles and run them. Evaluate.py uses these functions
for the IK->FK round trip: the IK ensemble predicts the actuation for each target
pose, and the FK ensemble maps it back to a tip position.
"""

import numpy as np
import torch
import torch.nn as nn

SEQ_LEN = 5
SEEDS   = [42, 7, 13, 99, 2024]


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
    from Train_InverseNN_MDN_ActHist import InverseMDN
    norm = np.load("norm_X_mdn_acthist.npy")   # shape (2, 22): [mean, std]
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

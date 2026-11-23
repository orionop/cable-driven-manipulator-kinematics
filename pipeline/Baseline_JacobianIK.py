"""
Jacobian pseudo-inverse IK baseline — reimplementation.

The original baseline (jacobian_ik.log, 25 Jun 2026) was run as an inline
script that was never saved. This file reimplements it with a fully specified
method, fixed before running:

  Plant:     the trained FK LSTM ensemble (forward_lstm_{seed}.pt, M=5),
             input = 5-frame normalised actuation window.
  Unknown:   current actuation a_t (4D, normalised). The four preceding
             frames a_{t-4..t-1} are the recorded ones (same history the
             FK model sees at test time).
  Target:    recorded tip position p_t (3D, mm).
  Iteration: Newton steps  a <- clip(a + pinv(J) (p_t - FK(a)), -1, 1),
             J = dFK/da by central finite differences (h = 1e-3),
             at most 50 iterations, converged if ||p_t - FK(a)|| < 1 mm.
  Starts (both reported):
             cold = a_t^0 = 0            (home pose)
             warm = a_t^0 = a_{t-1}      (previous actuation, same
                                          information the MDN receives)
  Test:      held-out cases, frames t >= 4 (1,398 frames, as FK/MDN).
  Metric:    actuation MAE in mm (normalised * max_act), per string;
             convergence rate; final FK position residual.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_LEN  = 5
SEEDS    = [42, 7, 13, 99, 2024]
MAX_IT   = 50
TOL_MM   = 1.0
FD_H     = 1e-3
ACT      = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
POS      = ['x', 'y', 'z']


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
    norm = np.load("norm_pos_lstm.npy")
    mean = torch.tensor(norm[0], dtype=torch.float32)
    std  = torch.tensor(norm[1], dtype=torch.float32)
    models = []
    for s in SEEDS:
        m = ForwardLSTM()
        m.load_state_dict(torch.load(f"forward_lstm_{s}.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    return models, mean, std


@torch.no_grad()
def fk(models, mean, std, hist, a):
    x = torch.cat([hist, a.unsqueeze(1)], dim=1)
    return torch.stack([m(x)[0] for m in models]).mean(0) * std + mean


@torch.no_grad()
def solve(models, mean, std, hist, target, a0):
    a = a0.clone()
    n = len(a)
    done = torch.zeros(n, dtype=torch.bool)
    for _ in range(MAX_IT):
        p = fk(models, mean, std, hist, a)
        e = target - p
        done = e.norm(dim=1) < TOL_MM
        if done.all():
            break
        J = torch.zeros(n, 3, 4)
        for j in range(4):
            d = torch.zeros(4); d[j] = FD_H
            J[:, :, j] = (fk(models, mean, std, hist, a + d) -
                          fk(models, mean, std, hist, a - d)) / (2 * FD_H)
        step = (torch.linalg.pinv(J) @ e.unsqueeze(-1)).squeeze(-1)
        a = torch.where(done.unsqueeze(1), a, (a + step).clamp(-1, 1))
    p = fk(models, mean, std, hist, a)
    res = (target - p).norm(dim=1)
    return a, res, res < TOL_MM


def build(df):
    hist, a_prev, a_true, p_true = [], [], [], []
    for _, g in df[df['split'] == 'test'].groupby('case'):
        g = g.sort_values('frame').reset_index(drop=True)
        A = g[ACT].values.astype(np.float32)
        P = g[POS].values.astype(np.float32)
        for i in range(SEQ_LEN - 1, len(g)):
            hist.append(A[i - SEQ_LEN + 1:i])
            a_prev.append(A[i - 1])
            a_true.append(A[i])
            p_true.append(P[i])
    t = lambda v: torch.tensor(np.stack(v))
    return t(hist), t(a_prev), t(a_true), t(p_true)


def report(name, a, a_true, res, conv, max_act):
    err = (a - a_true).abs() * max_act
    out = {
        f'{name}_mae_mean_mm':   float(err.mean()),
        f'{name}_mae_median_mm': float(err.mean(1).median()),
        f'{name}_converged_pct': float(100 * conv.float().mean()),
        f'{name}_pos_residual_mean_mm': float(res.mean()),
    }
    for i, s in enumerate('ABCD'):
        out[f'{name}_{s}_mm'] = float(err[:, i].mean())
    print(f"\n[{name}]  MAE mean={out[f'{name}_mae_mean_mm']:.2f} mm  "
          f"median={out[f'{name}_mae_median_mm']:.2f} mm")
    print("  per-string: " + "  ".join(f"{s}={out[f'{name}_{s}_mm']:.2f}" for s in 'ABCD'))
    print(f"  converged (<{TOL_MM} mm): {out[f'{name}_converged_pct']:.1f}%   "
          f"FK residual mean={out[f'{name}_pos_residual_mean_mm']:.2f} mm")
    return out


def main():
    torch.manual_seed(0)
    df = pd.read_csv("robot_data_new.csv")
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    hist, a_prev, a_true, p_true = build(df)
    print(f"Test frames: {len(a_true)}   max_act: {max_act:.2f} mm")
    models, mean, std = load_fk()

    results = {'jac_test_n': int(len(a_true))}
    for name, a0 in [('jac_cold', torch.zeros_like(a_prev)),
                     ('jac_warm', a_prev.clone())]:
        a, res, conv = solve(models, mean, std, hist, p_true, a0)
        results.update(report(name, a, a_true, res, conv, max_act))

    with open("jacobian_baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: jacobian_baseline.json")


if __name__ == '__main__':
    main()

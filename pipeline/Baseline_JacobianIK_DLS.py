"""
Damped least-squares (DLS) Jacobian IK baseline.

Same plant, target, history, starts and metrics as Baseline_JacobianIK.py.
Differences, fixed before running:

  Step:      a <- clip(a + J^T (J J^T + lambda^2 I)^-1 e, -1, 1)
             (damped least squares; Buss 2004).
  Iterate:   at most 50 steps; the iterate with the lowest FK position
             residual is kept (standard safeguard against divergence).
  lambda:    selected from LAMBDAS by actuation MAE on the TRAINING cases
             (warm start); the test set is evaluated once with that value.
"""

import json
import numpy as np
import pandas as pd
import torch

from Baseline_JacobianIK import (load_fk, fk, report, SEQ_LEN, ACT, POS,
                                 MAX_IT, FD_H)

LAMBDAS = [1.0, 3.0, 10.0, 30.0, 100.0]


@torch.no_grad()
def solve_dls(models, mean, std, hist, target, a0, lam):
    a = a0.clone()
    n = len(a)
    best_a = a.clone()
    best_r = (target - fk(models, mean, std, hist, a)).norm(dim=1)
    I3 = torch.eye(3).expand(n, 3, 3)
    for _ in range(MAX_IT):
        e = target - fk(models, mean, std, hist, a)
        J = torch.zeros(n, 3, 4)
        for j in range(4):
            d = torch.zeros(4); d[j] = FD_H
            J[:, :, j] = (fk(models, mean, std, hist, a + d) -
                          fk(models, mean, std, hist, a - d)) / (2 * FD_H)
        Jt = J.transpose(1, 2)
        step = (Jt @ torch.linalg.solve(J @ Jt + lam ** 2 * I3,
                                        e.unsqueeze(-1))).squeeze(-1)
        a = (a + step).clamp(-1, 1)
        r = (target - fk(models, mean, std, hist, a)).norm(dim=1)
        better = r < best_r
        best_a[better], best_r[better] = a[better], r[better]
    return best_a, best_r, best_r < 1.0


def build(df, split):
    hist, a_prev, a_true, p_true = [], [], [], []
    for _, g in df[df['split'] == split].groupby('case'):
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


def main():
    df = pd.read_csv("robot_data_new.csv")
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    models, mean, std = load_fk()

    # lambda selection on training cases only
    h_tr, ap_tr, at_tr, p_tr = build(df, 'train')
    print(f"Lambda selection on {len(at_tr)} TRAINING frames (warm start):")
    sel = {}
    for lam in LAMBDAS:
        a, _, _ = solve_dls(models, mean, std, h_tr, p_tr, ap_tr.clone(), lam)
        sel[lam] = float(((a - at_tr).abs() * max_act).mean())
        print(f"  lambda={lam:6.1f}  train MAE={sel[lam]:.2f} mm")
    lam = min(sel, key=sel.get)
    print(f"Selected lambda = {lam}")

    # single test evaluation
    h_te, ap_te, at_te, p_te = build(df, 'test')
    print(f"\nTest frames: {len(at_te)}")
    results = {'dls_lambda': lam,
               'dls_lambda_train_mae': {str(k): v for k, v in sel.items()},
               'dls_test_n': int(len(at_te))}
    for name, a0 in [('dls_cold', torch.zeros_like(ap_te)),
                     ('dls_warm', ap_te.clone())]:
        a, res, conv = solve_dls(models, mean, std, h_te, p_te, a0, lam)
        results.update(report(name, a, at_te, res, conv, max_act))

    with open("jacobian_dls_baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: jacobian_dls_baseline.json")


if __name__ == '__main__':
    main()

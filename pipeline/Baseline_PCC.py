"""
PCC (piecewise/single constant-curvature) FK baseline — reimplementation.

The original PCC baseline (baselines.log, 25 Jun 2026) was run as an inline
script that was never saved. This file reimplements it with a fully specified
method, fixed before running:

  Actuation -> configuration (linear in net actuation, 2 DOF):
      u_x = (a_A - a_C) / 2,   u_y = (a_B - a_D) / 2          [mm]
      theta = k * sqrt(u_x^2 + u_y^2)                          [rad]
      phi   = atan2(u_y, u_x)
  Configuration -> tip (constant-curvature arc, length L, robot frame,
  z-axis from tip towards base):
      d = L (1 - cos theta) / theta * [cos phi, sin phi, 0]
          + [0, 0, L - L sin(theta) / theta]
  Robot frame -> mocap frame:
      p = R d + p0

  Fixed:   L = 483 mm (CAD arm length, paper Fig. 6).
  Fitted:  k (1), R (3, rotation vector), p0 (3) = 7 parameters,
           by nonlinear least squares on TRAINING cases only.
  Init:    multi-start over a fixed list of initial rotations; the start
           with the lowest TRAINING loss is kept.
  Test:    same held-out frames as the LSTM (first SEQ_LEN-1 frames of each
           test case dropped, 1,398 frames). Evaluated once.

Reference: Webster & Jones, "Design and kinematic modeling of constant
curvature continuum robots: A review," IJRR 29(13), 2010.
"""

import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

L_ARM   = 483.0
SEQ_LEN = 5
ACT     = ['act_A', 'act_B', 'act_C', 'act_D']
POS     = ['x', 'y', 'z']
INIT_ROTVECS = [
    [0, 0, 0],
    [np.pi, 0, 0],
    [0, np.pi, 0],
    [0, 0, np.pi / 2],
    [0, 0, np.pi],
    [0, 0, -np.pi / 2],
    [np.pi, 0, np.pi / 2],
    [np.pi, 0, -np.pi / 2],
]


def pcc_tip(params, act):
    k, rv, p0 = params[0], params[1:4], params[4:7]
    ux = (act[:, 0] - act[:, 2]) / 2.0
    uy = (act[:, 1] - act[:, 3]) / 2.0
    theta = k * np.sqrt(ux ** 2 + uy ** 2)
    phi   = np.arctan2(uy, ux)
    small = np.abs(theta) < 1e-6
    th    = np.where(small, 1.0, theta)
    r_xy  = np.where(small, L_ARM * theta / 2.0, L_ARM * (1 - np.cos(th)) / th)
    z     = np.where(small, L_ARM * theta ** 2 / 6.0, L_ARM - L_ARM * np.sin(th) / th)
    d = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=1)
    return Rotation.from_rotvec(rv).apply(d) + p0


def residuals(params, act, pos):
    return (pcc_tip(params, act) - pos).ravel()


def test_frames(df):
    rows = []
    for _, g in df[df['split'] == 'test'].groupby('case'):
        g = g.sort_values('frame').reset_index(drop=True)
        rows.append(g.iloc[SEQ_LEN - 1:])
    return pd.concat(rows, ignore_index=True)


def main():
    df = pd.read_csv("robot_data_new.csv")
    tr = df[df['split'] == 'train']
    te = test_frames(df)
    A_tr, P_tr = tr[ACT].values.astype(float), tr[POS].values.astype(float)
    A_te, P_te = te[ACT].values.astype(float), te[POS].values.astype(float)
    print(f"Train frames: {len(tr)}  Test frames: {len(te)}")

    best = None
    for rv0 in INIT_ROTVECS:
        x0 = np.concatenate([[0.01], rv0, P_tr.mean(0)])
        sol = least_squares(residuals, x0, args=(A_tr, P_tr))
        if best is None or sol.cost < best.cost:
            best = sol

    e_tr = np.linalg.norm(pcc_tip(best.x, A_tr) - P_tr, axis=1)
    e_te = np.linalg.norm(pcc_tip(best.x, A_te) - P_te, axis=1)

    res = {
        'pcc_k_rad_per_mm': float(best.x[0]),
        'pcc_train_mean_mm': float(e_tr.mean()),
        'pcc_test_mean_mm': float(e_te.mean()),
        'pcc_test_median_mm': float(np.median(e_te)),
        'pcc_test_p90_mm': float(np.percentile(e_te, 90)),
        'pcc_test_max_mm': float(e_te.max()),
        'pcc_test_n': int(len(e_te)),
    }
    print("=" * 50)
    print("PCC FK BASELINE (reimplemented, see header)")
    print("=" * 50)
    print(f"k = {res['pcc_k_rad_per_mm']:.5f} rad/mm")
    print(f"Train mean: {res['pcc_train_mean_mm']:.2f} mm")
    print(f"Test  mean: {res['pcc_test_mean_mm']:.2f} mm  "
          f"median: {res['pcc_test_median_mm']:.2f}  p90: {res['pcc_test_p90_mm']:.2f}  "
          f"max: {res['pcc_test_max_mm']:.2f}  (n={res['pcc_test_n']})")
    with open("pcc_baseline.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved: pcc_baseline.json")


if __name__ == '__main__':
    main()

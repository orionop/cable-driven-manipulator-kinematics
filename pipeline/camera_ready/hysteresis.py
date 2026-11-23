"""
Hysteresis analysis (R3 #2, R4 #3). Rules fixed before running.

Direction of motion per frame (within a case, frames at 20 Hz):
    s_t = ||a_t||_2  (4-string actuation magnitude, mm)
    loading   if s_t - s_{t-2} >  0.5 mm
    unloading if s_t - s_{t-2} < -0.5 mm
    otherwise holding (excluded from pairs)

Hysteresis pairs (same case): i loading, j unloading, ||a_i - a_j||_2 < 2 mm.
Control pairs    (same case): i, j same direction,  ||a_i - a_j||_2 < 2 mm,
                               |t_i - t_j| > 10 frames (not neighbours).
    Reported: tip-position gap ||p_i - p_j|| (median, mean) for both.

Models on the held-out test cases (frames t >= 4, aligned by case/frame):
    LSTM ensemble (submitted models) vs memoryless MLP ensemble (retrained
    with the unchanged Train_MLP_Baseline.train_one, 5 seeds; the June
    models were not saved).
    - position error on loading / unloading frames
    - on test hysteresis pairs: predicted gap ||p^_i - p^_j|| vs true gap

Figure: the test case with the most hysteresis pairs (rule fixed here).
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
import Train_MLP_Baseline as MLP
from Baseline_JacobianIK import ForwardLSTM

SEEDS  = [42, 7, 13, 99, 2024]
ACT_MM = ['act_A', 'act_B', 'act_C', 'act_D']
ACT_N  = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
POS    = ['x', 'y', 'z']
ROT    = [f'r6d_{i}' for i in range(1, 7)]
OUT    = "camera_ready"
TH_DIR, TH_ACT, MIN_GAP = 0.5, 2.0, 10


def directions(g):
    s = np.linalg.norm(g[ACT_MM].values, axis=1)
    d = np.full(len(s), 'hold', dtype=object)
    ds = np.full(len(s), np.nan)
    ds[2:] = s[2:] - s[:-2]
    d[ds > TH_DIR] = 'load'
    d[ds < -TH_DIR] = 'unload'
    return d


def pairs(g, dirs):
    A = g[ACT_MM].values
    P = g[POS].values
    idx = np.arange(len(g))
    hyst, ctrl = [], []
    for i in idx:
        if dirs[i] == 'hold':
            continue
        close = np.linalg.norm(A - A[i], axis=1) < TH_ACT
        for j in idx[close & (idx > i)]:
            if dirs[j] == 'hold':
                continue
            if dirs[i] != dirs[j]:
                hyst.append((i, j))
            elif j - i > MIN_GAP:
                ctrl.append((i, j))
    gap = lambda ps: np.array([np.linalg.norm(P[i] - P[j]) for i, j in ps])
    return hyst, ctrl, gap(hyst), gap(ctrl)


def train_mlp(df):
    X  = torch.tensor(df[ACT_N].values, dtype=torch.float32)
    Yp = torch.tensor(df[POS].values, dtype=torch.float32)
    Yr = torch.tensor(df[ROT].values, dtype=torch.float32)
    sp = df['split'].values
    tr = torch.tensor(np.where(sp == 'train')[0])
    te = torch.tensor(np.where(sp == 'test')[0])
    norm = MLP.Normalizer().fit(Yp[tr])
    preds = []
    for seed in SEEDS:
        p_mm, _ = MLP.train_one(seed, X[tr], norm.transform(Yp[tr]), Yr[tr], X[te], norm)
        preds.append(p_mm)
    p = torch.stack(preds).mean(0).numpy()
    te_df = df.iloc[te.numpy()][['case', 'frame']].copy()
    te_df[['mlp_x', 'mlp_y', 'mlp_z']] = p
    return te_df


def lstm_preds(df):
    nrm = np.load("norm_pos_lstm.npy")
    mu, sd = torch.tensor(nrm[0]), torch.tensor(nrm[1])
    ms = []
    for s in SEEDS:
        m = ForwardLSTM()
        m.load_state_dict(torch.load(f"forward_lstm_{s}.pt", map_location="cpu"))
        m.eval(); ms.append(m)
    rows = []
    for case, g in df[df['split'] == 'test'].groupby('case'):
        g = g.sort_values('frame').reset_index(drop=True)
        A = g[ACT_N].values.astype(np.float32)
        X = torch.tensor(np.stack([A[i - 4:i + 1] for i in range(4, len(g))]))
        with torch.no_grad():
            p = (torch.stack([m(X)[0] for m in ms]).mean(0) * sd + mu).numpy()
        r = g.iloc[4:][['case', 'frame']].copy()
        r[['lstm_x', 'lstm_y', 'lstm_z']] = p
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def main():
    df = pd.read_csv("robot_data_new.csv").sort_values(['case', 'frame']).reset_index(drop=True)
    out, lines = {}, []
    log = lambda s: (print(s, flush=True), lines.append(s))

    # data-only evidence
    all_h, all_c, per_case = [], [], {}
    for case, g in df.groupby('case'):
        g = g.reset_index(drop=True)
        d = directions(g)
        h, c, gh, gc = pairs(g, d)
        per_case[case] = {'n_hyst': len(h), 'n_ctrl': len(c),
                          'hyst_gap_median': float(np.median(gh)) if len(gh) else None,
                          'ctrl_gap_median': float(np.median(gc)) if len(gc) else None}
        all_h.append(gh); all_c.append(gc)
    gh, gc = np.concatenate(all_h), np.concatenate(all_c)
    out['data'] = {'n_hyst_pairs': int(len(gh)), 'n_ctrl_pairs': int(len(gc)),
                   'hyst_gap_median_mm': float(np.median(gh)), 'hyst_gap_mean_mm': float(gh.mean()),
                   'ctrl_gap_median_mm': float(np.median(gc)), 'ctrl_gap_mean_mm': float(gc.mean()),
                   'per_case': per_case}
    log("=== Data: same actuation (<2 mm), tip-position gap ===")
    log(f"  loading vs unloading pairs: n={len(gh)}  median={np.median(gh):.2f} mm  mean={gh.mean():.2f} mm")
    log(f"  same-direction control:     n={len(gc)}  median={np.median(gc):.2f} mm  mean={gc.mean():.2f} mm")
    for c, v in per_case.items():
        log(f"  {c[:34]:34s} hyst n={v['n_hyst']:5d} med={v['hyst_gap_median']}  ctrl n={v['n_ctrl']:5d} med={v['ctrl_gap_median']}")

    # models on test cases
    log("\nTraining memoryless MLP ensemble (5 seeds) ...")
    mlp = train_mlp(df)
    lstm = lstm_preds(df)
    te = df[df['split'] == 'test'].merge(lstm, on=['case', 'frame']).merge(mlp, on=['case', 'frame'])
    te['dir'] = np.concatenate([directions(g.reset_index(drop=True))
                                for _, g in te.groupby('case', sort=True)])
    P = te[POS].values
    eL = np.linalg.norm(te[['lstm_x', 'lstm_y', 'lstm_z']].values - P, axis=1)
    eM = np.linalg.norm(te[['mlp_x', 'mlp_y', 'mlp_z']].values - P, axis=1)
    out['models'] = {'n_test': int(len(te))}
    log(f"\n=== Test frames (n={len(te)}): position error by direction (mm) ===")
    for d in ['load', 'unload', 'hold']:
        k = (te['dir'] == d).values
        out['models'][d] = {'n': int(k.sum()), 'lstm_mean': float(eL[k].mean()), 'mlp_mean': float(eM[k].mean())}
        log(f"  {d:6s} n={k.sum():4d}  LSTM={eL[k].mean():.2f}  MLP={eM[k].mean():.2f}")

    # predicted vs true gap on test hysteresis pairs
    tg, pl, pm, best_case, best_n = [], [], [], None, -1
    for case, g in te.groupby('case', sort=True):
        g = g.reset_index(drop=True)
        h, _, _, _ = pairs(g, g['dir'].values)
        if len(h) > best_n:
            best_case, best_n = case, len(h)
        for i, j in h:
            tg.append(np.linalg.norm(g.loc[i, POS].values - g.loc[j, POS].values))
            pl.append(np.linalg.norm(g.loc[i, ['lstm_x', 'lstm_y', 'lstm_z']].values -
                                     g.loc[j, ['lstm_x', 'lstm_y', 'lstm_z']].values))
            pm.append(np.linalg.norm(g.loc[i, ['mlp_x', 'mlp_y', 'mlp_z']].values -
                                     g.loc[j, ['mlp_x', 'mlp_y', 'mlp_z']].values))
    tg, pl, pm = map(np.array, (tg, pl, pm))
    out['test_pairs'] = {'n': int(len(tg)), 'true_gap_median': float(np.median(tg)),
                         'lstm_gap_median': float(np.median(pl)), 'mlp_gap_median': float(np.median(pm)),
                         'lstm_gap_corr': float(np.corrcoef(tg, pl)[0, 1]),
                         'mlp_gap_corr': float(np.corrcoef(tg, pm)[0, 1]),
                         'figure_case': best_case}
    t = out['test_pairs']
    log(f"\n=== Test hysteresis pairs (n={t['n']}): tip gap (mm) ===")
    log(f"  true median={t['true_gap_median']:.2f}  LSTM predicted={t['lstm_gap_median']:.2f}  "
        f"MLP predicted={t['mlp_gap_median']:.2f}")
    log(f"  correlation with true gap: LSTM={t['lstm_gap_corr']:.2f}  MLP={t['mlp_gap_corr']:.2f}")
    log(f"  figure case (most pairs): {best_case}")

    te.to_csv(f"{OUT}/hysteresis_test_predictions.csv", index=False)
    with open(f"{OUT}/hysteresis.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(f"{OUT}/hysteresis.log", "w") as f:
        f.write("\n".join(lines) + "\n")
    log("Saved: camera_ready/hysteresis.{json,log}, hysteresis_test_predictions.csv")


if __name__ == '__main__':
    main()

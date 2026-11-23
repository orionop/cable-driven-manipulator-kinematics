"""
Recompute every IK-derived number with the validation-selected K=16 models
(camera_ready/inverse_mdn_acthist_K16_{seed}.pt). Same procedures as the
submitted K=8 numbers; nothing else changes.

  - IK test MAE: overall, median, p90, per string (paper Table II)
  - ensemble mode analysis: pairwise L2 spread, per-string spread,
    disagreement (>10 mm), mean vs medoid aggregation
  - IK->FK round trip with the submitted FK LSTM ensemble (SimClosedLoop)
"""

import functools
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
import SimClosedLoop as SIM
from Train_InverseNN_MDN_ActHist import InverseMDN, mdn_predict

SEEDS = [42, 7, 13, 99, 2024]
K     = 16
OUT   = "camera_ready"
ACT   = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']


def load_k16():
    ms = []
    for s in SEEDS:
        m = InverseMDN(n_gauss=K)
        m.load_state_dict(torch.load(f"{OUT}/inverse_mdn_acthist_K{K}_{s}.pt", map_location="cpu"))
        m.eval(); ms.append(m)
    return ms


def main():
    df = pd.read_csv("robot_data_new.csv")
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    n = np.load("norm_X_mdn_acthist.npy")
    nx_mean, nx_std = torch.tensor(n[0]).float(), torch.tensor(n[1]).float()
    ms = load_k16()
    lines, out = [], {'K': K}
    log = lambda s: (print(s, flush=True), lines.append(s))

    # IK test metrics (all 1,406 test frames, as in the paper)
    t = df[df['split'] == 'test']
    cols = (['x', 'y', 'z', 'x_t1', 'y_t1', 'z_t1'] +
            [f'r6d_{i}' for i in range(1, 7)] + [f'r6d_{i}_t1' for i in range(1, 7)] +
            [c + '_t1' for c in ACT])
    X = (torch.tensor(t[cols].values, dtype=torch.float32) - nx_mean) / nx_std
    Y = torch.tensor(t[ACT].values, dtype=torch.float32) * max_act
    with torch.no_grad():
        S = torch.stack([mdn_predict(*m(X)[:2]) for m in ms]) * max_act   # (5,N,4)
    avg = S.mean(0)
    err = (avg - Y).abs()
    ps = err.mean(1)
    out['ik'] = {'mae_mean_mm': float(err.mean()), 'mae_median_mm': float(ps.median()),
                 'mae_p90_mm': float(torch.quantile(ps, 0.9)), 'mae_max_mm': float(ps.max())}
    for i, s in enumerate('ABCD'):
        out['ik'][f'{s}_mm'] = float(err[:, i].mean())
        out['ik'][f'{s}_pct_range'] = float(100 * err[:, i].mean() / max_act)
    ik = out['ik']
    log(f"=== IK K={K} ensemble, test (n={len(Y)}) ===")
    log(f"  MAE mean={ik['mae_mean_mm']:.2f}  median={ik['mae_median_mm']:.2f}  "
        f"p90={ik['mae_p90_mm']:.2f}  max={ik['mae_max_mm']:.2f} mm")
    log("  per-string: " + "  ".join(f"{s}={ik[f'{s}_mm']:.2f} ({ik[f'{s}_pct_range']:.1f}%)" for s in 'ABCD'))
    log("  per-seed: " + "  ".join(f"{s}={float((p - Y).abs().mean()):.2f}" for s, p in zip(SEEDS, S)))

    # mode analysis
    P = S.permute(1, 0, 2)
    D = torch.cdist(P, P)
    iu = torch.triu_indices(5, 5, 1)
    dis = D.amax((1, 2)) > 10.0
    med = P[torch.arange(len(P)), D.sum(2).argmin(1)]
    em, ed = (avg - Y).abs().mean(1), (med - Y).abs().mean(1)
    out['mode'] = {'spread_pairwise_L2_mm': float(D[:, iu[0], iu[1]].mean()),
                   'spread_pairwise_per_string_mm': float((P[:, iu[0]] - P[:, iu[1]]).abs().mean()),
                   'disagree_frac': float(dis.float().mean()),
                   'mae_mean_agg_mm': float(em.mean()), 'mae_medoid_mm': float(ed.mean()),
                   'mae_mean_agg_disagree_mm': float(em[dis].mean()),
                   'mae_medoid_disagree_mm': float(ed[dis].mean())}
    for i, s in enumerate('ABCD'):
        out['mode'][f'medoid_{s}_mm'] = float((med[:, i] - Y[:, i]).abs().mean())
    m = out['mode']
    log("=== Mode analysis ===")
    log(f"  spread: pairwise L2 {m['spread_pairwise_L2_mm']:.2f} mm, per-string {m['spread_pairwise_per_string_mm']:.2f} mm")
    log(f"  disagreement frames (>10 mm): {100*m['disagree_frac']:.1f}%")
    log(f"  mean-agg {m['mae_mean_agg_mm']:.2f}  medoid {m['mae_medoid_mm']:.2f}  "
        f"(disagreement frames: {m['mae_mean_agg_disagree_mm']:.2f} vs {m['mae_medoid_disagree_mm']:.2f})")
    log("  medoid per-string: " + "  ".join(f"{s}={m[f'medoid_{s}_mm']:.2f}" for s in 'ABCD'))

    # round trip (SimClosedLoop procedure, IK models swapped for K=16)
    fk_models, pos_mean, pos_std = SIM.load_fk()
    seqs, pos_t, rot_t, pos_prev, rot_prev, act_prev = SIM.build_test_data(df)
    X_ik = torch.cat([pos_t, pos_prev, rot_t, rot_prev, act_prev], dim=1)
    a_mm = torch.cat([SIM.ik_batch(ms, nx_mean, nx_std, max_act, X_ik[i:i + 512])
                      for i in range(0, len(X_ik), 512)])
    fk_in = torch.cat([seqs, (a_mm / max_act).unsqueeze(1)], dim=1)[:, -SIM.SEQ_LEN:, :]
    pos = torch.cat([SIM.fk_batch(fk_models, pos_mean, pos_std, fk_in[i:i + 512])
                     for i in range(0, len(fk_in), 512)])
    e = (pos - pos_t).norm(dim=1)
    es, _ = e.sort()
    out['roundtrip'] = {'n': int(len(e)), 'mean_mm': float(e.mean()),
                        'median_mm': float(es[len(es) // 2]),
                        'p90_mm': float(es[int(0.9 * len(es))])}
    r = out['roundtrip']
    log(f"=== IK->FK round trip (n={r['n']}) ===")
    log(f"  mean={r['mean_mm']:.2f}  median={r['median_mm']:.2f}  p90={r['p90_mm']:.2f} mm")

    with open(f"{OUT}/k16_recompute.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(f"{OUT}/k16_recompute.log", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == '__main__':
    main()

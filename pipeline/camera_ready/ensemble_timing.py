"""
Analyses on the SUBMITTED models (no retraining). Rules fixed before running.

1. Per-seed test errors (verifies the paper's 17.5-22.8 mm FK range and the
   IK per-seed numbers; original script was not saved).

2. MDN ensemble mode analysis (AE, R2 #4, R3 #3).
   Each member k selects mu_k = mu of its highest-weight component.
   - spread: mean over frames of the mean absolute deviation (mm, over
     members and strings) of the selected means from their average.
   - disagreement: fraction of frames where the largest pairwise distance
     between selected means exceeds 10 mm (L2 over 4 strings).
   - aggregations compared on the test set:
       mean    = average of selected means (submitted method)
       medoid  = the member whose selected mean has the smallest summed L2
                 distance to the others (always one member's actual mode,
                 so never an in-between command)
   Both reported overall and on the disagreement frames.

3. Inference timing (R2 #3). CPU, single frame, batch 1, M=5 ensemble.
   50 warm-up calls, then 1000 timed calls; median and 95th percentile.
"""

import json
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch

import sys, os
sys.path.insert(0, os.getcwd())
from Baseline_JacobianIK import ForwardLSTM
from Train_InverseNN_MDN_ActHist import InverseMDN, mdn_predict

SEEDS = [42, 7, 13, 99, 2024]
ACT   = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
OUT   = "camera_ready"


def load(cls, pattern):
    ms = []
    for s in SEEDS:
        m = cls()
        m.load_state_dict(torch.load(pattern.format(s), map_location="cpu"))
        m.eval()
        ms.append(m)
    return ms


def fk_test(df):
    X, Y = [], []
    for _, g in df[df['split'] == 'test'].groupby('case'):
        g = g.sort_values('frame')
        a = g[ACT].values.astype(np.float32)
        p = g[['x', 'y', 'z']].values.astype(np.float32)
        for i in range(4, len(g)):
            X.append(a[i - 4:i + 1]); Y.append(p[i])
    return torch.tensor(np.stack(X)), torch.tensor(np.stack(Y))


def ik_test(df):
    t = df[df['split'] == 'test']
    cols = (['x', 'y', 'z', 'x_t1', 'y_t1', 'z_t1'] +
            [f'r6d_{i}' for i in range(1, 7)] + [f'r6d_{i}_t1' for i in range(1, 7)] +
            [c + '_t1' for c in ACT])
    n = np.load("norm_X_mdn_acthist.npy")
    X = (torch.tensor(t[cols].values, dtype=torch.float32) - torch.tensor(n[0])) / torch.tensor(n[1])
    return X.float(), torch.tensor(t[ACT].values, dtype=torch.float32)


def main():
    df = pd.read_csv("robot_data_new.csv")
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    out = {}
    lines = []
    log = lambda s: (print(s), lines.append(s))

    # 1. per-seed
    fks = load(ForwardLSTM, "forward_lstm_{}.pt")
    nrm = np.load("norm_pos_lstm.npy")
    mu, sd = torch.tensor(nrm[0]), torch.tensor(nrm[1])
    Xf, Yf = fk_test(df)
    with torch.no_grad():
        pf = [m(Xf)[0] * sd + mu for m in fks]
    log("=== Per-seed FK (test, mm) ===")
    out['fk_per_seed'] = {}
    for s, p in zip(SEEDS, pf):
        e = (p - Yf).norm(dim=1)
        out['fk_per_seed'][s] = {'mean': float(e.mean()), 'median': float(e.median())}
        log(f"  seed={s}: mean={e.mean():.2f}  median={e.median():.2f}")
    e = (torch.stack(pf).mean(0) - Yf).norm(dim=1)
    log(f"  ensemble: mean={e.mean():.2f}  median={e.median():.2f}")

    iks = load(InverseMDN, "inverse_mdn_acthist_{}.pt")
    Xi, Yi = ik_test(df)
    with torch.no_grad():
        sel = torch.stack([mdn_predict(*m(Xi)[:2]) for m in iks])   # (5,N,4)
    log("=== Per-seed IK (test, actuation MAE mm) ===")
    out['ik_per_seed'] = {}
    for s, p in zip(SEEDS, sel):
        v = float(((p - Yi).abs() * max_act).mean())
        out['ik_per_seed'][s] = v
        log(f"  seed={s}: {v:.2f}")

    # 2. mode analysis
    selmm = sel * max_act
    avg = selmm.mean(0)
    spread = (selmm - avg).abs().mean(dim=(0, 2))                   # (N,)
    D = torch.cdist(selmm.permute(1, 0, 2), selmm.permute(1, 0, 2))  # (N,5,5)
    maxpair = D.amax(dim=(1, 2))
    disagree = maxpair > 10.0
    med_idx = D.sum(2).argmin(1)
    medoid = selmm.permute(1, 0, 2)[torch.arange(len(med_idx)), med_idx]
    Ymm = Yi * max_act
    err_mean = (avg - Ymm).abs().mean(1)
    err_med = (medoid - Ymm).abs().mean(1)
    out['mode'] = {
        'spread_mean_mm': float(spread.mean()),
        'disagree_frac': float(disagree.float().mean()),
        'mae_mean_agg_mm': float(err_mean.mean()),
        'mae_medoid_mm': float(err_med.mean()),
        'mae_mean_agg_disagree_mm': float(err_mean[disagree].mean()) if disagree.any() else None,
        'mae_medoid_disagree_mm': float(err_med[disagree].mean()) if disagree.any() else None,
        'mae_mean_agg_agree_mm': float(err_mean[~disagree].mean()),
        'mae_medoid_agree_mm': float(err_med[~disagree].mean()),
    }
    for i, s in enumerate('ABCD'):
        out['mode'][f'medoid_{s}_mm'] = float((medoid[:, i] - Ymm[:, i]).abs().mean())
    m = out['mode']
    log("=== MDN ensemble mode analysis (test) ===")
    log(f"  spread of selected means: {m['spread_mean_mm']:.2f} mm")
    log(f"  frames with members >10 mm apart: {100*m['disagree_frac']:.1f}%")
    log(f"  MAE mean-aggregation: {m['mae_mean_agg_mm']:.2f} mm   medoid: {m['mae_medoid_mm']:.2f} mm")
    log(f"  on disagreement frames: mean-agg {m['mae_mean_agg_disagree_mm']:.2f}  medoid {m['mae_medoid_disagree_mm']:.2f}")
    log(f"  on agreement frames:    mean-agg {m['mae_mean_agg_agree_mm']:.2f}  medoid {m['mae_medoid_agree_mm']:.2f}")
    log("  medoid per-string: " + "  ".join(f"{s}={m[f'medoid_{s}_mm']:.2f}" for s in 'ABCD'))

    # 3. timing (run separately on an idle machine: --timing-only)
    if '--no-timing' in sys.argv:
        with open(f"{OUT}/ensemble_analysis.json", "w") as f:
            json.dump(out, f, indent=2)
        with open(f"{OUT}/ensemble_analysis.log", "w") as f:
            f.write("\n".join(lines) + "\n")
        return
    torch.set_grad_enabled(False)
    xf, xi = Xf[:1], Xi[:1]

    def bench(fn):
        for _ in range(50): fn()
        ts = []
        for _ in range(1000):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        ts = np.sort(np.array(ts)) * 1e3
        return float(ts[len(ts) // 2]), float(ts[int(0.95 * len(ts))])

    fk_ms = bench(lambda: torch.stack([mm(xf)[0] for mm in fks]).mean(0))
    ik_ms = bench(lambda: torch.stack([mdn_predict(*mm(xi)[:2]) for mm in iks]).mean(0))
    try:
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        cpu = platform.processor()
    out['timing'] = {'cpu': cpu, 'torch': torch.__version__,
                     'threads': torch.get_num_threads(),
                     'fk_median_ms': fk_ms[0], 'fk_p95_ms': fk_ms[1],
                     'ik_median_ms': ik_ms[0], 'ik_p95_ms': ik_ms[1]}
    log(f"=== Timing ({cpu}, torch {torch.__version__}, {torch.get_num_threads()} threads) ===")
    log(f"  FK ensemble: median {fk_ms[0]:.3f} ms  p95 {fk_ms[1]:.3f} ms")
    log(f"  IK ensemble: median {ik_ms[0]:.3f} ms  p95 {ik_ms[1]:.3f} ms")

    with open(f"{OUT}/ensemble_timing.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(f"{OUT}/ensemble_timing.log", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == '__main__':
    main()

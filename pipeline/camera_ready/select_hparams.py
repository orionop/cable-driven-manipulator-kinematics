"""
Validation-based hyperparameter selection (reviewer comment: AE, R2 #1).

The submitted paper picked K (MDN components) and the LSTM window length by
TEST error. This script re-does both selections on VALIDATION data only,
with the rule fixed before running:

  Validation set: the same 20% random split of the TRAINING cases that each
                  model already used for early stopping (regenerated exactly
                  from the seed: torch.manual_seed(seed); torch.randperm).
  Metric:         per-model validation error, averaged over the 5 seeds
                  (IK: actuation MAE in mm; FK: mean tip position error in mm).
  Selection:      the value with the lowest mean validation error.
  Test:           reported for every value for transparency; not used to
                  select anything.

Models for K=8 and window=5 are the submitted ones (loaded, not retrained).
Other values are trained with the unchanged training code
(Train_InverseNN_MDN_ActHist.train_one, Train_ForwardNN_LSTM.train_one).
New models are saved in camera_ready/; the submitted models are not touched.

Run from pipeline/:  python camera_ready/select_hparams.py
"""

import functools
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
import Train_InverseNN_MDN_ActHist as IK
import Train_ForwardNN_LSTM as FK

SEEDS   = [42, 7, 13, 99, 2024]
KS      = [4, 8, 16]
WINDOWS = [5, 10, 20]
OUT     = "camera_ready"


def val_idx(seed, n):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.randperm(n)[:int(0.2 * n)]


# ── IK: K selection ─────────────────────────────────────────────────────────
def ik_data(df):
    pos, pos1 = ['x', 'y', 'z'], ['x_t1', 'y_t1', 'z_t1']
    rot  = [f'r6d_{i}' for i in range(1, 7)]
    rot1 = [f'r6d_{i}_t1' for i in range(1, 7)]
    act  = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']
    act1 = [c + '_t1' for c in act]
    mk = lambda d: torch.tensor(np.concatenate(
        [d[pos].values, d[pos1].values, d[rot].values, d[rot1].values,
         d[act1].values], axis=1), dtype=torch.float32)
    tr, te = df[df['split'] == 'train'], df[df['split'] == 'test']
    X_tr, X_te = mk(tr), mk(te)
    Y_tr = torch.tensor(tr[act].values, dtype=torch.float32)
    Y_te = torch.tensor(te[act].values, dtype=torch.float32)
    norm = IK.Normalizer().fit(X_tr)
    return norm.transform(X_tr), Y_tr, norm.transform(X_te), Y_te


@torch.no_grad()
def ik_pred(model, X):
    model.eval()
    pi, mu, _ = model(X)
    return IK.mdn_predict(pi, mu)


def select_k(df, max_act, log):
    X_tr, Y_tr, X_te, Y_te = ik_data(df)
    res = {}
    for K in KS:
        IK.InverseMDN = functools.partial(ORIG_MDN, n_gauss=K)
        vals, te_preds = [], []
        for seed in SEEDS:
            if K == 8:
                state = torch.load(f"inverse_mdn_acthist_{seed}.pt", map_location="cpu")
            else:
                _, state = IK.train_one(seed, X_tr, Y_tr, X_te)
                torch.save(state, f"{OUT}/inverse_mdn_acthist_K{K}_{seed}.pt")
            m = IK.InverseMDN()
            m.load_state_dict(state)
            vi = val_idx(seed, len(X_tr))
            vals.append(float(((ik_pred(m, X_tr[vi]) - Y_tr[vi]).abs() * max_act).mean()))
            te_preds.append(ik_pred(m, X_te))
        te = float(((torch.stack(te_preds).mean(0) - Y_te).abs() * max_act).mean())
        res[K] = {'val_mae_mm': float(np.mean(vals)), 'val_per_seed': vals,
                  'test_mae_mm': te}
        log(f"K={K:2d}  val MAE={res[K]['val_mae_mm']:.3f} mm  "
            f"(seeds {', '.join(f'{v:.2f}' for v in vals)})  test MAE={te:.2f} mm")
    best = min(res, key=lambda k: res[k]['val_mae_mm'])
    log(f"Selected K (validation) = {best}")
    return {'K': res, 'K_selected': best}


# ── FK: window selection ────────────────────────────────────────────────────
def select_window(df, log):
    res = {}
    for W in WINDOWS:
        X, Yp, Yr, sp = FK.build_sequences(df, seq_len=W)
        tr = torch.tensor(np.where(sp == 'train')[0])
        te = torch.tensor(np.where(sp == 'test')[0])
        X_tr, Yp_tr, Yr_tr = X[tr], Yp[tr], Yr[tr]
        X_te, Yp_te = X[te], Yp[te]
        norm = FK.Normalizer().fit(Yp_tr)
        vals, te_preds = [], []
        for seed in SEEDS:
            if W == 5:
                state = torch.load(f"forward_lstm_{seed}.pt", map_location="cpu")
            else:
                _, _, state = FK.train_one(seed, X_tr, norm.transform(Yp_tr), Yr_tr,
                                           X_te, norm)
                torch.save(state, f"{OUT}/forward_lstm_W{W}_{seed}.pt")
            m = FK.ForwardLSTM()
            m.load_state_dict(state)
            m.eval()
            vi = val_idx(seed, len(X_tr))
            with torch.no_grad():
                pv = norm.inverse(m(X_tr[vi])[0])
                pt = norm.inverse(m(X_te)[0])
            vals.append(float((pv - Yp_tr[vi]).norm(dim=1).mean()))
            te_preds.append(pt)
        te_err = (torch.stack(te_preds).mean(0) - Yp_te).norm(dim=1)
        res[W] = {'val_pos_mm': float(np.mean(vals)), 'val_per_seed': vals,
                  'test_mean_mm': float(te_err.mean()),
                  'test_median_mm': float(te_err.median())}
        log(f"W={W:2d}  val pos err={res[W]['val_pos_mm']:.3f} mm  "
            f"(seeds {', '.join(f'{v:.2f}' for v in vals)})  "
            f"test mean={res[W]['test_mean_mm']:.2f}  median={res[W]['test_median_mm']:.2f}")
    best = min(res, key=lambda w: res[w]['val_pos_mm'])
    log(f"Selected window (validation) = {best}")
    return {'W': res, 'W_selected': best}


ORIG_MDN = IK.InverseMDN


def main():
    df = pd.read_csv("robot_data_new.csv")
    max_act = float(np.load("actuation_scaler_new.npy")[0])
    logf = open(f"{OUT}/select_hparams.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log("=== IK: K selection on validation ===")
    out = select_k(df, max_act, log)
    log("\n=== FK: window selection on validation ===")
    out.update(select_window(df, log))
    with open(f"{OUT}/select_hparams.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    log("Saved: camera_ready/select_hparams.json")


if __name__ == '__main__':
    main()

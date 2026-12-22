"""
Turn Qualisys recordings into the table used for training and evaluation
(robot_data_new.csv). See "Using your own recordings" in the README.

Run from pipeline/:
  python DataPipeline_New.py            keep the included actuation scale, for
                                        use with the included models
  python DataPipeline_New.py --train    compute the actuation scale from the
                                        recordings, before training new models
  --test-cases NAME [NAME ...]          recordings held out for testing
"""

import argparse
import pandas as pd
import numpy as np
import glob
import os
from scipy.spatial.transform import Rotation

DATA_DIR     = "../data/raw/Qualisys_FullNFinalData"
NEW_DATA_DIR = "../data/raw/FlexBot_NEW_String_Combo"
OUT_CSV      = "robot_data_new.csv"
SCALER_FILE  = "actuation_scaler_new.npy"
REF_FRAMES   = 100   # frames for home reference
DOWNSAMPLE   = 5     # keep every Nth frame (100Hz → 20Hz)
TEST_CASES   = ['FlexBot_ST_A+B(+) & C+D(-)_Combo',
                'FlexBot_ST_A+D(-)& B+C(+)_Combo']   # test cases of the paper


def parse_3d(fp, sep='\t'):
    df = pd.read_csv(fp, sep=sep, skiprows=11)
    return df.dropna(axis=1, how='all')


def parse_6d(fp, sep='\t'):
    df = pd.read_csv(fp, sep=sep, skiprows=13)
    df = df.dropna(axis=1, how='all')
    return df[[c for c in df.columns if not str(c).startswith(',')]]


def signed_disp(xyz, ref):
    delta = xyz - ref
    dist  = np.linalg.norm(delta, axis=1)
    sign  = np.where(np.abs(delta[:, 2]) > 0.5, np.sign(delta[:, 2]), 1.0)
    return sign * dist


def process_file_pair(f3d, f6d, label, sep='\t', ac_slope=None, ac_intercept=None):
    df3 = parse_3d(f3d, sep=sep)
    df6 = parse_6d(f6d, sep=sep)

    df = pd.merge(df3, df6, on='Frame', suffixes=('_3d', '_6d'))
    n  = len(df)

    # ── actuation ────────────────────────────────────────────────────────
    act       = {k: np.zeros(n) for k in 'ABCD'}
    drop_mask = np.zeros(n, dtype=bool)

    for marker in 'ABCD':
        xcol, ycol, zcol = f'ST_{marker} X', f'ST_{marker} Y', f'ST_{marker} Z'
        if xcol not in df.columns:
            continue  # marker absent in this file → actuation stays 0

        x = df[xcol].values.astype(float)
        y = df[ycol].values.astype(float)
        z = df[zcol].values.astype(float)

        lost = (x == 0) & (y == 0) & (z == 0)

        # reference from first REF_FRAMES good frames
        early = (~lost).copy(); early[REF_FRAMES:] = False
        if early.sum() < 10: early = ~lost
        ref = np.array([x[early].mean(), y[early].mean(), z[early].mean()])

        xyz = np.stack([x, y, z], axis=1)
        disp = signed_disp(xyz, ref)
        disp[lost] = np.nan
        act[marker] = disp

    # ── impute act_C for A&C(+) file (only fires if ST_C has occlusions) ─
    # A and C are antagonistic (corr ≈ -0.93). When ST_C is lost (zeros),
    # impute from linear model fitted on A&C(-).
    if 'A&C(+)' in label and 'ST_C X' in df.columns:
        c_nan = np.isnan(act['C'])
        if c_nan.any() and ac_slope is not None:
            act['C'][c_nan] = ac_slope * act['A'][c_nan] + ac_intercept
            print(f"    Imputed {c_nan.sum()} act_C values via antagonistic model")

    # drop frames where tracked marker is still NaN after imputation
    for marker in 'ABCD':
        xcol = f'ST_{marker} X'
        if xcol in df.columns:
            drop_mask |= np.isnan(act[marker])

    df = df[~drop_mask].reset_index(drop=True)
    for marker in 'ABCD':
        act[marker] = act[marker][~drop_mask]
    n = len(df)

    # ── home rotation ─────────────────────────────────────────────────────
    rot_raw = df[['Rot[0]','Rot[1]','Rot[2]',
                  'Rot[3]','Rot[4]','Rot[5]',
                  'Rot[6]','Rot[7]','Rot[8]']].values.astype(float)

    n_ref     = min(REF_FRAMES, n)
    R_home    = Rotation.from_matrix(rot_raw[:n_ref].reshape(-1,3,3)).mean().as_matrix()
    R_all     = rot_raw.reshape(n, 3, 3)
    R_rel     = R_home.T @ R_all   # (N,3,3)

    r6d = np.stack([
        R_rel[:,0,0], R_rel[:,1,0], R_rel[:,2,0],
        R_rel[:,0,1], R_rel[:,1,1], R_rel[:,2,1],
    ], axis=1)

    # ── tip position ──────────────────────────────────────────────────────
    tip_x = df['snake_tip X'].values.astype(float)
    y_col = 'Y_6d' if 'Y_6d' in df.columns else 'Y'
    z_col = 'Z_6d' if 'Z_6d' in df.columns else 'Z'
    tip_y = df[y_col].values.astype(float)
    tip_z = df[z_col].values.astype(float)

    result = pd.DataFrame({
        'case':  label,
        'frame': df['Frame'].values,
        'act_A': act['A'], 'act_B': act['B'],
        'act_C': act['C'], 'act_D': act['D'],
        'x': tip_x, 'y': tip_y, 'z': tip_z,
        'r6d_1': r6d[:,0], 'r6d_2': r6d[:,1], 'r6d_3': r6d[:,2],
        'r6d_4': r6d[:,3], 'r6d_5': r6d[:,4], 'r6d_6': r6d[:,5],
    })

    # ── downsample ────────────────────────────────────────────────────────
    result = result.iloc[::DOWNSAMPLE].reset_index(drop=True)
    return result


def get_file_pairs(directory, is_new=False):
    """Return list of (f3d, f6d, label, sep) tuples."""
    if is_new:
        suffix_3d = '_String_NEW.csv'
        suffix_6d = '_String_NEW_6D.csv'
        sep = ','
    else:
        suffix_3d = '_String.csv'
        suffix_6d = '_String_6D.csv'
        sep = '\t'

    files_3d = sorted([f for f in glob.glob(os.path.join(directory, '*.csv'))
                       if f.endswith(suffix_3d)])
    pairs = []
    for f3d in files_3d:
        f6d = f3d.replace(suffix_3d, suffix_6d)
        if not os.path.exists(f6d):
            print(f"  [SKIP – no 6D pair] {os.path.basename(f3d)}")
            continue
        label = os.path.basename(f3d).replace(suffix_3d, '')
        pairs.append((f3d, f6d, label, sep))
    return pairs


def fit_antagonistic_model():
    """Fit act_C = slope * act_A + intercept from A&C(-) file.
    Prefers new re-recorded file (0% ST_C occlusion)."""
    new_candidates = [f for f in glob.glob(os.path.join(NEW_DATA_DIR, '*A&C(-)*.csv'))
                      if not f.endswith('_6D.csv')]
    if new_candidates:
        f3d = new_candidates[0]
        f6d = f3d.replace('_String_NEW.csv', '_String_NEW_6D.csv')
        sep = ','
        print("  Using NEW A&C(-) file for antagonistic model fit")
    else:
        old_candidates = [f for f in glob.glob(os.path.join(DATA_DIR, '*.csv'))
                          if 'A&C(-)' in f and '_6D' not in f]
        if not old_candidates:
            print("  No A&C(-) recording: frames with a lost marker are dropped")
            return None, None
        f3d = old_candidates[0]
        f6d = f3d.replace('_String.csv', '_String_6D.csv')
        sep = '\t'
        print("  Using OLD A&C(-) file for antagonistic model fit")

    part = process_file_pair(f3d, f6d, 'tmp_fit', sep=sep)
    slope, intercept = np.polyfit(part['act_A'], part['act_C'], 1)
    print(f"  Antagonistic model: act_C = {slope:.4f} * act_A + {intercept:.4f}")
    return slope, intercept


def process(train=False, test_cases=TEST_CASES):
    print("Building file list...")
    new_pairs = get_file_pairs(NEW_DATA_DIR, is_new=True)
    old_pairs = get_file_pairs(DATA_DIR,     is_new=False)

    new_labels = {label for _, _, label, _ in new_pairs}
    print(f"  New files ({len(new_pairs)}): {sorted(new_labels)}")
    old_kept   = [(f3d, f6d, label, sep)
                  for f3d, f6d, label, sep in old_pairs
                  if label not in new_labels]
    print(f"  Old files skipped (replaced): {sorted(new_labels & {l for _,_,l,_ in old_pairs})}")
    print(f"  Old files kept: {len(old_kept)}")

    all_pairs = new_pairs + old_kept
    print(f"  Total file pairs: {len(all_pairs)}")
    if not all_pairs:
        raise SystemExit(f"No recordings found in {DATA_DIR}. Expected pairs "
                         "<name>_String.csv and <name>_String_6D.csv.")
    labels  = [label for _, _, label, _ in all_pairs]
    missing = [c for c in test_cases if c not in labels]
    if missing:
        raise SystemExit(f"Test recordings not found: {missing}\n"
                         f"Choose from {labels} with --test-cases.")

    print("\nFitting A–C antagonistic model from A&C(-) file...")
    ac_slope, ac_intercept = fit_antagonistic_model()

    parts = []
    for f3d, f6d, label, sep in all_pairs:
        src = 'NEW' if sep == ',' else 'OLD'
        print(f"  [{src}] {label[:55]:55s} ...", end=' ')
        part = process_file_pair(f3d, f6d, label, sep=sep,
                                 ac_slope=ac_slope, ac_intercept=ac_intercept)
        print(f"{len(part)} frames (after {DOWNSAMPLE}x downsample)")
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)
    print(f"\nTotal frames:     {len(df)}  (downsampled from 100Hz → {100//DOWNSAMPLE}Hz)")

    # ── normalise ─────────────────────────────────────────────────────────
    # The included models expect the included scale. Only new models get a new one.
    if train:
        max_act = df[['act_A','act_B','act_C','act_D']].abs().max().max()
    else:
        max_act = float(np.load(SCALER_FILE)[0])
    for m in 'ABCD':
        df[f'act_{m}_norm'] = df[f'act_{m}'] / max_act
    print(f"Actuation scale:  {max_act:.2f} mm ({'from the recordings' if train else 'included'})")

    # ── t-1 history ───────────────────────────────────────────────────────
    t1_cols = ['act_A_norm','act_B_norm','act_C_norm','act_D_norm',
               'x','y','z','r6d_1','r6d_2','r6d_3','r6d_4','r6d_5','r6d_6']
    df = df.sort_values(['case','frame']).reset_index(drop=True)
    for col in t1_cols:
        df[f'{col}_t1'] = df.groupby('case')[col].shift(1)
    df = df.dropna().reset_index(drop=True)
    print(f"After t-1 drop:   {len(df)}")

    # ── train / test split (whole recordings are held out) ───────────────
    df['split'] = df['case'].apply(lambda c: 'test' if c in test_cases else 'train')
    train_df = df[df['split']=='train']
    test_df  = df[df['split']=='test']
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")
    print(f"Test cases: {test_cases}")

    # ── sanity checks ─────────────────────────────────────────────────────
    print("\nActuation ranges (mm):")
    for m in 'ABCD':
        c = f'act_{m}'
        print(f"  {c}: [{df[c].min():.1f}, {df[c].max():.1f}]")

    print("\nTip position ranges (mm):")
    for ax in ['x','y','z']:
        print(f"  {ax}: [{df[ax].min():.1f}, {df[ax].max():.1f}]")

    print("\n6D rotation ranges:")
    for i in range(1,7):
        c = f'r6d_{i}'
        print(f"  {c}: [{df[c].min():.3f}, {df[c].max():.3f}]  std={df[c].std():.3f}")

    print("\nPer-case frames:")
    for case, cnt in df.groupby('case').size().items():
        src = 'NEW' if case in new_labels else 'OLD'
        print(f"  [{src}] {case}: {cnt}")

    df.to_csv(OUT_CSV, index=False)
    if train:
        np.save(SCALER_FILE, np.array([max_act]))
    print(f"\nSaved: {OUT_CSV}  ({len(df)} rows)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Build the training and test table from recordings.")
    ap.add_argument('--train', action='store_true',
                    help="compute a new actuation scale, before training new models")
    ap.add_argument('--test-cases', nargs='+', default=TEST_CASES, metavar='NAME',
                    help="names of the recordings held out for testing")
    args = ap.parse_args()
    process(args.train, args.test_cases)

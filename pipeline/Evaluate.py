"""
Evaluate the IK ensemble and the IK->FK round trip on the test recordings.

Run from pipeline/, after DataPipeline_New.py:  python Evaluate.py
"""

import pandas as pd
import torch

import RoundTrip as RT

ACT = ['act_A_norm', 'act_B_norm', 'act_C_norm', 'act_D_norm']


def main():
    df = pd.read_csv("robot_data_new.csv")
    ik_models, nx_mean, nx_std, max_act = RT.load_ik()
    fk_models, pos_mean, pos_std = RT.load_fk()

    # IK: actuation error on every test frame
    t = df[df['split'] == 'test']
    cols = (['x', 'y', 'z', 'x_t1', 'y_t1', 'z_t1'] +
            [f'r6d_{i}' for i in range(1, 7)] + [f'r6d_{i}_t1' for i in range(1, 7)] +
            [c + '_t1' for c in ACT])
    X = torch.tensor(t[cols].values, dtype=torch.float32)
    Y = torch.tensor(t[ACT].values, dtype=torch.float32) * max_act
    err = (RT.ik_batch(ik_models, nx_mean, nx_std, max_act, X) - Y).abs()
    per_frame = err.mean(1)
    print(f"=== IK ensemble, test (n={len(Y)}) ===")
    print(f"  MAE mean={err.mean():.2f}  median={per_frame.median():.2f}  "
          f"p90={torch.quantile(per_frame, 0.9):.2f}  max={per_frame.max():.2f} mm")
    print("  per string: " + "  ".join(f"{s}={err[:, i].mean():.2f}" for i, s in enumerate('ABCD')))

    # IK->FK round trip: tip position error of the predicted actuation
    seqs, pos_t, rot_t, pos_prev, rot_prev, act_prev = RT.build_test_data(df)
    X_ik = torch.cat([pos_t, pos_prev, rot_t, rot_prev, act_prev], dim=1)
    act = RT.ik_batch(ik_models, nx_mean, nx_std, max_act, X_ik) / max_act
    fk_in = torch.cat([seqs, act.unsqueeze(1)], dim=1)[:, -RT.SEQ_LEN:, :]
    e = (RT.fk_batch(fk_models, pos_mean, pos_std, fk_in) - pos_t).norm(dim=1)
    es, _ = e.sort()
    print(f"=== IK->FK round trip (n={len(e)}) ===")
    print(f"  mean={e.mean():.2f}  median={es[len(es) // 2]:.2f}  p90={es[int(0.9 * len(es))]:.2f} mm")


if __name__ == '__main__':
    main()

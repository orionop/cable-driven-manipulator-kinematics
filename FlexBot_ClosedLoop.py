"""
Closed-loop IK controller for FlexBot.
Requires:
  - FlexBot_Closed_Loop.ino flashed on Arduino
  - Qualisys QTM streaming (snake_tip rigid body)
  - Trained models in correct_pipeline/

Usage:
  python FlexBot_ClosedLoop.py --target 10 20 -30
"""

import asyncio, serial, time, json, argparse
import numpy as np
import torch
from torch import nn
import qtm

MODEL_DIR   = r"C:\FlexBot\correct_pipeline"
SERIAL_PORT = "COM5"
BAUD        = 115200
QTM_HOST    = "10.61.6.107"
SETTLE_SEC  = 4.0
SEEDS       = [42, 7, 13, 99, 2024]

# Geometric conversion: pulley radius 17mm
PULLEY_SLOPE = 17.0 * np.pi / 180.0   # mm per degree

# Safety clamp: ±30 deg from center = ±8.9mm max cable travel
ANGLE_MIN = 60
ANGLE_MAX = 120


# ── Model ─────────────────────────────────────────────────────────────────────
class InverseMDN(nn.Module):
    def __init__(self, in_dim=22, n_gauss=8, out_dim=4):
        super().__init__()
        self.n_gauss = n_gauss; self.out_dim = out_dim
        self.backbone = nn.Sequential(
            nn.Linear(in_dim,128),nn.SiLU(),nn.BatchNorm1d(128),
            nn.Linear(128,256),nn.SiLU(),nn.BatchNorm1d(256),
            nn.Linear(256,256),nn.SiLU(),nn.BatchNorm1d(256),
            nn.Linear(256,128),nn.SiLU(),nn.BatchNorm1d(128),
            nn.Linear(128,64),nn.SiLU())
        self.pi_head    = nn.Linear(64, n_gauss)
        self.mu_head    = nn.Linear(64, n_gauss * out_dim)
        self.log_s_head = nn.Linear(64, n_gauss * out_dim)

    def forward(self, x):
        h  = self.backbone(x)
        pi = torch.softmax(self.pi_head(h), dim=-1)
        mu = self.mu_head(h).view(-1, self.n_gauss, self.out_dim)
        sigma = torch.exp(self.log_s_head(h).clamp(-8, 4)).view(-1, self.n_gauss, self.out_dim)
        return pi, mu, sigma


def load_ik_ensemble():
    models = []
    for seed in SEEDS:
        m = InverseMDN()
        m.load_state_dict(torch.load(
            f"{MODEL_DIR}/inverse_mdn_acthist_{seed}.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    norm    = np.load(f"{MODEL_DIR}/norm_X_mdn_acthist.npy")
    nx_mean = torch.tensor(norm[0], dtype=torch.float32)
    nx_std  = torch.tensor(norm[1], dtype=torch.float32)
    max_act = float(np.load(f"{MODEL_DIR}/actuation_scaler_new.npy")[0])
    print(f"  max_act (training range): {max_act:.1f} mm")
    return models, nx_mean, nx_std, max_act


def ik_predict(models, nx_mean, nx_std, max_act,
               pos, rot6d, pos_prev, rot6d_prev, act_prev_norm):
    x   = np.concatenate([pos, pos_prev, rot6d, rot6d_prev, act_prev_norm])
    x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    x_n = (x_t - nx_mean) / nx_std
    preds = []
    with torch.no_grad():
        for m in models:
            pi, mu, _ = m(x_n)
            best = pi.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, 1, 4)
            preds.append(mu.gather(1, best).squeeze(1))
    act_norm = torch.stack(preds).mean(0).squeeze(0).numpy()
    act_mm   = np.clip(act_norm * max_act, -max_act, max_act)
    return act_mm


def actuation_to_angles(act_mm):
    """Geometric: mm -> degrees. Clamp to safe range."""
    x_raw = 90.0 + act_mm[0] / PULLEY_SLOPE   # A string (X servo)
    y_raw = 90.0 + act_mm[1] / PULLEY_SLOPE   # B string (Y servo)
    x_ang = int(np.clip(x_raw, ANGLE_MIN, ANGLE_MAX))
    y_ang = int(np.clip(y_raw, ANGLE_MIN, ANGLE_MAX))
    if x_ang != int(x_raw): print(f"  WARNING: X clamped {x_raw:.1f} -> {x_ang}")
    if y_ang != int(y_raw): print(f"  WARNING: Y clamped {y_raw:.1f} -> {y_ang}")
    return x_ang, y_ang


def send_servo(ser, x_angle, y_angle):
    cmd = f"X:{x_angle} Y:{y_angle}\n"
    ser.write(cmd.encode())
    ser.readline()


async def get_tip_pose(conn, home):
    """Returns pos_rel (mm, 3), rot6d (6,) using 6DOF rigid body only."""
    packet       = await conn.get_current_frame(components=["6d"])
    _, bodies    = packet.get_6d()
    pos_body, rot_body = bodies[0]
    pos          = np.array([pos_body.x, pos_body.y, pos_body.z])
    R            = np.array(rot_body.matrix).reshape(3, 3)
    pos_rel      = pos - home["tip_pos"]
    R_rel        = home["R_home"].T @ R
    rot6d        = np.concatenate([R_rel[:, 0], R_rel[:, 1]])
    return pos_rel, rot6d


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Target tip position in mm relative to home")
    args = parser.parse_args()

    print("Loading IK ensemble...")
    models, nx_mean, nx_std, max_act = load_ik_ensemble()
    print(f"Safe servo range: {ANGLE_MIN}-{ANGLE_MAX} deg "
          f"(max cable: {(ANGLE_MAX-90)*PULLEY_SLOPE:.1f} mm)")

    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=2)
    time.sleep(2); ser.readline()
    print("Arduino connected")

    # Send to home and confirm before proceeding
    send_servo(ser, 90, 90)
    print("Servos at home (90, 90). Confirm robot looks straight, then press Enter.")
    input()

    conn = await qtm.connect(QTM_HOST)
    if conn is None:
        print("ERROR: Could not connect to QTM at", QTM_HOST)
        ser.close()
        return
    print("QTM connected")

    # Record home pose
    print("Recording home pose (keep robot still)...")
    await asyncio.sleep(1)
    packet              = await conn.get_current_frame(components=["6d"])
    _, bodies           = packet.get_6d()
    pos_body, rot_body  = bodies[0]
    home = {
        "tip_pos": np.array([pos_body.x, pos_body.y, pos_body.z]),
        "R_home":  np.array(rot_body.matrix).reshape(3, 3),
    }
    print(f"Home pos: {np.round(home['tip_pos'], 1)} mm")
    print("Home recorded.")

    target_list  = [np.array(args.target)] if args.target else [np.zeros(3)]
    target_rot6d = np.array([1,0,0, 0,1,0], dtype=float)

    act_prev_norm = np.zeros(4)
    pos_prev      = np.zeros(3)
    rot6d_prev    = np.array([1,0,0, 0,1,0], dtype=float)

    log = []
    print(f"\nQuasi-static tracking: {len(target_list)} setpoint(s), {SETTLE_SEC}s settle each")

    for step, target_pos in enumerate(target_list):
        print(f"\n[{step+1}/{len(target_list)}] Target: {target_pos} mm")

        act_cmd_mm = ik_predict(models, nx_mean, nx_std, max_act,
                                target_pos, target_rot6d,
                                pos_prev, rot6d_prev, act_prev_norm)
        print(f"  IK output (mm): A={act_cmd_mm[0]:.1f} B={act_cmd_mm[1]:.1f} "
              f"C={act_cmd_mm[2]:.1f} D={act_cmd_mm[3]:.1f}")

        x_ang, y_ang = actuation_to_angles(act_cmd_mm)
        print(f"  Servo angles: X={x_ang} Y={y_ang}  (sending...)")
        send_servo(ser, x_ang, y_ang)
        print(f"  Waiting {SETTLE_SEC}s for settle...")

        await asyncio.sleep(SETTLE_SEC)

        pos, rot6d = await get_tip_pose(conn, home)
        pos_err = float(np.linalg.norm(pos - target_pos))
        print(f"  Actual pos: {np.round(pos,1)} mm  Error: {pos_err:.1f} mm")

        log.append({
            "step":    step,
            "target":  target_pos.tolist(),
            "pos":     pos.tolist(),
            "err":     pos_err,
            "act_cmd": act_cmd_mm.tolist(),
            "servo":   [x_ang, y_ang],
        })

        act_prev_norm = act_cmd_mm / max_act
        pos_prev      = pos.copy()
        rot6d_prev    = rot6d.copy()

    # Return home safely
    send_servo(ser, 90, 90)
    print("\nReturned to home (90, 90).")

    mean_err = np.mean([r["err"] for r in log])
    print(f"Done. {len(log)} setpoints. Mean error: {mean_err:.1f} mm")
    with open("closed_loop_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print("Log saved: closed_loop_log.json")
    ser.close()


if __name__ == "__main__":
    asyncio.run(main())

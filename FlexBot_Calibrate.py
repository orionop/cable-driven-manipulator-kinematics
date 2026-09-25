"""
Calibration script: maps servo angle -> cable displacement (mm).
Run BEFORE closed-loop control.

Steps:
  1. Flash FlexBot_Closed_Loop.ino to Arduino
  2. Start Qualisys QTM and begin streaming
  3. Run this script -- it sweeps both servos and records Qualisys readings
  4. Saves: calibration.json  (angle -> mm linear coefficients)
"""

import asyncio, serial, time, json
import numpy as np
import qtm

SERIAL_PORT = "COM5"
BAUD        = 115200
QTM_HOST    = "10.61.6.107"

SWEEP    = [0, 20, 40, 60, 90, 120, 140, 160, 180]
HOLD_SEC = 3.0


def connect_arduino():
    s = serial.Serial(SERIAL_PORT, BAUD, timeout=2)
    time.sleep(2)
    s.readline()
    print("Arduino connected")
    return s


def send_angle(ser, x_angle, y_angle):
    cmd = f"X:{x_angle} Y:{y_angle}\n"
    ser.write(cmd.encode())
    resp = ser.readline().decode().strip()
    return resp


def compute_displacement(home, current):
    delta = current - home
    dist  = np.linalg.norm(delta)
    sign  = np.sign(delta[2]) if abs(delta[2]) > 0.1 else 1.0
    return float(sign * dist)


async def get_markers(conn):
    packet = await conn.get_current_frame(components=["3d"])
    _, markers = packet.get_3d_markers()
    names = ["A", "B", "C", "D"]   # must match order in QTM — 4 markers
    return {n: np.array([m.x, m.y, m.z]) for n, m in zip(names, markers)}


async def main():
    ser = connect_arduino()

    conn = await qtm.connect(QTM_HOST)
    if conn is None:
        print("ERROR: Could not connect to QTM at", QTM_HOST)
        ser.close()
        return
    print("QTM connected")

    # Home
    send_angle(ser, 90, 90)
    await asyncio.sleep(3)
    home = await get_markers(conn)
    print("Home recorded")

    results = {"X": [], "Y": []}

    print("\nSweeping X axis (A&C)...")
    for angle in SWEEP:
        send_angle(ser, angle, 90)
        await asyncio.sleep(HOLD_SEC)
        pos = await get_markers(conn)
        disp_A = compute_displacement(home["A"], pos["A"])
        disp_C = compute_displacement(home["C"], pos["C"])
        print(f"  X={angle}  A={disp_A:.1f}mm  C={disp_C:.1f}mm")
        results["X"].append({"angle": angle, "A_mm": disp_A, "C_mm": disp_C})
    send_angle(ser, 90, 90)
    await asyncio.sleep(2)

    print("\nSweeping Y axis (B&D)...")
    for angle in SWEEP:
        send_angle(ser, 90, angle)
        await asyncio.sleep(HOLD_SEC)
        pos = await get_markers(conn)
        disp_B = compute_displacement(home["B"], pos["B"])
        disp_D = compute_displacement(home["D"], pos["D"])
        print(f"  Y={angle}  B={disp_B:.1f}mm  D={disp_D:.1f}mm")
        results["Y"].append({"angle": angle, "B_mm": disp_B, "D_mm": disp_D})
    send_angle(ser, 90, 90)

    x_angles = [r["angle"] - 90 for r in results["X"]]
    y_angles = [r["angle"] - 90 for r in results["Y"]]

    cal = {
        "A_slope": float(np.polyfit(x_angles, [r["A_mm"] for r in results["X"]], 1)[0]),
        "C_slope": float(np.polyfit(x_angles, [r["C_mm"] for r in results["X"]], 1)[0]),
        "B_slope": float(np.polyfit(y_angles, [r["B_mm"] for r in results["Y"]], 1)[0]),
        "D_slope": float(np.polyfit(y_angles, [r["D_mm"] for r in results["Y"]], 1)[0]),
    }
    print("\nCalibration (mm per degree from center):")
    for k, v in cal.items():
        print(f"  {k}: {v:.4f} mm/deg")

    with open("calibration.json", "w") as f:
        json.dump({"calibration": cal, "raw": results}, f, indent=2)
    print("\nSaved calibration.json")
    ser.close()


if __name__ == "__main__":
    asyncio.run(main())

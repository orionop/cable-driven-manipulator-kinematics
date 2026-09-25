"""
3D visualization of FlexBot workspace + arm configurations.
Outputs: workspace.html (interactive Plotly)
"""

import struct, torch, pandas as pd
import plotly.graph_objects as go


# ── Load trajectory data ──────────────────────────────────────────────────────
df   = pd.read_csv("robot_data_new.csv")
test = df[df["split"] == "test"].reset_index(drop=True)

# tip positions (mm) relative to home
tx = list(test["x"])
ty = list(test["y"])
tz = list(test["z"])

# also load FK predictions if they exist
try:
    # Run FK on test sequences to get predicted positions
    from SimClosedLoop import ForwardLSTM, load_fk, build_test_data

    fk_models, pos_mean, pos_std = load_fk()
    seqs, pos_t, *_ = build_test_data(df)

    BATCH = 512
    preds = []
    with torch.no_grad():
        for i in range(0, len(seqs), BATCH):
            for m in fk_models:
                pass
    # Just use ground truth for now
    fk_preds = None
    print("Using ground truth positions")
except Exception as e:
    fk_preds = None
    print(f"FK load skipped: {e}")


# ── Parse STL ─────────────────────────────────────────────────────────────────
def read_stl(path):
    vx, vy, vz = [], [], []
    ix, iy, iz = [], [], []
    i = 0
    with open(path, "rb") as f:
        f.read(84)  # header + tri count
        while True:
            chunk = f.read(50)
            if len(chunk) < 50:
                break
            f.seek(-50 + 12, 1)
            for _ in range(3):
                x, y, z = struct.unpack("<fff", f.read(12))
                vx.append(x); vy.append(y); vz.append(z)
            f.read(2)
            n = len(vx)
            ix.append(n-3); iy.append(n-2); iz.append(n-1)
            i += 1
    return vx, vy, vz, ix, iy, iz

print("Loading STL...")
vx, vy, vz, six, siy, siz = read_stl(
    "/Users/anuragx/Desktop/FlexBot_Final_Setup.STL")

# Center in XZ, then rotate: arm long axis Y → Z (vertical)
# STL Y is arm length (483mm), tip at min(vy), base at max(vy)
cx = (max(vx)+min(vx))/2
cz_stl = (max(vz)+min(vz))/2
tip_y  = min(vy)   # tip end of arm in STL

# Rotate: new_X=old_X-cx, new_Y=old_Z-cz_stl, new_Z=-(old_Y-tip_y)
# So tip_y maps to Z=0 (home), base maps to Z=+arm_length
new_vx = [v - cx        for v in vx]
new_vy = [v - cz_stl    for v in vz]   # STL Z → world Y
new_vz = [+(v - tip_y)  for v in vy]   # STL Y → world Z (tip=0, base=+arm_len)
vx, vy, vz = new_vx, new_vy, new_vz
print(f"STL rotated. Span: {max(vx)-min(vx):.0f} x {max(vy)-min(vy):.0f} x {max(vz)-min(vz):.0f} mm")
ARM_LEN = max(vz)   # arm length in mm
print(f"Arm length: {ARM_LEN:.0f} mm")


# ── PCC arc helper ────────────────────────────────────────────────────────────
def pcc_arc(tip_xyz, arm_len, n=60):
    """Cubic bezier from base (0,0,arm_len) to tip (tx,ty,tz).
    Two control points create realistic S-curve bending."""
    tx, ty, tz = tip_xyz
    bx, by, bz = 0.0, 0.0, float(arm_len)
    # p1: upper third — barely any lateral offset yet (stiff near base)
    p1x, p1y, p1z = tx*0.02, ty*0.02, bz*0.72
    # p2: lower third — most of the bending happens here (flexible distal end)
    p2x, p2y, p2z = tx*1.15, ty*1.15, bz*0.15 + tz*0.6
    t_vals = [i/(n-1) for i in range(n)]
    def cubic(t, p0, p1, p2, p3):
        return ((1-t)**3*p0 + 3*(1-t)**2*t*p1
                + 3*(1-t)*t**2*p2 + t**3*p3)
    xs = [cubic(t, bx, p1x, p2x, tx) for t in t_vals]
    ys = [cubic(t, by, p1y, p2y, ty) for t in t_vals]
    zs = [cubic(t, bz, p1z, p2z, tz) for t in t_vals]
    return xs, ys, zs


def deflection_angle_deg(tip_xyz, arm_len):
    """Approximate tip deflection angle from vertical (degrees)."""
    tx, ty, tz = tip_xyz
    lateral = (tx**2 + ty**2)**0.5
    return (lateral / arm_len) * (180 / 3.14159)


# ── Build figure ──────────────────────────────────────────────────────────────
fig = go.Figure()

# 1. STL mesh (base bracket)
fig.add_trace(go.Mesh3d(
    x=vx, y=vy, z=vz,
    i=six, j=siy, k=siz,
    color="#b0bec5",
    opacity=0.35,
    name="Robot structure (CAD mesh)",
    showlegend=True,
    lighting=dict(ambient=0.6, diffuse=0.8),
))

# 2. Workspace cloud (all test tip positions)
color_vals = tz  # color by z height
fig.add_trace(go.Scatter3d(
    x=tx, y=ty, z=tz,
    mode="markers",
    marker=dict(
        size=2.5,
        color=color_vals,
        colorscale="Viridis",
        colorbar=dict(
            title=dict(text="Tip Z offset (mm)", side="right"),
            thickness=12, len=0.4, x=1.12, y=0.75,
        ),
        opacity=0.6,
    ),
    name="Tip position — test set (N=1,406)",
))

# 3. Sample arm configurations (PCC arcs), colored by bending angle
# Plasma colorscale: low angle = dark purple, high = yellow
import colorsys

step = max(1, len(tx) // 50)
angles = [deflection_angle_deg((tx[i], ty[i], tz[i]), ARM_LEN)
          for i in range(0, len(tx), step)]
max_ang = max(angles) if angles else 1.0

def plasma(t):
    # approximate plasma colorscale: purple→red→orange→yellow
    r = min(1.0, 0.05 + 2.5*t)
    g = max(0.0, min(1.0, 2.0*t - 0.5))
    b = max(0.0, 1.0 - 3.5*t)
    return f"rgba({int(r*255)},{int(g*255)},{int(b*255)},0.65)"

legend_added = False
for k, i in enumerate(range(0, len(tx), step)):
    xs, ys, zs = pcc_arc((tx[i], ty[i], tz[i]), ARM_LEN)
    ang = angles[k]
    col = plasma(ang / max_ang)
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="lines",
        line=dict(color=col, width=3),
        showlegend=not legend_added,
        name="Sampled arm configurations (PCC approx.)",
    ))
    legend_added = True

# Dummy colorbar trace for bending angle
fig.add_trace(go.Scatter3d(
    x=[None], y=[None], z=[None],
    mode="markers",
    marker=dict(
        size=0,
        color=[0, max_ang],
        colorscale="Plasma",
        colorbar=dict(
            title=dict(text="Bending angle (°)", side="right"),
            thickness=12, len=0.4, x=1.0, y=0.25,
        ),
        showscale=True,
    ),
    showlegend=False,
))

# 4. Base (top, fixed mount) and tip home
fig.add_trace(go.Scatter3d(
    x=[0], y=[0], z=[ARM_LEN],
    mode="markers+text",
    marker=dict(size=10, color="#212121", symbol="square"),
    text=["Fixed base"],
    textposition="top center",
    textfont=dict(size=10),
    name="Fixed base (proximal end)",
))
fig.add_trace(go.Scatter3d(
    x=[0], y=[0], z=[0],
    mode="markers+text",
    marker=dict(size=9, color="#c62828", symbol="diamond"),
    text=["Home position"],
    textposition="bottom center",
    textfont=dict(size=10),
    name="Tip home position",
))

fig.update_layout(
    title=dict(
        text="Cable-Driven Flexible Manipulator — Learned Workspace & Tip Configurations",
        font=dict(size=14, family="Arial"),
        x=0.5, xanchor="center",
    ),
    scene=dict(
        xaxis=dict(title="X displacement (mm)", showgrid=True, gridcolor="#ddd"),
        yaxis=dict(title="Y displacement (mm)", showgrid=True, gridcolor="#ddd"),
        zaxis=dict(title="Z — arm length axis (mm)", showgrid=True, gridcolor="#ddd"),
        aspectmode="data",
        bgcolor="white",
        camera=dict(eye=dict(x=1.4, y=1.4, z=0.5)),
    ),
    legend=dict(
        x=0.01, y=0.99,
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="#ccc", borderwidth=1,
        font=dict(size=11, family="Arial"),
    ),
    margin=dict(l=0, r=0, t=50, b=0),
    width=1000,
    height=750,
    paper_bgcolor="white",
    plot_bgcolor="white",
)

out = "workspace.html"
fig.write_html(out)
print(f"Saved: {out}")

# Static PNG for paper figure
try:
    fig.write_image("workspace_fig.png", width=1200, height=900, scale=2)
    print("Saved: workspace_fig.png (for paper)")
except Exception as e:
    print(f"PNG export skipped: {e}")

print("Open in browser to interact.")

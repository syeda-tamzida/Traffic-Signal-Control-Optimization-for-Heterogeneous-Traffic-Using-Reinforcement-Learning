import pickle, sys, numpy as np, sumolib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib import animation

T0, T1, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
R = pickle.load(open("record.pkl", "rb"))
ev = pd.read_csv("eval.csv").groupby("ctrl")[["wait", "queue", "trips"]].mean()
net = sumolib.net.readNet(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src/environments/tigerpass/tigerpass.net.xml"))
TYPES = {  # name, colour, length, width
 "car": ("Car", "#3a86ff", 4.6, 1.8), "cng": ("CNG auto-rickshaw", "#2dc653", 2.7, 1.4),
 "motorcycle": ("Motorcycle", "#ff006e", 2.2, 0.8), "bus": ("Bus", "#d00000", 10.6, 2.5),
 "truck": ("Truck", "#8d5524", 7.5, 2.4), "rickshaw": ("Rickshaw", "#8338ec", 2.3, 1.2),
 "human_howler": ("Human hauler", "#ffbe0b", 5.0, 1.6), "tempu": ("Tempo", "#00a6a6", 2.7, 1.5),
 "cycle": ("Bicycle", "#fb5607", 1.8, 0.65)}

def rect(x, y, ang, L, W):
    a = np.radians(ang); d = np.array([np.sin(a), np.cos(a)]); n = np.array([d[1], -d[0]])
    f = np.array([x, y]); b = f - d * L
    return [f + n * W / 2, f - n * W / 2, b - n * W / 2, b + n * W / 2]

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
fig.text(0.03, 0.955, "Tigerpass intersection, Chattogram — fixed-time signal vs reinforcement learning (SUMO)", fontsize=19, weight="bold")
fig.text(0.03, 0.925, "Same traffic, same random seed. Nine vehicle types share the road, drawn to scale (central 200 m shown). The RL controller picks the next green phase every 5 s.", fontsize=12, color="#555")
axes, polys, bars, heads = [], [], [], []
for k, (ctrl, label) in enumerate([("fixed", "Fixed-time plan (33 s / 6 s greens)"), ("rl", "Reinforcement learning (IDQN-style DQN)")]):
    ax = fig.add_axes([0.02 + k * 0.40, 0.25, 0.38, 0.58]); ax.set_facecolor("#eef0e6")
    for e in net.getEdges():
        for ln in e.getLanes():
            sh = np.array(ln.getShape()); d = sh[-1] - sh[0]; d /= np.linalg.norm(d); n = np.array([d[1], -d[0]]) * ln.getWidth() / 2
            ax.add_patch(plt.Polygon([sh[0] + n, sh[-1] + n, sh[-1] - n, sh[0] - n], color="#5c5f66", zorder=0, lw=0))
            ax.plot(*np.array([sh[0] + n, sh[-1] + n]).T, color="white", lw=.8, ls=(0, (6, 6)), alpha=.6, zorder=1)
    ax.add_patch(plt.Rectangle((137.2, 137.2), 25.6, 25.6, color="#5c5f66", zorder=0))
    ax.set_xlim(50, 250); ax.set_ylim(50, 250); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#ccc")
    pc = PolyCollection([], zorder=3, edgecolors="none"); ax.add_collection(pc)
    lc = LineCollection([], linewidths=7, zorder=4); ax.add_collection(lc)
    h = ax.set_title("", loc="left", fontsize=13, pad=8)
    ax.text(0.0, 1.09, label, transform=ax.transAxes, fontsize=15, weight="bold", color="#d62828" if ctrl == "fixed" else "#2a9d8f")
    axes.append(ax); polys.append(pc); bars.append(lc); heads.append(h)
# legend
la = fig.add_axes([0.81, 0.25, 0.18, 0.63]); la.axis("off")
la.text(0, 0.99, "Vehicle types", fontsize=13, weight="bold", va="top")
for i, (k, (n_, c, L, W)) in enumerate(TYPES.items()):
    la.add_patch(plt.Rectangle((0.02, 0.9 - i * 0.068), 0.12 * L / 10.6 + 0.03, 0.03, color=c)); la.text(0.22, 0.915 - i * 0.068, n_, fontsize=11, va="center")
la.set_xlim(0, 1); la.set_ylim(0, 1)
dw = 100 * (1 - ev.loc["rl", "wait"] / ev.loc["fixed", "wait"]); dq = 100 * (1 - ev.loc["rl", "queue"] / ev.loc["fixed", "queue"]); dt = 100 * (ev.loc["rl", "trips"] / ev.loc["fixed", "trips"] - 1)
la.text(0, 0.24, "Over a full hour, 5 new seeds:", fontsize=11.5, weight="bold", va="top")
la.text(0, 0.17, f"waiting time  −{dw:.0f}%\nqueued vehicles  −{dq:.0f}%\nvehicles served  +{dt:.0f}%", fontsize=11.5, va="top", linespacing=1.6, color="#2a9d8f")
# queue chart
cx = fig.add_axes([0.06, 0.07, 0.72, 0.13])
tq = np.arange(len(R["fixed"]["frames"])) + 1
qf = np.array([f["queued"] for f in R["fixed"]["frames"]]); qr = np.array([f["queued"] for f in R["rl"]["frames"]])
sm = lambda a: pd.Series(a).rolling(30, min_periods=1).mean().values
lf, = cx.plot([], [], color="#d62828", lw=2, label="Fixed-time"); lr, = cx.plot([], [], color="#2a9d8f", lw=2, label="Reinforcement learning")
cx.set_xlim(T0 / 60, T1 / 60); cx.set_ylim(0, max(qf[T0:T1].max(), qr[T0:T1].max()) * 1.1)
cx.set_xlabel("simulation time (minutes)", fontsize=11); cx.set_ylabel("vehicles stopped\n(30 s average)", fontsize=10)
cx.legend(loc="lower right", frameon=False, ncol=2, fontsize=11); cx.grid(alpha=.3)
for s_ in ("top", "right"): cx.spines[s_].set_visible(False)
lanes = {ln.getID(): ln for e in net.getEdges() for ln in e.getLanes()}

def draw(t):
    for k, ctrl in enumerate(("fixed", "rl")):
        fr = R[ctrl]["frames"][t - 1]
        verts, cols = [], []
        for typ, x, y, ang, sp in fr["v"]:
            n_, c, L, W = TYPES.get(typ, ("", "#999", 4, 1.8)); verts.append(rect(x, y, ang, L, W)); cols.append(c)
        polys[k].set_verts(verts); polys[k].set_facecolor(cols)
        st = {}
        for i, ln in enumerate(R[ctrl]["links"]):
            ch = fr["tls"][i]; rank = {"G": 3, "g": 3, "y": 2}.get(ch, 1); st[ln] = max(st.get(ln, 0), rank)
        segs, bc = [], []
        for ln, rk in st.items():
            sh = np.array(lanes[ln].getShape()); p = sh[-1]; d = sh[-1] - sh[-2]; d /= np.linalg.norm(d); n = np.array([d[1], -d[0]])
            segs.append([p - n * 1.6, p + n * 1.6]); bc.append({3: "#38b000", 2: "#ffb703", 1: "#e63946"}[rk])
        bars[k].set_segments(segs); bars[k].set_color(bc)
        heads[k].set_text(f"{fr['queued']} vehicles stopped")
    i = t
    lf.set_data(tq[T0:i] / 60, sm(qf)[T0:i]); lr.set_data(tq[T0:i] / 60, sm(qr)[T0:i])
    clock.set_text(f"t = {t // 60:02d}:{t % 60:02d}")
    return []
clock = fig.text(0.81, 0.2, "", fontsize=22, family="DejaVu Sans Mono", weight="bold")
ani = animation.FuncAnimation(fig, draw, frames=range(T0, T1))
ani.save(OUT, writer=animation.FFMpegWriter(fps=30, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "27", "-movflags", "+faststart"]))
print("saved", OUT)

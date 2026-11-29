import json, numpy as np, xml.etree.ElementTree as ET, env, libsumo as traci
from dqn import MLP
sizes = json.load(open("train_log.json"))["sizes"]; q = MLP.load("idqn_tigerpass.npz", sizes)
rows = []
for seed in range(1000, 1005):
    for ctrl in ("fixed", "rl"):
        E = env.Tigerpass(fixed=(ctrl == "fixed"), extra_args=["--tripinfo-output", f"trip_{ctrl}.xml"])
        s = E.reset(seed=seed); done = False; qs = []; phases = []
        while not done:
            a = 0 if ctrl == "fixed" else int(np.argmax(q.forward(s[None])[0]))
            s, r, done = E.step(a); qs.append(env.queued_total()); phases.append(a)
        traci.close()
        t = ET.parse(f"trip_{ctrl}.xml").getroot()
        w = [float(x.get("waitingTime")) for x in t]; l = [float(x.get("timeLoss")) for x in t]
        sw = sum(1 for i in range(1, len(phases)) if phases[i] != phases[i-1])
        rows.append(dict(seed=seed, ctrl=ctrl, trips=len(w), wait=np.mean(w), timeloss=np.mean(l), queue=np.mean(qs),
                         mean_green_s=(len(phases) * 5 / max(sw, 1)) if ctrl == "rl" else None))
import pandas as pd
d = pd.DataFrame(rows); print(d.round(1).to_string()); print(d.groupby("ctrl")[["trips", "wait", "timeloss", "queue", "mean_green_s"]].mean().round(1))
d.to_csv("eval.csv", index=False)

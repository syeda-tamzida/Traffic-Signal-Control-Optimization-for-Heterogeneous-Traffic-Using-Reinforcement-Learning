import json, pickle, numpy as np, env, libsumo as traci
from dqn import MLP
sizes = json.load(open("train_log.json"))["sizes"]; q = MLP.load("idqn_tigerpass.npz", sizes)
SEED = 1000; out = {}
for ctrl in ("fixed", "rl"):
    E = env.Tigerpass(fixed=(ctrl == "fixed")); s = E.reset(seed=SEED)
    links = traci.trafficlight.getControlledLinks("t")
    frames = []; arrived = 0; waits = []
    def rec(t):
        global arrived
        vs = traci.vehicle.getIDList()
        frames.append(dict(t=t, tls=traci.trafficlight.getRedYellowGreenState("t"),
            v=[(traci.vehicle.getTypeID(v), *traci.vehicle.getPosition(v), traci.vehicle.getAngle(v), traci.vehicle.getSpeed(v)) for v in vs],
            queued=env.queued_total(), arrived=traci.simulation.getArrivedNumber()))
    done = False
    while not done:
        a = 0 if ctrl == "fixed" else int(np.argmax(q.forward(s[None])[0]))
        s, r, done = E.step(a, on_sim_step=rec)
    out[ctrl] = dict(frames=frames, links=[l[0][0] if l else None for l in links])
    traci.close()
pickle.dump(out, open("record.pkl", "wb")); print({k: len(v["frames"]) for k, v in out.items()}, out["fixed"]["links"])

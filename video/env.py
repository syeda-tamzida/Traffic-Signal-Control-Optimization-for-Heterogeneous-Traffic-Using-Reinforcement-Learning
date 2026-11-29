"""Tigerpass single-intersection environment (libsumo), mirroring the RESCO setup used in the paper:
5 s decisions, 4 green phases, 3 s yellow on a switch, IDQN-style lane state and negative-waiting reward."""
import os, numpy as np, libsumo as traci

NET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "environments", "tigerpass")
GREENS = ["GGrrrrGGrrrr", "rrGrrrrrGrrr", "rrrGGrrrrGGr", "rrrrrGrrrrrG"]
LANES = [f"{d}_in_{i}" for d in ("south", "west", "north", "east") for i in (0, 1)]
STEP, YELLOW, MAXD = 5, 3, 200.0

def yellow(a, b):
    return "".join("y" if c in "Gg" and n in "rs" else c for c, n in zip(GREENS[a], GREENS[b]))

class Tigerpass:
    def __init__(self, seed=0, end=3600, fixed=False, extra_args=()):
        self.seed, self.end, self.fixed, self.extra = seed, end, fixed, list(extra_args)

    def reset(self, seed=None):
        try: traci.close()
        except Exception: pass
        s = self.seed if seed is None else seed
        traci.start(["sumo", "-c", os.path.join(NET_DIR, "tigerpass.sumocfg"), "--seed", str(s),
                     "--no-step-log", "--no-warnings", "--time-to-teleport", "300",
                     "--end", str(self.end)] + self.extra)
        self.phase, self.t = 0, 0
        if not self.fixed:
            traci.trafficlight.setRedYellowGreenState("t", GREENS[0])
        self.lane_len = {l: traci.lane.getLength(l) for l in LANES}
        return self.state()

    def lane_obs(self, l):
        q = a = w = 0.0
        for v in traci.lane.getLastStepVehicleIDs(l):
            if self.lane_len[l] - traci.vehicle.getLanePosition(v) > MAXD: continue
            sp = traci.vehicle.getSpeed(v)
            if sp < 0.1: q += 1
            else: a += 1
            w += traci.vehicle.getWaitingTime(v)
        return q, a, w

    def state(self):
        obs = [self.lane_obs(l) for l in LANES]
        self._wait = sum(o[2] for o in obs)
        f = [x for q, a, w in obs for x in (q / 28, a / 28, w / 28 / 60)]
        return np.array(f + [float(i == self.phase) for i in range(4)], dtype=np.float32)

    def step(self, action, on_sim_step=None):
        steps = []
        if not self.fixed and action != self.phase:
            steps += [yellow(self.phase, action)] * YELLOW + [GREENS[action]] * (STEP - YELLOW)
            self.phase = action
        elif not self.fixed:
            steps += [GREENS[action]] * STEP
        else:
            steps = [None] * STEP
        for st in steps:
            if st is not None: traci.trafficlight.setRedYellowGreenState("t", st)
            traci.simulationStep(); self.t += 1
            if on_sim_step: on_sim_step(self.t)
        s = self.state()
        return s, -self._wait / 224.0, self.t >= self.end

def queued_total():
    return sum(traci.lane.getLastStepHaltingNumber(l) for l in LANES)

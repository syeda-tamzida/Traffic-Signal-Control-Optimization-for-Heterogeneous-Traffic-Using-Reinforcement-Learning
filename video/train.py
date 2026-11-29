import sys, time, numpy as np, env, json
from dqn import MLP
EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = np.random.default_rng(0)
E = env.Tigerpass(); s = E.reset(seed=0)
sizes = [len(s), 64, 64, 64, 4]
q, qt = MLP(sizes, rng), MLP(sizes, rng); qt.copy_from(q)
N = 20000; S = np.zeros((N, len(s)), np.float32); A = np.zeros(N, int); R = np.zeros(N, np.float32); S2 = np.zeros_like(S); D = np.zeros(N, np.float32)
ptr = size = steps = 0; log = []
steps_per_ep = 3600 // env.STEP; decay = 0.8 * EPISODES * steps_per_ep
for ep in range(EPISODES):
    s = E.reset(seed=ep); done = False; tot = 0
    while not done:
        eps = max(0.0, 1 - steps / decay)
        a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(q.forward(s[None])[0]))
        s2, r, done = E.step(a); tot += r
        S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr] = s, a, r, s2, done
        ptr = (ptr + 1) % N; size = min(size + 1, N); steps += 1; s = s2
        if size >= 500:
            idx = rng.integers(size, size=32)
            tgt = R[idx] + 0.99 * (1 - D[idx]) * qt.forward(S2[idx]).max(1)
            q.train(S[idx], A[idx], tgt)
        if steps % 500 == 0: qt.copy_from(q)
    log.append(dict(episode=ep, reward=round(tot, 1), eps=round(eps, 3))); print(log[-1], flush=True)
q.save("idqn_tigerpass.npz"); json.dump(dict(sizes=sizes, log=log), open("train_log.json", "w"))

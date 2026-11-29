"""Small DQN in NumPy with the IDQN settings from the paper's agent.yaml:
3 hidden layers x 64 units, Adam lr 1e-3, batch 32, gamma 0.99, buffer 20,000,
target update every 500 steps, epsilon 1 -> 0 over 80% of training."""
import numpy as np

class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]; self.k = 0
    def forward(self, x, keep=False):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1: x = np.maximum(x, 0)
            hs.append(x)
        return (x, hs) if keep else x
    def train(self, x, a, target, lr=1e-3):
        q, hs = self.forward(x, keep=True)
        err = q[np.arange(len(a)), a] - target
        g = np.zeros_like(q); g[np.arange(len(a)), a] = np.clip(err, -1, 1) / len(a)   # Huber loss
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i: g = (g @ self.W[i].T) * (hs[i] > 0)
        self.k += 1
        for j, (p, gp) in enumerate(zip(self.W + self.b, gW + gb)):
            self.m[j] = .9 * self.m[j] + .1 * gp; self.v[j] = .999 * self.v[j] + .001 * gp * gp
            p -= lr * (self.m[j] / (1 - .9 ** self.k)) / (np.sqrt(self.v[j] / (1 - .999 ** self.k)) + 1e-8)
    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]; self.b = [b.copy() for b in o.b]
    def save(self, path): np.savez(path, *self.W, *self.b)
    @classmethod
    def load(cls, path, sizes):
        z = np.load(path); n = len(sizes) - 1; m = cls(sizes, np.random.default_rng(0))
        m.W = [z[f"arr_{i}"] for i in range(n)]; m.b = [z[f"arr_{i+n}"] for i in range(n)]; return m

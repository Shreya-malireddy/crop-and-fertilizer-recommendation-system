"""
optimizers.py - Metaheuristic Swarm Algorithms Suite
=====================================================
Contains five search routines under the existing benchmark labels:
1. SSA   (SSA-inspired personal/global-best position update)
2. PPSO  (PSO with decaying inertia)
3. GWO   (GWO-inspired best/worst position update)
4. GA    (Genetic Algorithm) - Baseline Benchmark
5. PSO   (Particle Swarm Optimization) - Baseline Benchmark
"""

import os
import time
import numpy as np
from joblib import Parallel, delayed

VERBOSE = os.environ.get("OPT_VERBOSE", "1") == "1"  # set OPT_VERBOSE=0 to silence progress lines

def _evaluate(obj, X, n_jobs):
    if n_jobs == 1:
        return np.array([obj(x) for x in X], dtype=float)
    return np.array(Parallel(n_jobs=n_jobs)(delayed(obj)(x) for x in X), dtype=float)

class _Best:
    def __init__(self, total=None):
        self.x, self.f, self.hist = None, np.inf, []
        self.total, self.t0 = total, time.time()

    def update(self, X, f):
        i = int(np.argmin(f))
        if f[i] < self.f:
            self.f, self.x = float(f[i]), X[i].copy()
        self.hist.append(self.f)
        if VERBOSE and self.total:
            n, el = len(self.hist), time.time() - self.t0
            eta = el / n * (self.total - n)
            print(f"      round {n}/{self.total} | best validation error {self.f:.4f} | "
                  f"elapsed {el:.0f}s | ~{eta:.0f}s left", flush=True)

# --- SSA (Sparrow Search Algorithm) ---
def ssa_c1(t, max_iter, start=2.0):
    return start * (1.0 - t / max_iter)

def ssa_step(X, pbest, xbest, c1, c2, r1, r2):
    return X + c1 * r1 * (xbest - X) + c2 * r2 * (pbest - X)

def ssa(obj, dim, pop_size, max_iter, rng, n_jobs=1, c1_start=2.0):
    """Move candidates toward their personal and global best positions."""
    X = rng.random((pop_size, dim))
    f = _evaluate(obj, X, n_jobs)
    pbest, pf = X.copy(), f.copy()
    best = _Best(max_iter + 1)
    best.update(X, f)
    for t in range(max_iter):
        c1 = ssa_c1(t, max_iter, c1_start)
        c2 = c1_start - c1
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        X = np.clip(ssa_step(X, pbest, best.x, c1, c2, r1, r2), 0, 1)
        f = _evaluate(obj, X, n_jobs)
        imp = f < pf
        pbest[imp], pf[imp] = X[imp], f[imp]
        best.update(X, f)
    return best.x, best.f, best.hist

# --- GWO (Grey Wolf Optimizer) ---
def gwo_a(t, max_iter):
    return 2.0 * (1.0 - t / max_iter)

def gwo_step_paper(X, alpha, omega, A, B):
    return X + A * alpha - B * omega

def gwo(obj, dim, pop_size, max_iter, rng, n_jobs=1):
    """Update positions using the best and worst candidates in each round."""
    X = rng.random((pop_size, dim))
    f = _evaluate(obj, X, n_jobs)
    best = _Best(max_iter + 1)
    best.update(X, f)
    for t in range(max_iter):
        a = gwo_a(t, max_iter)
        order = np.argsort(f)
        alpha, omega = X[order[0]], X[order[-1]]
        A = 2.0 * a * rng.random(X.shape) - a
        B = 2.0 * rng.random(X.shape)
        X = np.clip(gwo_step_paper(X, alpha, omega, A, B), 0, 1)
        f = _evaluate(obj, X, n_jobs)
        best.update(X, f)
    return best.x, best.f, best.hist

# --- PPSO (Phasor Particle Swarm Optimization) ---
def ppso_w(t, max_iter, w_start=0.9, w_end=0.4):
    return w_start - (w_start - w_end) * t / max_iter

def ppso_velocity(V, X, pbest, gbest, w, c1, c2, r1, r2):
    return w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)

def ppso(obj, dim, pop_size, max_iter, rng, n_jobs=1, w_start=0.9, w_end=0.4, c1=1.5, c2=1.5, vmax=0.2):
    """Particle swarm optimization with linearly decaying inertia."""
    X = rng.random((pop_size, dim))
    V = np.zeros_like(X)
    f = _evaluate(obj, X, n_jobs)
    pbest, pf = X.copy(), f.copy()
    best = _Best(max_iter + 1)
    best.update(X, f)
    for t in range(max_iter):
        w = ppso_w(t, max_iter, w_start, w_end)
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = ppso_velocity(V, X, pbest, best.x, w, c1, c2, r1, r2)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, 0, 1)
        f = _evaluate(obj, X, n_jobs)
        imp = f < pf
        pbest[imp], pf[imp] = X[imp], f[imp]
        best.update(X, f)
    return best.x, best.f, best.hist

# --- Baseline Benchmark: PSO ---
def pso(obj, dim, pop_size, max_iter, rng, n_jobs=1, w=0.7, c1=1.5, c2=1.5, vmax=0.2):
    """Standard Particle Swarm Optimization benchmark."""
    X = rng.random((pop_size, dim))
    V = np.zeros_like(X)
    f = _evaluate(obj, X, n_jobs)
    pbest, pf = X.copy(), f.copy()
    best = _Best(max_iter + 1)
    best.update(X, f)
    for _ in range(max_iter):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (pbest - X) + c2 * r2 * (best.x - X), -vmax, vmax)
        X = np.clip(X + V, 0, 1)
        f = _evaluate(obj, X, n_jobs)
        imp = f < pf
        pbest[imp], pf[imp] = X[imp], f[imp]
        best.update(X, f)
    return best.x, best.f, best.hist

# --- Baseline Benchmark: GA ---
def ga(obj, dim, pop_size, max_iter, rng, n_jobs=1, pc=0.8, pm=0.1, sigma=0.1, k=3):
    """Genetic Algorithm tournament selection & crossover benchmark."""
    X = rng.random((pop_size, dim))
    f = _evaluate(obj, X, n_jobs)
    best = _Best(max_iter + 1)
    best.update(X, f)
    for _ in range(max_iter):
        idx = rng.integers(0, pop_size, (pop_size, k))
        parents = X[idx[np.arange(pop_size), np.argmin(f[idx], axis=1)]]
        child = parents.copy()
        for i in range(0, pop_size - 1, 2):
            if rng.random() < pc:
                m = rng.random(dim) < 0.5
                child[i, m], child[i + 1, m] = parents[i + 1, m], parents[i, m]
        mut = rng.random(child.shape) < pm
        child = np.clip(child + mut * rng.normal(0, sigma, child.shape), 0, 1)
        child[0] = best.x  # Elitism
        X = child
        f = _evaluate(obj, X, n_jobs)
        best.update(X, f)
    return best.x, best.f, best.hist

OPTIMIZERS = {
    "SSA": ssa,
    "PPSO": ppso,
    "GWO": gwo,
    "PSO": pso,
    "GA": ga
}

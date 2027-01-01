import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import random
import numpy as np
#import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple

import matplotlib
matplotlib.use('TkAgg')

# Hypers
N = 1000
NX, NY, NZ = 400, 400, 400

# Parameters
step_num = 0
# steps need system to reach equlibrium state
EQU_STEPS = 500000
STEPS     = EQU_STEPS + 500000
STATS_STRIDE = 10  # писать статистику каждый 10-й такт: память ÷10, равномерное покрытие окна
detailed_steps = set(range(100)) | set(range(EQU_STEPS, EQU_STEPS + 50))

# Data for further analysis
data = []

class Particles:
    def __init__(self, N: int, radius: float, dt: float, m: List[float],
                 container_size: Tuple[float, float, float] = (400, 400, 400),
                 GRAVITY: np.ndarray = np.array([0, 0, -0.5]),
                 GRID_SIZE: int=5, COLLISION_PROBABILITY: float = 1.0):
        self.COLLISION_PROBABILITY = COLLISION_PROBABILITY
        self.GRID_SIZE = GRID_SIZE
        self.NX, self.NY, self.NZ = container_size
        self.GRAVITY = GRAVITY
        self.x = np.random.uniform(low=(0.1*self.NX, 0.1*self.NY, 0.1*self.NZ),
                                   high=(0.9*self.NX, 0.9*self.NY, 0.4*self.NZ), size=(N, 3))
        self.v = 2.14*np.random.randn(N, 3)
        self.m = np.random.choice(m, size=(N, 1))
        self.color = [('r' if i == 1.0 else 'b') for i in self.m]
        self.radius = radius
        self.dt = dt
        self.E0 = self.get_system_full_energy()
        self.collided = np.zeros(N, dtype=bool)
        self.N = N

    def get_system_potential_energy(self) -> float:
        return -(self.x * self.m * self.GRAVITY).sum()

    def get_system_kinetic_energy(self) -> float:
        return np.sum(self.m*(self.v ** 2)/2)

    def get_system_full_energy(self):
        return self.get_system_potential_energy() + self.get_system_kinetic_energy()

    @staticmethod
    def _bounce_1d(p, v, a, length, dt):
        """Точный упругий отскок от стенок 0 и length за шаг dt."""
        p = np.asarray(p, dtype=np.float64).copy()
        v = np.asarray(v, dtype=np.float64).copy()
        rem = np.full_like(p, float(dt))
        for _ in range(4):
            active = rem > 1e-7
            m0 = active & (p <= 0.0) & (v < 0.0)
            p[m0] = 0.0
            v[m0] = -v[m0]
            mL = active & (p >= length) & (v > 0.0)
            p[mL] = length
            v[mL] = -v[mL]

            t_hit = np.full_like(p, np.inf)
            wall_hit = np.zeros_like(p)
            if abs(a) < 1e-7:
                nz = np.abs(v) > 1e-9
                with np.errstate(divide='ignore', invalid='ignore'):
                    t0 = np.where(nz & (v < 0.0), (0.0 - p) / v, np.inf)
                    tL = np.where(nz & (v > 0.0), (length - p) / v, np.inf)
                for t, wall in ((t0, 0.0), (tL, length)):
                    ok = active & (t > 0.0) & (t <= rem) & (t < t_hit)
                    t_hit = np.where(ok, t, t_hit)
                    wall_hit = np.where(ok, wall, wall_hit)
            else:
                for wall, positive in ((0.0, False), (length, True)):
                    D = v * v - 2.0 * a * (p - wall)
                    valid = active & (D >= 0.0)
                    sq = np.sqrt(np.maximum(D, 0.0))
                    for sgn in (-1.0, 1.0):
                        t = (-v + sgn * sq) / a
                        v_at = v + a * t
                        dir_ok = (v_at > 0.0) if positive else (v_at < 0.0)
                        ok = valid & dir_ok & (t > 0.0) & (t <= rem) & (t < t_hit)
                        t_hit = np.where(ok, t, t_hit)
                        wall_hit = np.where(ok, wall, wall_hit)

            hit = active & np.isfinite(t_hit)
            step = np.where(hit, t_hit, np.where(active, rem, 0.0))
            p = p + v * step + 0.5 * a * step * step
            p = np.where(hit, wall_hit, p)
            v = v + a * step
            v = np.where(hit, -v, v)
            rem = np.where(hit, rem - step, 0.0)
            if not np.any(rem > 1e-7):
                break
            rem = np.where(rem > 1e-7, rem, 0.0)
        p = p + v * rem + 0.5 * a * rem * rem
        v = v + a * rem
        return np.clip(p, 0.0, length), v

    def step(self) -> None:
        for ax, L in enumerate((self.NX, self.NY, self.NZ)):
            self.x[:, ax], self.v[:, ax] = self._bounce_1d(
                self.x[:, ax], self.v[:, ax], self.GRAVITY[ax], L, self.dt
            )

    def find_collided_pairs(self) -> np.ndarray:
        if self.N == 0:
            return np.empty((0, 2), dtype=int)

        ix = np.clip((self.x[:, 0] // self.GRID_SIZE).astype(int), 0,
                     int(self.NX // self.GRID_SIZE) + 2)
        iy = np.clip((self.x[:, 1] // self.GRID_SIZE).astype(int), 0,
                     int(self.NY // self.GRID_SIZE) + 2)
        iz = np.clip((self.x[:, 2] // self.GRID_SIZE).astype(int), 0,
                     int(self.NZ // self.GRID_SIZE) + 2)
        nx = int(self.NX // self.GRID_SIZE) + 3
        ny = int(self.NY // self.GRID_SIZE) + 3
        addr = ix + nx * (iy + ny * iz)

        # Random permutation of particles inside each sector without Python loops:
        # sort by (sector address, i.i.d. uniform random key).
        rkey = np.random.random(self.N)
        order = np.lexsort((rkey, addr))
        ks = addr[order]

        # Local rank of each particle inside its own sector (0, 1, ..., k-1).
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        sizes = np.diff(np.r_[starts, self.N])
        local_rank = np.arange(self.N) - np.repeat(starts, sizes)

        # Disjoint random pairs (0,1), (2,3), ... strictly inside each sector:
        # a particle belongs to at most one candidate pair per tick.
        first = np.flatnonzero(local_rank % 2 == 0)
        first = first[first + 1 < self.N]
        first = first[ks[first + 1] == ks[first]]
        a, b = order[first], order[first + 1]

        # Only a fraction P_coll of pairs exchange momentum; masking whole pairs
        # never creates shared particles between pairs.
        keep = np.random.random(len(a)) < self.COLLISION_PROBABILITY
        if np.any(keep):
            ij = np.stack([a[keep], b[keep]], axis=1).astype(int)
        else:
            ij = np.empty((0, 2), dtype=int)

        # check that each pair have right address and no particle repeats
        assert (addr[ij[:, 0]] == addr[ij[:, 1]]).all(), 'Some pair has inconsistent address'
        assert (np.bincount(ij.ravel(), minlength=self.N) <= 1).all(), 'Particle in more than one pair'

        E1 = self.get_system_full_energy()

        assert (max(self.E0, E1) / min(self.E0, E1)) < 1.001, 'Energy difference is too huge'

        return ij

    def process_collisions(self, ij: np.ndarray):
        x1 = self.x[ij[:, 0]]
        x2 = self.x[ij[:, 1]]
        v1 = np.copy(self.v[ij[:, 0]])
        v2 = np.copy(self.v[ij[:, 1]])
        m1 = self.m[ij[:, 0]]
        m2 = self.m[ij[:, 1]]
        n = (x2 - x1)/np.linalg.norm(x2 - x1, keepdims=True, axis=1)
        self.v[ij[:, 0]] = v1 - 2*(m2/(m1 + m2))*np.sum((v1 - v2)*n, keepdims=True, axis=1)*n
        self.v[ij[:, 1]] = v2 - 2*(m1/(m1 + m2))*np.sum((v2 - v1)*n, keepdims=True, axis=1)*n

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_aspect('equal')

# Scatter plot initialization
gas = Particles(N, 2, 1.0, m=[1.0, 1.31])
scatter = ax.scatter(gas.x[:, 0], gas.x[:, 1], gas.x[:, 2], s=1.0, c=gas.color)

# Update function to append new random points and redraw scatter plot
def update(frame):
    global scatter, gas, step_num, anim
    ax.clear()
    scatter = ax.scatter(gas.x[:, 0], gas.x[:, 1], gas.x[:, 2], s=1.0, c=gas.color)
    ax.set_xlim(0, NX)
    ax.set_ylim(0, NY)
    ax.set_zlim(0, NZ)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_aspect('equal')
    fig.canvas.manager.set_window_title(f'Step num: {step_num}')

    for i in range(1000 - 999*int(step_num in detailed_steps)):
        gas.step()
        gas.collided[:] = False
        collided_pairs = gas.find_collided_pairs()
        gas.process_collisions(collided_pairs)
        gas.collided[collided_pairs[:, 0]] = True
        gas.collided[collided_pairs[:, 1]] = True

        # set some data for analysis
        if step_num > EQU_STEPS and step_num % STATS_STRIDE == 0:
            data.append(np.stack([gas.x[:, 2], np.sum(gas.m*(gas.v ** 2) / 2, axis=1), gas.collided], axis=1).astype(np.float32))

        step_num += 1

    if step_num > STEPS:
        anim.event_source.stop()
        plt.close(fig)

# 60 fps
anim = FuncAnimation(fig, update, interval=1000/60, cache_frame_data=False)
plt.show()

data = np.concatenate(data, axis=0)

h   = data[:, 0]
E_k = data[:, 1]
cld = data[:, 2]

H_min = np.quantile(h, q=0.05)
H_max = np.quantile(h, q=0.95)
Levels = np.linspace(start=H_min, stop=H_max, num=5)
H_refs = 0.5 * (Levels[:-1] + Levels[1:])
E_k_refs = []
for i in range(len(Levels)-1):
    E_k_refs.append(E_k[np.logical_and(h > Levels[i], h < Levels[i+1])].mean())

plt.scatter(h[cld == 0], E_k[cld == 0], s=1.0)
plt.scatter(h[cld > 0], E_k[cld > 0], s=3.0, c='green')
plt.plot(H_refs, E_k_refs, color='red')
plt.scatter(H_refs, E_k_refs, c='red', s=3.0)
plt.xlabel("Height")
plt.ylabel("Kinetic energy/Temperature")
plt.show()
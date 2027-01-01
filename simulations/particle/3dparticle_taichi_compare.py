"""Быстрый Taichi-аналог `3dparticle.py` с тем же протоколом и графиками.

Настройки, порядок тактов, окна усреднения и оба графика полностью повторяют
`3dparticle.py`: N=1000, коробка 400^3, EQU_STEPS=60000,
STEPS=EQU_STEPS+80000, STATS_STRIDE=10 (статистика каждый 10-й такт),
1000 тактов на кадр (1 в детальных окнах), 3D-анимация и итоговый scatter
`E_k(h)` с осреднением по пяти высотным слоям.

Чтобы GPU действительно ускорял при N=1000, такты выполняются блоками
по 100 в одном Taichi compute graph: `collided` и буфер записей
`(z, E_k, collided)` живут на устройстве, на хост выгружаются только
каждый 10-й снимок и координаты кадра для 3D-scatter.

Запуск:
    python simulations/particle/3dparticle_taichi_compare.py
    python simulations/particle/3dparticle_taichi_compare.py --bench --steps 10000
    python simulations/particle/3dparticle_taichi_compare.py --slow --bench --steps 300

Ограничения: поля Taichi float32 (в `3dparticle.py` — float64), разбиение пар
через `ti.random()`, поэтому траектории не побитово совпадают при одном seed;
распределение пар, инварианты и протокол измерений те же. Режим `--slow`
повторяет потактовый путь `3dparticle.py` со всеми assert-проверками.
"""

import argparse
import time
from typing import List, Tuple

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (нужен для проекции 3d)
import numpy as np
import taichi as ti


# ── Гиперпараметры и протокол (дословно из 3dparticle.py) ──

N = 1000
NX, NY, NZ = 400, 400, 400

step_num = 0
# steps need system to reach equlibrium state
EQU_STEPS = 500000
STEPS = EQU_STEPS + 200000
STATS_STRIDE = 2  # писать статистику каждый 10-й такт
SUBSTEPS_PER_FRAME = 1000
detailed_steps = set(range(100)) | set(range(EQU_STEPS, EQU_STEPS + 50))

# Data for further analysis
data = []

try:
    ti.init(arch=ti.metal, log_level='warn')
except Exception as exc:
    print(f'[Taichi-compare] ⚠️ Metal недоступен ({exc}), переход на CPU')
    ti.init(arch=ti.cpu, log_level='warn')


# ── Ядра Taichi: та же физика, что в 3dparticle.py / 3dparticle_taichi.py ──

@ti.func
def _wall_hit_time(pos, vel, aq, rem, wall: ti.f32, positive: ti.i32,
                   t_hit, hit, wall_hit):
    """Ближайшее время касания заданной стенки за остаток шага rem."""
    d = vel * vel - 2.0 * aq * (pos - wall)
    if d >= 0.0:
        sq = ti.sqrt(d)
        for sgn in ti.static([-1.0, 1.0]):
            t = (-vel + sgn * sq) / aq
            v_at = vel + aq * t
            dir_ok = (v_at > 0.0) if positive == 1 else (v_at < 0.0)
            if dir_ok and t > 0.0 and t <= rem and t < t_hit:
                t_hit = t
                hit = 1
                wall_hit = wall
    return t_hit, hit, wall_hit


@ti.func
def _bounce_1d(p, v: ti.f32, a: ti.f32, length: ti.f32, dt: ti.f32):
    """Точный упругий отскок от стенок 0 и length за шаг dt."""
    pos = p
    vel = v
    rem = dt
    for _ in range(4):
        if rem > 1e-7:
            if pos <= 0.0 and vel < 0.0:
                pos = 0.0
                vel = -vel
            if pos >= length and vel > 0.0:
                pos = length
                vel = -vel

            t_hit = rem + 1.0
            hit = 0
            wall_hit = 0.0
            aq = ti.select(ti.abs(a) < 1e-7, 1.0, a)
            if ti.abs(a) < 1e-7:
                if ti.abs(vel) > 1e-9:
                    t = (0.0 - pos) / vel
                    if t > 0.0 and t <= rem:
                        t_hit = t
                        hit = 1
                        wall_hit = 0.0
                    t = (length - pos) / vel
                    if t > 0.0 and t <= rem and t < t_hit:
                        t_hit = t
                        hit = 1
                        wall_hit = length
            else:
                t_hit, hit, wall_hit = _wall_hit_time(
                    pos, vel, aq, rem, 0.0, 0, t_hit, hit, wall_hit)
                t_hit, hit, wall_hit = _wall_hit_time(
                    pos, vel, aq, rem, length, 1, t_hit, hit, wall_hit)

            if hit == 1:
                pos = wall_hit
                vel = -(vel + a * t_hit)
                rem = rem - t_hit
            else:
                pos = pos + vel * rem + 0.5 * a * rem * rem
                vel = vel + a * rem
                rem = 0.0
    if rem > 1e-7:
        pos = pos + vel * rem + 0.5 * a * rem * rem
        vel = vel + a * rem
    pos = ti.max(0.0, ti.min(length, pos))
    return pos, vel


@ti.func
def _move_body(x, v, gx: ti.f32, gy: ti.f32, gz: ti.f32, dt: ti.f32,
               lx: ti.f32, ly: ti.f32, lz: ti.f32):
    for i in x:
        px, vx = _bounce_1d(x[i].x, v[i].x, gx, lx, dt)
        py, vy = _bounce_1d(x[i].y, v[i].y, gy, ly, dt)
        pz, vz = _bounce_1d(x[i].z, v[i].z, gz, lz, dt)
        x[i] = ti.Vector([px, py, pz])
        v[i] = ti.Vector([vx, vy, vz])


@ti.func
def _prepare_body(cell_cnt, active, ctrl, n_pairs):
    nt = ctrl[0]
    for k in range(nt):
        cell_cnt[active[k]] = 0
    ctrl[0] = 0
    n_pairs[0] = 0


@ti.func
def _bin_body(x, cell_cnt, members, active, ctrl, overflow, a: ti.f32,
              nx: ti.i32, ny: ti.i32, nz: ti.i32, c_max: ti.i32):
    for i in x:
        cx = ti.max(0, ti.min(nx - 1, ti.cast(ti.floor(x[i].x / a), ti.i32)))
        cy = ti.max(0, ti.min(ny - 1, ti.cast(ti.floor(x[i].y / a), ti.i32)))
        cz = ti.max(0, ti.min(nz - 1, ti.cast(ti.floor(x[i].z / a), ti.i32)))
        c = cx + nx * (cy + ny * cz)
        slot = ti.atomic_add(cell_cnt[c], 1)
        if slot == 0:
            active[ti.atomic_add(ctrl[0], 1)] = c
        if slot < c_max:
            members[c * c_max + slot] = i
        else:
            ti.atomic_add(overflow[0], 1)


@ti.func
def _pairs_body(cell_cnt, members, active, ctrl, pair_a, pair_b, n_pairs,
                c_max: ti.i32, p_coll: ti.f32):
    nt = ctrl[0]
    for k in range(nt):
        c = active[k]
        kk = ti.min(cell_cnt[c], c_max)
        base = c * c_max
        for ii in range(kk - 1):
            s = kk - 2 - ii
            r = ti.cast(ti.floor(ti.random() * ti.cast(s + 1, ti.f32)), ti.i32)
            r = ti.max(0, ti.min(s, r))
            tmp = members[base + s]
            members[base + s] = members[base + r]
            members[base + r] = tmp
        for jj in range(kk // 2):
            p = 2 * jj
            if ti.random() < p_coll:
                idx = ti.atomic_add(n_pairs[0], 1)
                pair_a[idx] = members[base + p]
                pair_b[idx] = members[base + p + 1]


@ti.func
def _collide_body(x, v, m, pair_a, pair_b, n_pairs, collided):
    """Упругий удар+pометка collided: пары непересекающиеся, записи без гонок."""
    npairs = n_pairs[0]
    for p in range(npairs):
        i = pair_a[p]
        j = pair_b[p]
        collided[i] = 1
        collided[j] = 1
        diff = x[j] - x[i]
        dist = diff.norm()
        if dist > 1e-12:
            n = diff / dist
            m1 = m[i]
            m2 = m[j]
            proj = (v[i] - v[j]).dot(n)
            v[i] = v[i] - (2.0 * m2 / (m1 + m2)) * proj * n
            v[j] = v[j] + (2.0 * m1 / (m1 + m2)) * proj * n


@ti.kernel
def k_move(x: ti.template(), v: ti.template(), gx: ti.f32, gy: ti.f32, gz: ti.f32,
           dt: ti.f32, lx: ti.f32, ly: ti.f32, lz: ti.f32):
    _move_body(x, v, gx, gy, gz, dt, lx, ly, lz)


@ti.kernel
def k_prepare(cell_cnt: ti.template(), active: ti.template(), ctrl: ti.template(),
              n_pairs: ti.template()):
    _prepare_body(cell_cnt, active, ctrl, n_pairs)


@ti.kernel
def k_bin(x: ti.template(), cell_cnt: ti.template(), members: ti.template(),
          active: ti.template(), ctrl: ti.template(), overflow: ti.template(),
          a: ti.f32, nx: ti.i32, ny: ti.i32, nz: ti.i32, c_max: ti.i32):
    _bin_body(x, cell_cnt, members, active, ctrl, overflow, a, nx, ny, nz, c_max)


@ti.kernel
def k_pairs(cell_cnt: ti.template(), members: ti.template(), active: ti.template(),
            ctrl: ti.template(), pair_a: ti.template(), pair_b: ti.template(),
            n_pairs: ti.template(), c_max: ti.i32, p_coll: ti.f32):
    _pairs_body(cell_cnt, members, active, ctrl, pair_a, pair_b, n_pairs, c_max, p_coll)


@ti.kernel
def k_collide(x: ti.template(), v: ti.template(), m: ti.template(),
              pair_a: ti.template(), pair_b: ti.template(), n_pairs: ti.template(),
              collided: ti.template()):
    _collide_body(x, v, m, pair_a, pair_b, n_pairs, collided)


@ti.kernel
def k_clear_collided(collided: ti.template()):
    for i in collided:
        collided[i] = 0


@ti.kernel
def k_record(frame_buf: ti.template(), slot: ti.i32,
             x: ti.template(), v: ti.template(), m: ti.template(),
             collided: ti.template()):
    for i in x:
        frame_buf[slot, i, 0] = x[i].z
        frame_buf[slot, i, 1] = 0.5 * m[i] * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z)
        frame_buf[slot, i, 2] = collided[i]


# ── Класс Particles: интерфейс 3dparticle.py + быстрый кадр на CGraph ──

# Один compute graph считает BLOCK_SUBSTEPS тактов и пишет до
# BLOCK_SUBSTEPS // STATS_STRIDE снимков в компактный буфер на устройстве.
BLOCK_SUBSTEPS = 100
MAX_SUBSTEPS_PER_FRAME = SUBSTEPS_PER_FRAME
MAX_RECORDS_PER_BLOCK = BLOCK_SUBSTEPS // STATS_STRIDE


class Particles:
    """Drop-in замена `Particles` из `3dparticle.py` на ядрах Taichi."""

    def __init__(self, N: int, radius: float, dt: float, m: List[float],
                 container_size: Tuple[float, float, float] = (400, 400, 400),
                 GRAVITY: np.ndarray = np.array([0, 0, -0.5]),
                 GRID_SIZE: float = 5, COLLISION_PROBABILITY: float = 1.0,
                 c_max_budget_mb: int = 256):
        self.COLLISION_PROBABILITY = COLLISION_PROBABILITY
        self.GRID_SIZE = float(GRID_SIZE)
        self.NX, self.NY, self.NZ = container_size
        self.GRAVITY = GRAVITY
        self.N = N
        self.radius = radius
        self.dt = dt

        self.nx = int(self.NX // self.GRID_SIZE) + 3
        self.ny = int(self.NY // self.GRID_SIZE) + 3
        self.nz = int(self.NZ // self.GRID_SIZE) + 3
        self.n_cells = self.nx * self.ny * self.nz
        budget_ints = int(c_max_budget_mb * 1024 * 1024 // 4)
        self.c_max = int(max(4, min(64, budget_ints // max(self.n_cells, 1))))

        self._x = ti.Vector.field(3, ti.f32, N)
        self._v = ti.Vector.field(3, ti.f32, N)
        self._m = ti.field(ti.f32, N)
        self.cell_cnt = ti.field(ti.i32, self.n_cells)
        self.members = ti.field(ti.i32, self.n_cells * self.c_max)
        self.active = ti.field(ti.i32, N)
        self.ctrl = ti.field(ti.i32, 1)
        self.pair_a = ti.field(ti.i32, N)
        self.pair_b = ti.field(ti.i32, N)
        self.n_pairs = ti.field(ti.i32, 1)
        self.overflow = ti.field(ti.i32, 1)
        self.collided_dev = ti.field(ti.i32, N)
        self.frame_buf = ti.field(ti.f32, shape=(MAX_RECORDS_PER_BLOCK, N, 3))

        # Порядок вызовов np.random совпадает с 3dparticle.py: при одном
        # np.random.seed начальное облако, скорости и массы идентичны.
        x0 = np.random.uniform(low=(0.1 * self.NX, 0.1 * self.NY, 0.1 * self.NZ),
                               high=(0.9 * self.NX, 0.9 * self.NY, 0.4 * self.NZ),
                               size=(N, 3))
        v0 = 2.14 * np.random.randn(N, 3)
        m0 = np.random.choice(m, size=(N, 1))
        self._x.from_numpy(x0.astype(np.float32))
        self._v.from_numpy(v0.astype(np.float32))
        self._m.from_numpy(m0.reshape(-1).astype(np.float32))

        self.color = [('r' if i == 1.0 else 'b') for i in m0]
        self.collided = np.zeros(N, dtype=bool)
        self._pair_a_buf = np.zeros(N, dtype=np.int32)
        self._pair_b_buf = np.zeros(N, dtype=np.int32)
        self._x_np = None
        self._v_np = None
        self._m_np = None
        self._state_tick = -1
        self._tick = 0
        self._graph_cache = {}
        self.E0 = self.get_system_full_energy()

    def _sync_state(self) -> None:
        """Ленивая выгрузка x/v/m на хост в формате NumPy-версии."""
        if self._state_tick == self._tick:
            return
        self._x_np = self._x.to_numpy().astype(np.float64)
        self._v_np = self._v.to_numpy().astype(np.float64)
        self._m_np = self._m.to_numpy().astype(np.float64)[:, None]
        self._state_tick = self._tick

    @property
    def x(self) -> np.ndarray:
        self._sync_state()
        return self._x_np

    @property
    def v(self) -> np.ndarray:
        self._sync_state()
        return self._v_np

    @property
    def m(self) -> np.ndarray:
        self._sync_state()
        return self._m_np

    def get_system_potential_energy(self) -> float:
        return -(self.x * self.m * self.GRAVITY).sum()

    def get_system_kinetic_energy(self) -> float:
        return np.sum(self.m * (self.v ** 2) / 2)

    def get_system_full_energy(self):
        return self.get_system_potential_energy() + self.get_system_kinetic_energy()

    def _move_args(self) -> Tuple[float, ...]:
        return (float(self.GRAVITY[0]), float(self.GRAVITY[1]), float(self.GRAVITY[2]),
                self.dt, float(self.NX), float(self.NY), float(self.NZ))

    # ── Потактовый путь (режим --slow): дословный интерфейс 3dparticle.py ──

    def step(self) -> None:
        k_move(self._x, self._v, *self._move_args())
        self._tick += 1

    def find_collided_pairs(self) -> np.ndarray:
        if self.N == 0:
            return np.empty((0, 2), dtype=int)
        k_prepare(self.cell_cnt, self.active, self.ctrl, self.n_pairs)
        k_bin(self._x, self.cell_cnt, self.members, self.active, self.ctrl,
              self.overflow, self.GRID_SIZE, self.nx, self.ny, self.nz, self.c_max)
        k_pairs(self.cell_cnt, self.members, self.active, self.ctrl,
                self.pair_a, self.pair_b, self.n_pairs, self.c_max,
                self.COLLISION_PROBABILITY)
        k_clear_collided(self.collided_dev)

        n = int(self.n_pairs.to_numpy()[0])
        if n == 0:
            ij = np.empty((0, 2), dtype=int)
        else:
            ij = np.stack([self.pair_a.to_numpy()[:n], self.pair_b.to_numpy()[:n]],
                          axis=1).astype(int)

        # Те же проверки, что в find_collided_pairs из 3dparticle.py
        if len(ij):
            addr = (self.x // self.GRID_SIZE).astype(int)
            assert (addr[ij[:, 0]] == addr[ij[:, 1]]).all(), 'Some pair has inconsistent address'
            assert (np.bincount(ij.ravel(), minlength=self.N) <= 1).all(), 'Particle in more than one pair'
        E1 = self.get_system_full_energy()
        assert (max(self.E0, E1) / min(self.E0, E1)) < 1.001, 'Energy difference is too huge'
        return ij

    def process_collisions(self, ij: np.ndarray) -> None:
        if len(ij) == 0:
            return
        n = len(ij)
        assert n <= self.N, 'Too many pairs in one tick'
        self._pair_a_buf[:n] = ij[:, 0]
        self._pair_b_buf[:n] = ij[:, 1]
        self.pair_a.from_numpy(self._pair_a_buf)
        self.pair_b.from_numpy(self._pair_b_buf)
        self.n_pairs.from_numpy(np.array([n], dtype=np.int32))
        k_collide(self._x, self._v, self._m, self.pair_a, self.pair_b,
                  self.n_pairs, self.collided_dev)
        self._tick += 1

    # ── Быстрый путь: блок тактов = один compute graph ──

    def _tick_on_device(self) -> None:
        """Один такт на устройстве без копирования на хост."""
        k_clear_collided(self.collided_dev)
        k_move(self._x, self._v, *self._move_args())
        k_prepare(self.cell_cnt, self.active, self.ctrl, self.n_pairs)
        k_bin(self._x, self.cell_cnt, self.members, self.active, self.ctrl,
              self.overflow, self.GRID_SIZE, self.nx, self.ny, self.nz, self.c_max)
        k_pairs(self.cell_cnt, self.members, self.active, self.ctrl,
                self.pair_a, self.pair_b, self.n_pairs, self.c_max,
                self.COLLISION_PROBABILITY)
        k_collide(self._x, self._v, self._m, self.pair_a, self.pair_b,
                  self.n_pairs, self.collided_dev)

    def _build_block_graph(self, phase: int, record: bool):
        x, v, m = self._x, self._v, self._m
        cell_cnt, members, active = self.cell_cnt, self.members, self.active
        ctrl, pair_a, pair_b, n_pairs = self.ctrl, self.pair_a, self.pair_b, self.n_pairs
        overflow, collided, frame_buf = self.overflow, self.collided_dev, self.frame_buf
        gx, gy, gz, dt, lx, ly, lz = self._move_args()
        a, nx, ny, nz, c_max = self.GRID_SIZE, self.nx, self.ny, self.nz, self.c_max
        p_coll = self.COLLISION_PROBABILITY

        @ti.kernel
        def g_move():
            _move_body(x, v, gx, gy, gz, dt, lx, ly, lz)

        @ti.kernel
        def g_prepare():
            _prepare_body(cell_cnt, active, ctrl, n_pairs)

        @ti.kernel
        def g_bin():
            _bin_body(x, cell_cnt, members, active, ctrl, overflow, a, nx, ny, nz, c_max)

        @ti.kernel
        def g_pairs():
            _pairs_body(cell_cnt, members, active, ctrl, pair_a, pair_b, n_pairs, c_max, p_coll)

        @ti.kernel
        def g_collide():
            _collide_body(x, v, m, pair_a, pair_b, n_pairs, collided)

        @ti.kernel
        def g_clear():
            for i in collided:
                collided[i] = 0

        def make_rec(slot: int):
            @ti.kernel
            def g_rec():
                for i in x:
                    frame_buf[slot, i, 0] = x[i].z
                    frame_buf[slot, i, 1] = 0.5 * m[i] * (
                        v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z)
                    frame_buf[slot, i, 2] = collided[i]
            return g_rec

        rec_kernels = [make_rec(slot) for slot in range(MAX_RECORDS_PER_BLOCK)] if record else []
        gb = ti.graph.GraphBuilder()
        rec_idx = 0
        for k in range(BLOCK_SUBSTEPS):
            gb.dispatch(g_clear)
            gb.dispatch(g_move)
            gb.dispatch(g_prepare)
            gb.dispatch(g_bin)
            gb.dispatch(g_pairs)
            gb.dispatch(g_collide)
            if record and (phase + k) % STATS_STRIDE == 0:
                gb.dispatch(rec_kernels[rec_idx])
                rec_idx += 1
        return gb.compile()

    def run_frame(self, n_sub: int, start_step: int, record: bool = True) -> List[np.ndarray]:
        """Выполнить n_sub тактов начиная с start_step; вернуть снимки `data`.

        Условие записи дословно повторяет `3dparticle.py`:
        `step_num > EQU_STEPS and step_num % STATS_STRIDE == 0`.
        """
        assert 0 <= n_sub <= MAX_SUBSTEPS_PER_FRAME
        self._tick += n_sub
        out = []
        s = start_step
        end = start_step + n_sub
        while s < end:
            take = min(BLOCK_SUBSTEPS, end - s)
            rec_set = [k for k in range(take)
                       if record and s + k > EQU_STEPS and (s + k) % STATS_STRIDE == 0]
            use_graph = (take == BLOCK_SUBSTEPS
                         and len(rec_set) in (0, MAX_RECORDS_PER_BLOCK)
                         and not self._graph_cache.get('disabled'))
            if use_graph:
                key = (s % STATS_STRIDE, bool(rec_set))
                if key not in self._graph_cache:
                    try:
                        self._graph_cache[key] = self._build_block_graph(key[0], key[1])
                    except Exception as exc:
                        print(f'[Taichi-compare] ⚠️ CGraph недоступен ({exc}), fallback на цикл ядер')
                        self._graph_cache['disabled'] = True
                if not self._graph_cache.get('disabled'):
                    self._graph_cache[key].run({})
                    if rec_set:
                        ti.sync()
                        out.extend([blk.copy() for blk in self.frame_buf.to_numpy()])
                    s += take
                    continue
            idx = 0
            for k in range(take):
                self._tick_on_device()
                if k in rec_set:
                    k_record(self.frame_buf, idx, self._x, self._v, self._m, self.collided_dev)
                    ti.sync()
                    out.append(self.frame_buf.to_numpy()[idx].copy())
                    idx += 1
            s += take
        return out

def run_bench(steps: int, equ_steps: int, slow: bool) -> None:
    """Тот же цикл тактов без GUI — для замера скорости и дрейфа энергии."""
    np.random.seed(0)
    gas = Particles(N, 2, 1.0, m=[1.0, 1.31])
    if slow:
        t0 = time.perf_counter()
        for s in range(steps):
            gas.step()
            gas.collided[:] = False
            collided_pairs = gas.find_collided_pairs()
            gas.process_collisions(collided_pairs)
            gas.collided[collided_pairs[:, 0]] = True
            gas.collided[collided_pairs[:, 1]] = True
        elapsed = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        done = 0
        while done < steps:
            n_sub = min(BLOCK_SUBSTEPS, steps - done)
            gas.run_frame(n_sub, done, record=False)  # запись data не требуется
            done += n_sub
        ti.sync()
        elapsed = time.perf_counter() - t0
    drift = abs(gas.get_system_full_energy() - gas.E0) / abs(gas.E0)
    mode = 'потактовый' if slow else 'CGraph'
    print(f'[Taichi-compare] ✅ {mode}: {steps} тактов за {elapsed:.2f} c '
          f'({elapsed / max(steps, 1) * 1000:.3f} мс/такт), '
          f'дрейф энергии {drift:.3e}, overflow {int(gas.overflow.to_numpy()[0])}')


# ── Анимация и графики (как в 3dparticle.py) ──

def main() -> None:
    parser = argparse.ArgumentParser(description='Taichi-версия 3dparticle.py с теми же графиками')
    parser.add_argument('--bench', action='store_true', help='прогнать цикл тактов без GUI')
    parser.add_argument('--slow', action='store_true', help='потактовый путь со всеми assert-проверками')
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--equ-steps', type=int, default=EQU_STEPS)
    args = parser.parse_args()

    if args.bench:
        run_bench(args.steps, args.equ_steps, args.slow)
        return

    global scatter, gas, step_num, anim, data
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

        n_sub = SUBSTEPS_PER_FRAME - (SUBSTEPS_PER_FRAME - 1) * int(step_num in detailed_steps)
        if args.slow:
            for i in range(n_sub):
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
        else:
            data.extend(gas.run_frame(n_sub, step_num))
            step_num += n_sub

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
    for i in range(len(Levels) - 1):
        E_k_refs.append(E_k[np.logical_and(h > Levels[i], h < Levels[i + 1])].mean())

    plt.scatter(h[cld == 0], E_k[cld == 0], s=1.0)
    plt.scatter(h[cld > 0], E_k[cld > 0], s=3.0, c='green')
    plt.plot(H_refs, E_k_refs, color='red')
    plt.scatter(H_refs, E_k_refs, c='red', s=3.0)
    plt.xlabel("Height")
    plt.ylabel("Kinetic energy/Temperature")
    plt.show()


if __name__ == '__main__':
    main()

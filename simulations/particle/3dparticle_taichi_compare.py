"""Быстрый Taichi-аналог `3dparticle.py` с тем же протоколом и графиками.

Настройки, порядок тактов, окна усреднения и оба графика полностью повторяют
`3dparticle.py`: N=1000, коробка 400^3, 1000 тактов на кадр
(1 в детальных окнах), 3D-анимация и итоговый scatter `E_k(h)` с осреднением
по пяти высотным слоям. В статистику пишутся `(высота, энергия)` в `float16`
и флаг `collided` упакованным битом на каждом такте окна; номер такта
восстанавливается из метаданных блока `(step_start, stride)`.

Чтобы GPU действительно ускорял при N=1000, такты выполняются блоками
по 100 в одном Taichi compute graph: `collided` и буферы записей
`(z, E_k)` / `collided` живут на устройстве, на хост выгружается
весь блок за одну операцию.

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
SUBSTEPS_PER_FRAME = 1000
detailed_steps = set(range(100)) | set(range(EQU_STEPS, EQU_STEPS + 50))


try:
    ti.init(arch=ti.metal, log_level='warn')
except Exception as exc:
    print(f'[Taichi-compare] ⚠️ Metal недоступен ({exc}), переход на CPU')
    ti.init(arch=ti.cpu, log_level='warn')


class _Stats:
    """Компактная статистика: (z, E_k) fp16 + битовый collided + шаг в метаданных блока."""

    def __init__(self, n_particles: int) -> None:
        self.n_particles = int(n_particles)
        self._blocks: list[tuple[np.ndarray, np.ndarray, int, int]] = []

    def add(self, rows: np.ndarray, collided: np.ndarray, step_start: int, stride: int = 1) -> None:
        self._blocks.append((
            np.ascontiguousarray(rows, dtype=np.float16),
            np.packbits(np.asarray(collided, dtype=np.uint8)),
            int(step_start), int(stride),
        ))

    @property
    def n_rows(self) -> int:
        return sum(len(b[0]) for b in self._blocks)

    def step_array(self) -> np.ndarray:
        out = np.empty(self.n_rows, dtype=np.int32)
        pos = 0
        for rows, _, start, stride in self._blocks:
            n = len(rows)
            out[pos:pos + n] = start + (np.arange(n, dtype=np.int32) // self.n_particles) * stride
            pos += n
        return out

    def height_range(self, q_low: float = 0.05, q_high: float = 0.95) -> tuple[float, float]:
        h, _, _ = self.scatter_sample(200_000)
        return float(np.quantile(h, q_low)), float(np.quantile(h, q_high))

    def layer_means(self, levels: np.ndarray) -> np.ndarray:
        n_layers = len(levels) - 1
        sums = np.zeros(n_layers, dtype=np.float64)
        cnts = np.zeros(n_layers, dtype=np.int64)
        chunk_size = 1_000_000
        for rows, _, _, _ in self._blocks:
            for lo in range(0, len(rows), chunk_size):
                chunk = rows[lo:lo + chunk_size]
                h = chunk[:, 0].astype(np.float64)
                ek = chunk[:, 1].astype(np.float64)
                idx = np.searchsorted(levels, h, side="right") - 1
                ok = (idx >= 0) & (idx < n_layers)
                sums += np.bincount(idx[ok], weights=ek[ok], minlength=n_layers)
                cnts += np.bincount(idx[ok], minlength=n_layers)
        return np.divide(sums, cnts, out=np.zeros(n_layers, dtype=np.float64), where=cnts > 0)

    def height_profiles(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Профили по бинам: центры, числа частиц, числа столкнувшихся, средняя `E_k`.

        Возвращает центры бинов, числа частиц, числа столкнувшихся частиц
        и среднюю `E_k`. Накопление идёт чанками в `float64`, биты `collided`
        распаковываются только для текущего чанка.
        """
        edges = np.asarray(edges, dtype=np.float64)
        n_bins = len(edges) - 1
        sums = np.zeros(n_bins, dtype=np.float64)
        cnts = np.zeros(n_bins, dtype=np.float64)
        colls = np.zeros(n_bins, dtype=np.float64)
        chunk_size = 1_000_000
        for rows, bits, _, _ in self._blocks:
            for lo in range(0, len(rows), chunk_size):
                chunk = rows[lo:lo + chunk_size]
                h = chunk[:, 0].astype(np.float64)
                ek = chunk[:, 1].astype(np.float64)
                cld = np.unpackbits(
                    bits[lo // 8:(lo + len(chunk) + 7) // 8], count=len(chunk)
                ).astype(np.float64)
                idx = np.searchsorted(edges, h, side="right") - 1
                ok = (idx >= 0) & (idx < n_bins)
                b = idx[ok]
                cnts += np.bincount(b, minlength=n_bins)
                colls += np.bincount(b, weights=cld[ok], minlength=n_bins)
                sums += np.bincount(b, weights=ek[ok], minlength=n_bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ek_mean = np.divide(sums, cnts, out=np.zeros(n_bins, dtype=np.float64), where=cnts > 0)
        return centers, cnts, colls, ek_mean

    def collided_fraction(self) -> float:
        total = hits = 0
        for rows, bits, _, _ in self._blocks:
            total += len(rows)
            hits += int(np.unpackbits(bits, count=len(rows)).sum())
        return hits / max(total, 1)

    def scatter_sample(self, max_points: int = 200_000):
        total = self.n_rows
        if total == 0:
            e = np.empty(0, dtype=np.float64)
            return e, e.copy(), np.empty(0, dtype=bool)
        stride = max(1, total // max_points)
        want = np.arange(0, total, stride)
        hs, eks, clds = [], [], []
        pos = 0
        for rows, bits, _, _ in self._blocks:
            n = len(rows)
            local = want[(want >= pos) & (want < pos + n)] - pos
            if len(local):
                hs.append(rows[local, 0].astype(np.float64))
                eks.append(rows[local, 1].astype(np.float64))
                clds.append(np.unpackbits(bits, count=n)[local].astype(bool))
            pos += n
        return np.concatenate(hs), np.concatenate(eks), np.concatenate(clds)


# Data for further analysis
data = _Stats(N)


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
def k_record(frame_buf: ti.template(), coll_buf: ti.template(), slot: ti.i32,
             x: ti.template(), v: ti.template(), m: ti.template(),
             collided: ti.template()):
    for i in x:
        # Понижение точности здесь осознанное: буфер статистики, не физика.
        frame_buf[slot, i, 0] = ti.cast(x[i].z, ti.f16)
        frame_buf[slot, i, 1] = ti.cast(
            0.5 * m[i] * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z), ti.f16)
        coll_buf[slot, i] = ti.cast(collided[i], ti.i8)


# ── Класс Particles: интерфейс 3dparticle.py + быстрый кадр на CGraph ──

# Один compute graph считает BLOCK_SUBSTEPS тактов и пишет все снимки
# (z, E_k в fp16 и флаг collided) в компактный буфер на устройстве.
BLOCK_SUBSTEPS = 100
MAX_SUBSTEPS_PER_FRAME = SUBSTEPS_PER_FRAME
MAX_RECORDS_PER_BLOCK = BLOCK_SUBSTEPS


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
        self.frame_buf = ti.field(ti.f16, shape=(MAX_RECORDS_PER_BLOCK, N, 2))
        self.coll_buf = ti.field(ti.i8, shape=(MAX_RECORDS_PER_BLOCK, N))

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

    def _build_block_graph(self, record: bool):
        x, v, m = self._x, self._v, self._m
        cell_cnt, members, active = self.cell_cnt, self.members, self.active
        ctrl, pair_a, pair_b, n_pairs = self.ctrl, self.pair_a, self.pair_b, self.n_pairs
        overflow, collided = self.overflow, self.collided_dev
        frame_buf, coll_buf = self.frame_buf, self.coll_buf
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

        @ti.kernel
        def g_rec(slot: ti.i32):
            for i in x:
                frame_buf[slot, i, 0] = ti.cast(x[i].z, ti.f16)
                frame_buf[slot, i, 1] = ti.cast(
                    0.5 * m[i] * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z), ti.f16)
                coll_buf[slot, i] = ti.cast(collided[i], ti.i8)

        gb = ti.graph.GraphBuilder()
        rec_args = {}
        if record:
            for k in range(BLOCK_SUBSTEPS):
                name = f'slot_{k}'
                rec_args[name] = ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, ti.i32)
        for k in range(BLOCK_SUBSTEPS):
            gb.dispatch(g_clear)
            gb.dispatch(g_move)
            gb.dispatch(g_prepare)
            gb.dispatch(g_bin)
            gb.dispatch(g_pairs)
            gb.dispatch(g_collide)
            if record:
                gb.dispatch(g_rec, rec_args[f'slot_{k}'])
        return gb.compile(), rec_args

    def run_frame(self, n_sub: int, start_step: int, record: bool = True) -> list[tuple]:
        """Выполнить n_sub тактов начиная с start_step; вернуть снимки `data`.

        Записываются все такты после `EQU_STEPS`: `(z, E_k)` в `float16`
        и флаг `collided` отдельным массивом; возвращаются блоки
        `(rows, collided, step_start, stride)`.
        """
        assert 0 <= n_sub <= MAX_SUBSTEPS_PER_FRAME
        self._tick += n_sub
        out = []
        s = start_step
        end = start_step + n_sub
        while s < end:
            take = min(BLOCK_SUBSTEPS, end - s)
            rec_set = [k for k in range(take) if record and s + k > EQU_STEPS]
            use_graph = (take == BLOCK_SUBSTEPS
                         and len(rec_set) in (0, MAX_RECORDS_PER_BLOCK)
                         and not self._graph_cache.get('disabled'))
            if use_graph:
                key = bool(rec_set)
                if key not in self._graph_cache:
                    try:
                        self._graph_cache[key] = self._build_block_graph(key)
                    except Exception as exc:
                        print(f'[Taichi-compare] ⚠️ CGraph недоступен ({exc}), fallback на цикл ядер')
                        self._graph_cache['disabled'] = True
                if not self._graph_cache.get('disabled'):
                    graph, rec_args = self._graph_cache[key]
                    graph.run({f'slot_{k}': k for k in range(take)} if rec_args else {})
                    if rec_set:
                        ti.sync()
                        rows = np.empty((take, self.N, 2), dtype=np.float16)
                        rows[:] = self.frame_buf.to_numpy()[:take]
                        coll = np.empty((take, self.N), dtype=np.uint8)
                        coll[:] = self.coll_buf.to_numpy()[:take]
                        out.append((rows.reshape(-1, 2), coll.reshape(-1), s, 1))
                    s += take
                    continue
            rec_lookup = set(rec_set)
            block_rows = np.empty((len(rec_set), self.N, 2), dtype=np.float16) if rec_set else None
            block_coll = np.empty((len(rec_set), self.N), dtype=np.uint8) if rec_set else None
            idx = 0
            for k in range(take):
                self._tick_on_device()
                if k in rec_lookup:
                    k_record(self.frame_buf, self.coll_buf, idx,
                             self._x, self._v, self._m, self.collided_dev)
                    ti.sync()
                    block_rows[idx] = self.frame_buf.to_numpy()[idx]
                    block_coll[idx] = self.coll_buf.to_numpy()[idx]
                    idx += 1
            if block_rows is not None:
                out.append((block_rows.reshape(-1, 2), block_coll.reshape(-1), s, 1))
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
                if step_num > EQU_STEPS:
                    rows = np.empty((N, 2), dtype=np.float16)
                    rows[:, 0] = gas.x[:, 2]
                    rows[:, 1] = np.sum(gas.m * (gas.v ** 2) / 2, axis=1)
                    data.add(rows, gas.collided, step_num, 1)
                step_num += 1
        else:
            for rows, coll, s0, stride in gas.run_frame(n_sub, step_num):
                data.add(rows, coll, s0, stride)
            step_num += n_sub

        if step_num > STEPS:
            anim.event_source.stop()
            plt.close(fig)

    # 60 fps
    anim = FuncAnimation(fig, update, interval=1000/60, cache_frame_data=False)
    plt.show()

    H_min, H_max = data.height_range()
    H_max = min(H_max, 60)  # выше 60 мало частиц — усреднение вырождается
    Levels = np.linspace(start=H_min, stop=H_max, num=5)  # 4 слоя
    H_refs = 0.5 * (Levels[:-1] + Levels[1:])
    E_k_refs = data.layer_means(Levels)
    h, E_k, cld = data.scatter_sample()

    plt.scatter(h[cld == 0], E_k[cld == 0], s=1.0)
    plt.scatter(h[cld > 0], E_k[cld > 0], s=3.0, c='green')
    plt.plot(H_refs, E_k_refs, color='red')
    plt.scatter(H_refs, E_k_refs, c='red', s=3.0)
    plt.xlabel("Height")
    plt.ylabel("Kinetic energy/Temperature")
    plt.show()

    # Отдельная фигура без облака точек: E_k(h), плотность частиц и столкновений
    n_bins = 4
    edges = np.linspace(0, 60, n_bins + 1)  # 4 бина до h=60, где статистики достаточно
    centers, cnts, colls, ek_prof = data.height_profiles(edges)
    bin_volume = NX * NY * (edges[1] - edges[0])
    scale = (data.n_rows / N) * bin_volume
    n_h = cnts / scale
    n_coll_h = colls / scale

    fig_p, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
    axes[0].plot(centers, ek_prof, color='red', lw=2, marker='o')
    axes[0].set_ylabel("E_k(h)")
    axes[1].plot(centers, n_h, color='blue', lw=2, marker='o')
    axes[1].set_ylabel("n(h) [1/volume]")
    axes[2].plot(centers, n_coll_h, color='green', lw=2, marker='o')
    axes[2].set_ylabel("n_coll(h) [1/volume]")
    axes[2].set_xlabel("Height")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig_p.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

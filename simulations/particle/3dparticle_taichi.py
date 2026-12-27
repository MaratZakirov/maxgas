"""
Taichi-аналог симуляции `3dparticle.py`.

Физика: частицы в прямоугольной коробке в однородном гравитационном поле,
упругие стенки и упругий парный обмен импульсами внутри секторов сетки.
Каждая частица в течение одного такта участвует не более чем в одной паре,
а пары внутри сектора выбираются равновероятно (перемешивание Фишера — Йетса).
Отскок от стенок точный по времени контакта (частицы остаются внутри [0, L] и не
собираются искусственно в приграничных секторах, как в исходном коде без сдвига
координаты стенки).

Отличия от NumPy-версии:
- параллельные ядра на Taichi (по умолчанию GPU `ti.metal`, можно выбрать `cpu`);
- выбор пар без `lexsort` и без `np.isin`: список непустых секторов + атомарные слоты
  + перемешивание внутри сектора одним потоком на сектор + разбиение на пары;
- тип полей `float32` (под GPU Metal); статистика накапливается на устройстве;
- поддерживается режим Compute Graph (`ti.graph`) для пакетного запуска тактов
  с минимальным оверхедом Python.

Запуск из командной строки (по умолчанию — бенчмарк, без окон GUI):
    python simulations/particle/3dparticle_taichi.py --bench --N 8000 --grid-size 2.5
Для окна с графиками:
    python simulations/particle/3dparticle_taichi.py --plot --steps 3000
"""

import argparse
import json
import time
from typing import Optional, Tuple

import numpy as np
import taichi as ti


# ----------------------------------------------------------------------------
# Тела параллельных проходов (@ti.func)
# ----------------------------------------------------------------------------

@ti.func
def _bounce_1d(p, v: ti.f32, a: ti.f32, length: ti.f32, dt: ti.f32):
    # Точное время контакта со стенкой в [0, length]: отражение в момент касания
    # сохраняет энергию и не оставляет частицы за пределами сосуда.
    pos = p
    vel = v
    rem = dt
    for _ in range(4):
        if rem > 1e-7:
            # Если частица уже на стенке и движется наружу, отражаем сразу.
            if pos <= 0.0 and vel < 0.0:
                pos = 0.0
                vel = -vel
            if pos >= length and vel > 0.0:
                pos = length
                vel = -vel

            t_hit = rem + 1.0
            hit = 0
            wall_hit = 0.0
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
                # Защита от статического предупреждения деления на 0 для осей без g.
                aq = ti.select(ti.abs(a) < 1e-7, 1.0, a)
                d0 = vel * vel - 2.0 * aq * (pos - 0.0)
                if d0 >= 0.0:
                    sq = ti.sqrt(d0)
                    for sgn in ti.static([-1.0, 1.0]):
                        t = (-vel + sgn * sq) / aq
                        v_at = vel + aq * t
                        if t > 0.0 and t <= rem and v_at < 0.0 and t < t_hit:
                            t_hit = t
                            hit = 1
                            wall_hit = 0.0
                d1 = vel * vel - 2.0 * aq * (pos - length)
                if d1 >= 0.0:
                    sq = ti.sqrt(d1)
                    for sgn in ti.static([-1.0, 1.0]):
                        t = (-vel + sgn * sq) / aq
                        v_at = vel + aq * t
                        if t > 0.0 and t <= rem and v_at > 0.0 and t < t_hit:
                            t_hit = t
                            hit = 1
                            wall_hit = length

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
    # Очищаем счётчики только непустых секторов прошлого такта, а не всю сетку.
    nt = ctrl[0]
    for k in range(nt):
        c = active[k]
        cell_cnt[c] = 0
    ctrl[0] = 0
    n_pairs[0] = 0


@ti.func
def _bin_body(x, cell_cnt, members, active, ctrl, overflow, a: ti.f32,
              nx: ti.i32, ny: ti.i32, nz: ti.i32, c_max: ti.i32):
    for i in x:
        cx = ti.cast(ti.floor(x[i].x / a), ti.i32)
        cy = ti.cast(ti.floor(x[i].y / a), ti.i32)
        cz = ti.cast(ti.floor(x[i].z / a), ti.i32)
        cx = ti.max(0, ti.min(nx - 1, cx))
        cy = ti.max(0, ti.min(ny - 1, cy))
        cz = ti.max(0, ti.min(nz - 1, cz))
        c = cx + nx * (cy + ny * cz)
        slot = ti.atomic_add(cell_cnt[c], 1)
        if slot == 0:
            ap = ti.atomic_add(ctrl[0], 1)
            active[ap] = c
        if slot < c_max:
            members[c * c_max + slot] = i
        else:
            ti.atomic_add(overflow[0], 1)


@ti.func
def _pairs_body(cell_cnt, members, active, ctrl, pair_a, pair_b, n_pairs,
                c_max: ti.i32, p_coll: ti.f32):
    # Один поток на непустой сектор: исключительно перемешивает свой участок members.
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
        # Пары (0,1), (2,3), ... после равномерного перемешивания -> равновероятная разбивка.
        for jj in range(kk // 2):
            p = 2 * jj
            if ti.random() < p_coll:
                idx = ti.atomic_add(n_pairs[0], 1)
                pair_a[idx] = members[base + p]
                pair_b[idx] = members[base + p + 1]


@ti.func
def _collide_body(x, v, m, pair_a, pair_b, n_pairs):
    # Пары не имеют общих частиц -> параллельная запись скоростей без конфликтов и атомиков.
    npairs = n_pairs[0]
    for p in range(npairs):
        i = pair_a[p]
        j = pair_b[p]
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
def k_prepare(cell_cnt: ti.template(), active: ti.template(), ctrl: ti.template(), n_pairs: ti.template()):
    _prepare_body(cell_cnt, active, ctrl, n_pairs)


@ti.kernel
def k_move(x: ti.template(), v: ti.template(), gx: ti.f32, gy: ti.f32, gz: ti.f32,
           dt: ti.f32, lx: ti.f32, ly: ti.f32, lz: ti.f32):
    _move_body(x, v, gx, gy, gz, dt, lx, ly, lz)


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
              pair_a: ti.template(), pair_b: ti.template(), n_pairs: ti.template()):
    _collide_body(x, v, m, pair_a, pair_b, n_pairs)


@ti.kernel
def k_reset_stats(bin_cnt: ti.template(), bin_sum_ek: ti.template(),
                  bin_sum_vz: ti.template(), n_bins: ti.i32):
    for b in range(n_bins):
        bin_cnt[b] = 0
        bin_sum_ek[b] = 0.0
        bin_sum_vz[b] = 0.0


@ti.kernel
def k_stats(x: ti.template(), v: ti.template(), m: ti.template(),
            bin_cnt: ti.template(), bin_sum_ek: ti.template(), bin_sum_vz: ti.template(),
            n_bins: ti.i32, z_min: ti.f32, dz: ti.f32):
    for i in x:
        b = ti.cast(ti.floor((x[i].z - z_min) / dz), ti.i32)
        if b >= 0 and b < n_bins:
            ek = 0.5 * m[i] * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z)
            ti.atomic_add(bin_cnt[b], 1)
            ti.atomic_add(bin_sum_ek[b], ek)
            ti.atomic_add(bin_sum_vz[b], v[i].z)


class Particles:
    """Аналог класса Particles из `3dparticle.py` на Taichi."""

    def __init__(self, N: int, radius: float = 2, dt: float = 1.0,
                 m: Tuple[float, ...] = (1.0, 1.31),
                 container_size: Tuple[float, float, float] = (400, 400, 400),
                 GRAVITY: np.ndarray = np.array([0.0, 0.0, -0.5]),
                 GRID_SIZE: float = 5.0, COLLISION_PROBABILITY: float = 1.0,
                 seed: int = 0, c_max_budget_mb: int = 256):
        if getattr(ti, 'cfg', None) is None or ti.cfg.arch is None:
            ti.init(arch=ti.metal, random_seed=seed, log_level='warn')

        self.N = int(N)
        self.radius = radius
        self.dt = float(dt)
        self.GRID_SIZE = float(GRID_SIZE)
        self.COLLISION_PROBABILITY = float(COLLISION_PROBABILITY)
        self.NX, self.NY, self.NZ = container_size
        self.GRAVITY = np.asarray(GRAVITY, dtype=np.float64)

        self.nx = int(self.NX // self.GRID_SIZE) + 3
        self.ny = int(self.NY // self.GRID_SIZE) + 3
        self.nz = int(self.NZ // self.GRID_SIZE) + 3
        self.n_cells = self.nx * self.ny * self.nz

        # Ёмкость буфера частиц в одной ячейке под фиксированный бюджет памяти.
        budget_ints = int(c_max_budget_mb * 1024 * 1024 // 4)
        self.c_max = int(max(4, min(64, budget_ints // max(self.n_cells, 1))))

        self.x = ti.Vector.field(3, ti.f32, self.N)
        self.v = ti.Vector.field(3, ti.f32, self.N)
        self.m = ti.field(ti.f32, self.N)
        self.cell_cnt = ti.field(ti.i32, self.n_cells)
        self.members = ti.field(ti.i32, self.n_cells * self.c_max)
        self.active = ti.field(ti.i32, self.N)  # непустых ячеек не больше чем частиц
        self.ctrl = ti.field(ti.i32, 1)         # число непустых ячеек текущего такта
        self.pair_a = ti.field(ti.i32, self.N)
        self.pair_b = ti.field(ti.i32, self.N)
        self.n_pairs = ti.field(ti.i32, 1)
        self.overflow = ti.field(ti.i32, 1)

        self.cell_cnt.from_numpy(np.zeros(self.n_cells, dtype=np.int32))
        self.ctrl.from_numpy(np.zeros(1, dtype=np.int32))
        self.n_pairs.from_numpy(np.zeros(1, dtype=np.int32))
        self.overflow.from_numpy(np.zeros(1, dtype=np.int32))

        rng = np.random.default_rng(seed)
        x0 = rng.uniform(low=(0.1 * self.NX, 0.1 * self.NY, 0.1 * self.NZ),
                         high=(0.9 * self.NX, 0.9 * self.NY, 0.4 * self.NZ), size=(self.N, 3))
        v0 = 2.14 * rng.standard_normal((self.N, 3))
        m0 = rng.choice(np.asarray(m, dtype=np.float32), size=self.N).astype(np.float32)
        self.set_state(x0, v0, m0)

        self.color = ['r' if mm == m[0] else 'b' for mm in m0]
        self.collided = np.zeros(self.N, dtype=bool)
        self._graph_cache = {}

    def set_state(self, x: np.ndarray, v: np.ndarray, m: np.ndarray) -> None:
        self.x.from_numpy(np.asarray(x, dtype=np.float32))
        self.v.from_numpy(np.asarray(v, dtype=np.float32))
        self.m.from_numpy(np.asarray(m, dtype=np.float32).reshape(-1))
        self.E0 = self.get_system_full_energy()

    def _move_args(self) -> Tuple[float, ...]:
        return (float(self.GRAVITY[0]), float(self.GRAVITY[1]), float(self.GRAVITY[2]),
                self.dt, float(self.NX), float(self.NY), float(self.NZ))

    def step(self) -> None:
        k_move(self.x, self.v, *self._move_args())

    def _find_pairs_on_device(self) -> None:
        k_prepare(self.cell_cnt, self.active, self.ctrl, self.n_pairs)
        k_bin(self.x, self.cell_cnt, self.members, self.active, self.ctrl, self.overflow,
              self.GRID_SIZE, self.nx, self.ny, self.nz, self.c_max)
        k_pairs(self.cell_cnt, self.members, self.active, self.ctrl, self.pair_a, self.pair_b,
                self.n_pairs, self.c_max, self.COLLISION_PROBABILITY)

    def find_collided_pairs(self) -> np.ndarray:
        """Массив (K, 2) пар с пересылкой на хост (для отладки и тестов)."""
        self._find_pairs_on_device()
        n = int(self.n_pairs.to_numpy()[0])
        if n == 0:
            return np.empty((0, 2), dtype=int)
        pa = self.pair_a.to_numpy()[:n]
        pb = self.pair_b.to_numpy()[:n]
        return np.stack([pa, pb], axis=1).astype(np.int64)

    def process_collisions(self, ij: Optional[np.ndarray] = None) -> None:
        if ij is not None:
            n = len(ij)
            pa = ti.field(ti.i32, max(n, 1))
            pb = ti.field(ti.i32, max(n, 1))
            npairs = ti.field(ti.i32, 1)
            if n:
                pa.from_numpy(np.asarray(ij[:, 0], dtype=np.int32))
                pb.from_numpy(np.asarray(ij[:, 1], dtype=np.int32))
            npairs.from_numpy(np.array([n], dtype=np.int32))
            k_collide(self.x, self.v, self.m, pa, pb, npairs)
        else:
            k_collide(self.x, self.v, self.m, self.pair_a, self.pair_b, self.n_pairs)

    def tick(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()
            self._find_pairs_on_device()
            self.process_collisions()
        ti.sync()

    def _build_graph(self, batch_ticks: int):
        # Ядра-замыкания без аргументов (удобно для CGraph GraphBuilder).
        x, v, m = self.x, self.v, self.m
        cell_cnt, members, active = self.cell_cnt, self.members, self.active
        ctrl, pair_a, pair_b, n_pairs, overflow = self.ctrl, self.pair_a, self.pair_b, self.n_pairs, self.overflow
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
            _collide_body(x, v, m, pair_a, pair_b, n_pairs)

        gb = ti.graph.GraphBuilder()
        for _ in range(batch_ticks):
            gb.dispatch(g_move)
            gb.dispatch(g_prepare)
            gb.dispatch(g_bin)
            gb.dispatch(g_pairs)
            gb.dispatch(g_collide)
        return gb.compile()

    def run_graph(self, n_batches: int, batch_ticks: int = 50) -> None:
        if self._graph_cache.get('disabled'):
            self.tick(n_batches * batch_ticks)
            return
        try:
            if batch_ticks not in self._graph_cache:
                self._graph_cache[batch_ticks] = self._build_graph(batch_ticks)
            graph = self._graph_cache[batch_ticks]
            for _ in range(n_batches):
                graph.run({})
            ti.sync()
        except Exception:
            self._graph_cache['disabled'] = True
            self.tick(n_batches * batch_ticks)

    def run_ticks(self, n_ticks: int, mode: str = 'loop', batch_ticks: int = 50) -> int:
        if mode == 'graph' and not self._graph_cache.get('disabled'):
            n_batches = max(n_ticks // batch_ticks, 1)
            done = n_batches * batch_ticks
            self.run_graph(n_batches, batch_ticks=batch_ticks)
            rem = n_ticks - done
            if rem > 0:
                self.tick(rem)
                done += rem
            return done
        self.tick(n_ticks)
        return n_ticks

    def get_system_full_energy(self) -> float:
        x = self.x.to_numpy().astype(np.float64)
        v = self.v.to_numpy().astype(np.float64)
        m = self.m.to_numpy().astype(np.float64)[:, None]
        return float((-(x * m * self.GRAVITY)).sum() + np.sum(m * (v ** 2) / 2.0))

    def measure_window(self, n_ticks: int, bin_edges: np.ndarray, sample_every: int,
                       mode: str = 'loop') -> dict:
        n_bins = len(bin_edges) - 1
        dz = float(bin_edges[1] - bin_edges[0])
        bc = ti.field(ti.i32, n_bins)
        be = ti.field(ti.f32, n_bins)
        bv = ti.field(ti.f32, n_bins)
        k_reset_stats(bc, be, bv, n_bins)
        ti.sync()

        sample_every = max(int(sample_every), 1)
        pairs_acc = 0.0
        pairs_checks = 0
        n_samples = 0
        overflow_start = int(self.overflow.to_numpy()[0])
        E_start = self.get_system_full_energy()
        t0 = time.perf_counter()

        s = 0
        while s + sample_every <= n_ticks:
            self.run_ticks(sample_every, mode=mode, batch_ticks=sample_every)
            k_stats(self.x, self.v, self.m, bc, be, bv, n_bins, float(bin_edges[0]), dz)
            ti.sync()
            pairs_acc += int(self.n_pairs.to_numpy()[0])
            pairs_checks += 1
            n_samples += 1
            s += sample_every
        if s < n_ticks:
            self.run_ticks(n_ticks - s, mode=mode, batch_ticks=max(n_ticks - s, 1))
            ti.sync()

        elapsed = time.perf_counter() - t0
        E_end = self.get_system_full_energy()
        cnt = bc.to_numpy().astype(np.float64)
        s_ek = be.to_numpy().astype(np.float64)
        s_vz = bv.to_numpy().astype(np.float64)
        mean_ek = np.divide(s_ek, cnt, out=np.zeros(n_bins), where=cnt > 0)
        mean_vz = np.divide(s_vz, cnt, out=np.zeros(n_bins), where=cnt > 0)
        ov_delta = int(self.overflow.to_numpy()[0]) - overflow_start

        return {
            'measured_ticks': n_ticks,
            'ms_per_tick_stats_loop': elapsed / max(n_ticks, 1) * 1000.0,
            'mean_pairs_per_tick': pairs_acc / max(pairs_checks, 1),
            'samples': n_samples,
            'cnt': cnt,
            'mean_ek': mean_ek,
            'mean_vz': mean_vz,
            'rel_energy_drift': abs(E_end - E_start) / max(abs(E_start), 1e-12),
            'overflow_events_in_window': ov_delta,
        }


def compute_summary(res: dict, pure_ms: float, warm_ms: float,
                    bin_edges: np.ndarray, N: int) -> dict:
    cnt = res['cnt']
    mean_ek = res['mean_ek']
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    good = cnt > (0.2 * cnt.max())
    slope = float(np.polyfit(centers[good], mean_ek[good], 1)[0]) if good.sum() >= 3 else 0.0
    pos = good & (cnt > 0)
    log_slope = float(np.polyfit(centers[pos], np.log(cnt[pos]), 1)[0]) if pos.sum() >= 3 else 0.0
    scale_h = -1.0 / log_slope if log_slope < -1e-6 else None

    return {
        'ms_per_tick_pure': round(pure_ms, 4),
        'ms_per_tick_with_stats': round(res['ms_per_tick_stats_loop'], 4),
        'warmup_ms_per_tick': round(warm_ms, 4),
        'mean_pairs_per_tick': round(res['mean_pairs_per_tick'], 2),
        'pairs_frac_of_halfN': round(res['mean_pairs_per_tick'] / (N / 2.0), 5),
        'mean_Ek_bins': [round(float(x), 2) for x in mean_ek],
        'counts_bins': [int(x) for x in cnt],
        'mean_vz_bins': [round(float(x), 3) for x in res['mean_vz']],
        'Ek_slope_per_height': round(slope, 5),
        'scale_height_density': round(scale_h, 2) if scale_h is not None else None,
        'rel_energy_drift': float(f'{res["rel_energy_drift"]:.3e}'),
        'overflow_events_in_window': res['overflow_events_in_window'],
        'bin_edges': [float(x) for x in bin_edges],
    }


def run_benchmark(N: int, grid_size: float, steps: int, equ_steps: int,
                  p_coll: float, mode: str, seed: int, c_max_budget_mb: int = 192) -> dict:
    gas = Particles(N, radius=2, dt=1.0, m=(1.0, 1.31), GRID_SIZE=grid_size,
                    COLLISION_PROBABILITY=p_coll, seed=seed, c_max_budget_mb=c_max_budget_mb)

    # Разогрев на стационарный режим.
    t0 = time.perf_counter()
    gas.run_ticks(equ_steps, mode=mode, batch_ticks=50)
    warm_ms = (time.perf_counter() - t0) / max(equ_steps, 1) * 1000.0

    # Чистая скорость без накопления статистики и без чтений на хост внутри цикла.
    t0 = time.perf_counter()
    done = gas.run_ticks(steps, mode=mode, batch_ticks=50)
    pure_ms = (time.perf_counter() - t0) / max(done, 1) * 1000.0

    bin_edges = np.linspace(0.0, 120.0, 13)
    sample_every = max(steps // 100, 1)
    res = gas.measure_window(steps, bin_edges, sample_every, mode=mode)

    summary = compute_summary(res, pure_ms, warm_ms, bin_edges, N)
    summary.update({
        'N': N, 'grid_size': grid_size, 'p_coll': p_coll,
        'mode': mode if not gas._graph_cache.get('disabled') else 'loop(fallback)',
        'c_max': gas.c_max,
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Taichi-аналог 3dparticle.py')
    parser.add_argument('--N', type=int, default=8000)
    parser.add_argument('--grid-size', type=float, default=2.5)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--equ-steps', type=int, default=2000)
    parser.add_argument('--p-coll', type=float, default=1.0)
    parser.add_argument('--mode', choices=['loop', 'graph'], default='graph')
    parser.add_argument('--arch', choices=['metal', 'cpu'], default='metal')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()

    arch = ti.metal if args.arch == 'metal' else ti.cpu
    ti.init(arch=arch, random_seed=args.seed, log_level='warn')

    if args.bench or not args.plot:
        summary = run_benchmark(args.N, args.grid_size, args.steps, args.equ_steps,
                                args.p_coll, args.mode, args.seed)
        summary['arch'] = args.arch
        print('RESULT_JSON:' + json.dumps(summary, ensure_ascii=False))

    if args.plot:
        import matplotlib.pyplot as plt
        gas = Particles(args.N, 2, 1.0, m=(1.0, 1.31), GRID_SIZE=args.grid_size,
                        COLLISION_PROBABILITY=args.p_coll, seed=args.seed)
        gas.tick(args.equ_steps)
        bin_edges = np.linspace(0.0, 160.0, 17)
        n_bins = len(bin_edges) - 1
        bc = ti.field(ti.i32, n_bins)
        be = ti.field(ti.f32, n_bins)
        bv = ti.field(ti.f32, n_bins)
        k_reset_stats(bc, be, bv, n_bins)
        for s in range(args.steps - args.equ_steps):
            gas.step()
            gas._find_pairs_on_device()
            gas.process_collisions()
            if s % 10 == 0:
                k_stats(gas.x, gas.v, gas.m, bc, be, bv, n_bins, float(bin_edges[0]),
                        float(bin_edges[1] - bin_edges[0]))
        ti.sync()
        cnt = bc.to_numpy().astype(np.float64)
        mean_ek = np.divide(be.to_numpy().astype(np.float64), cnt, out=np.zeros(n_bins), where=cnt > 0)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        fig = plt.figure(figsize=(15, 5))
        ax1 = fig.add_subplot(131)
        ax1.plot(centers, mean_ek, 'o-')
        ax1.set_title('Taichi: <E_k>(h)')
        ax1.set_xlabel('height')

        ax2 = fig.add_subplot(132)
        ax2.plot(centers, cnt / max(cnt.max(), 1.0), 's-')
        ax2.set_title('Относительная плотность')
        ax2.set_xlabel('height')

        ax3 = fig.add_subplot(133, projection='3d')
        x = gas.x.to_numpy()
        ax3.scatter(x[:, 0], x[:, 1], x[:, 2], s=1.0)
        ax3.set_title('Положение частиц')
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()

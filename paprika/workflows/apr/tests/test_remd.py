"""Asynchronous replica exchange (remd.py): template/state table, CPU
restraint energies, REST2 probe decomposition, exchange kernel detailed
balance, and REMD <-> non-REMD restarts on a toy ladder (Reference platform).
The cuPotential live-swap check runs only where the plugin and a GPU exist."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from paprika.workflows.apr import remd, rest2, run
from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.apr.tests import remd_toy, rest2_toy
from paprika.workflows.common.openmm_run import dcd_frame_count

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture
def toy_ladder(tmp_path):
    info = remd_toy.make_ladder(tmp_path, rest2_on=True, wall=True, torsion=True)
    info["ladder_windows"] = [w for w in info["windows"] if w[0] in "ap"]
    return info


@pytest.fixture
def md_ladder(tmp_path):
    """For MD: without the test dihedral (its atoms can pass through
    collinear geometries, a force singularity unrelated to REMD)."""
    info = remd_toy.make_ladder(tmp_path, rest2_on=True, wall=True, torsion=False)
    info["ladder_windows"] = [w for w in info["windows"] if w[0] in "ap"]
    return info


def _ladder(info):
    return remd.build_ladder(
        [info["dir"] / w for w in info["ladder_windows"]], remd_toy.GUEST
    )


# ── Template / state table ───────────────────────────────────────────────────


def test_ladder_terms_and_scales(toy_ladder):
    lad = _ladder(toy_ladder)
    assert lad.windows == ["a000", "a001", "p000", "p001", "p002", "p003", "p004"]
    kinds = sorted((t.kind, t.mode) for t in lad.terms)
    # r (distance), θ and β (angles), the ramped dihedral, the attach-only wall
    assert kinds == sorted(
        [
            ("distance", "harmonic"),
            ("angle", "harmonic"),
            ("angle", "harmonic"),
            ("torsion", "harmonic"),
            ("distance", "upper"),
        ]
    )
    wall = next(t for t in lad.terms if t.mode == "upper")
    assert wall.on.tolist() == [1, 1, 0, 0, 0, 0, 0]
    dist = next(t for t in lad.terms if t.kind == "distance" and t.mode == "harmonic")
    np.testing.assert_allclose(dist.t[2:], np.array(remd_toy.PULL) / 10.0)
    assert dist.k[0] == 0.0 and dist.k[2] == pytest.approx(6.0 * 4.184 * 100)
    np.testing.assert_allclose(lad.s, [1, 1] + remd_toy.SCALES)
    assert lad.probes() == [1.0, pytest.approx(0.85), pytest.approx(0.7)]


@pytest.mark.parametrize("sigma", [0.3, 3.0])
def test_cpu_restraint_energies_match_openmm(toy_ladder, sigma):
    """Template state k == window k (groups 10-15), and the CPU evaluator ==
    OpenMM for distance, angle, torsion (incl. the ±π wrap) and the
    host-centroid upper wall, in every state."""
    lad = _ladder(toy_ladder)
    rng = np.random.default_rng(11)
    struct = toy_ladder["struct"]
    pos = [remd_toy.perturbed(struct, w, rng, sigma) for w in lad.windows * 4]
    # guest pushed out of the host: the attach wall is active
    far = remd_toy.window_positions(struct, "a000")
    far[remd_toy.GUEST, 2] += 6.0
    pos.append(far * 0.1)
    remd.verify_ladder(lad, pos)
    wall = [i for i, t in enumerate(lad.terms) if t.mode == "upper"][0]
    e = remd.restraint_energies(
        [lad.terms[wall]], remd.term_cvs([lad.terms[wall]], far * 0.1)
    )
    assert e[0] > 1.0 and e[-1] == 0.0
    tors = [t for t in lad.terms if t.kind == "torsion"]
    cv = np.array([remd.term_cvs(tors, p)[0] for p in pos])
    if sigma > 1:
        assert np.any(cv > 2.6) and np.any(cv < -2.6)  # both sides of ±π


def test_template_rejects_mismatched_topology(toy_ladder):
    d = toy_ladder["dir"] / "p002"
    sysk = openmm.XmlSerializer.deserialize((d / "system.xml").read_text())
    for f in sysk.getForces():
        if f.getForceGroup() == 15:
            k, x0, y0, z0 = f.getParticleParameters(0)[1]
            f.setParticleParameters(
                0, f.getParticleParameters(0)[0], [k, x0 + 0.01, y0, z0]
            )
            break
    (d / "system.xml").write_text(openmm.XmlSerializer.serialize(sysk))
    with pytest.raises(remd.RemdError, match="dummy reference"):
        _ladder(toy_ladder)


# ── REST2 probes ─────────────────────────────────────────────────────────────


def test_rest2_three_point_decomposition_charged_guest():
    """U(s) from three probes (1, mid, s_min) reproduces U at other s and
    dU/ds, on the charged PME toy guest (net charge -1)."""
    system, _top, pos = rest2_toy.toy_system()
    rest2.apply_rest2(system, rest2_toy.GUEST)
    ctx = rest2_toy.context(system, pos)
    probes = [1.0, 0.75, 0.5]
    es = []
    for s in probes:
        rest2.set_scale(ctx, s)
        es.append(rest2_toy.energy(ctx))
    ugg, uge = remd.rest2_decompose(probes, es)
    rest = es[0] - ugg - uge
    for s in (0.55, 0.6, 0.8, 0.95):
        rest2.set_scale(ctx, s)
        e = rest2_toy.energy(ctx)
        assert abs(e - (s * ugg + math.sqrt(s) * uge + rest)) < 1e-6 * max(1, abs(e))
        fd = rest2.duds(ctx, s, delta=1e-3)
        assert fd == pytest.approx(ugg + uge / (2 * math.sqrt(s)), rel=1e-5, abs=1e-6)


# ── Exchange kernel ──────────────────────────────────────────────────────────


class _NoMD:
    """Backend whose 'MD' leaves every configuration unchanged: the only
    dynamics left is replica exchange, whose stationary distribution over
    state permutations must be Boltzmann."""

    def __init__(self, rng):
        self.pending, self.rng = [], rng

    def submit(self, task):
        self.pending.append(task)

    def wait(self):
        return self.pending.pop(int(self.rng.integers(len(self.pending)))), None


def test_exchange_permutations_are_boltzmann():
    K, beta = 4, 1.0
    x = np.array([0.0, 0.45, 0.9, 1.2])  # fixed replica coordinates
    t = np.array([0.0, 0.4, 0.8, 1.2])  # state centres
    kf = 3.0
    u = [beta * kf * (xi - t) ** 2 for xi in x]
    rng = np.random.default_rng(5)
    coord = remd.AsyncRE([60000] * K, [0] * K, 1, 1000, rng)
    counts = {}

    def energy_fn(task, res):
        return u[task["replica"]]

    def on_result(task, res):
        key = tuple(coord.replica_at)
        counts[key] = counts.get(key, 0) + 1

    remd.drive(coord, _NoMD(rng), energy_fn, 2, on_result)
    perms = list(itertools.permutations(range(K)))
    w = np.array([math.exp(-sum(u[r][k] for k, r in enumerate(p))) for p in perms])
    w /= w.sum()
    n = sum(counts.values())
    emp = np.array([counts.get(p, 0) / n for p in perms])
    assert np.max(np.abs(emp - w)) < 0.02, (emp, w)
    st = coord.stats()
    assert all(a is not None and 0 < a <= 1 for a in st["pair_acceptance"])
    assert st["round_trips_total"] > 0


def test_harmonic_ladder_samples_each_state():
    """1D harmonic states U_j = k (x - t_j)^2 with a weakly mixing local MC
    'MD': per-state means/variances match the Boltzmann distribution."""
    K, beta, kf = 5, 1.0, 2.0
    t = np.linspace(0.0, 2.0, K)
    sig = math.sqrt(1.0 / (2 * beta * kf))
    rng = np.random.default_rng(1)
    xs = {r: float(t[r]) for r in range(K)}
    samples = {k: [] for k in range(K)}

    class MC:
        def __init__(self):
            self.pending = []

        def submit(self, task):
            self.pending.append(task)

        def wait(self):
            task = self.pending.pop(int(rng.integers(len(self.pending))))
            r, k = task["replica"], task["state"]
            x = xs[r]
            for _ in range(3):
                y = x + rng.normal(0, 0.5 * sig)
                if rng.random() < math.exp(
                    -beta * kf * ((y - t[k]) ** 2 - (x - t[k]) ** 2)
                ):
                    x = y
            xs[r] = x
            samples[k].append(x)
            return task, x

    coord = remd.AsyncRE([8000] * K, [0] * K, 1, 1000, rng)
    remd.drive(coord, MC(), lambda task, x: beta * kf * (x - t) ** 2, 2)
    for k in range(K):
        s = np.array(samples[k][500:])
        assert abs(s.mean() - t[k]) < 0.15 * sig
        assert s.var() == pytest.approx(sig**2, rel=0.12)


def test_scheduler_shrinks_completed_states_and_never_double_dispatches():
    rng = np.random.default_rng(0)
    coord = remd.AsyncRE([2, 5, 5], [0, 0, 0], 2, 2, rng)
    seen = []

    class B:
        def __init__(self):
            self.p = []

        def submit(self, task):
            assert task["state"] not in [q["state"] for q in self.p]
            seen.append(task)
            self.p.append(task)

        def wait(self):
            return self.p.pop(0), None

    remd.drive(coord, B(), lambda task, r: np.zeros(3), 2)
    assert coord.frames == [2, 5, 5]
    per_state = [sum(1 for s in seen if s["state"] == k) for k in range(3)]
    assert per_state == [4, 10, 10]
    frames = [s for s in seen if s["write_frame"]]
    assert [s["expected_frame"] for s in frames if s["state"] == 0] == [0, 1]
    finals = [s for s in seen if s["final"]]
    assert sorted(s["state"] for s in finals) == [0, 1, 2]
    assert all(s["checkpoint"] for s in finals)


def test_analytic_acceptance_matches_erfc(toy_ladder):
    lad = _ladder(toy_ladder)
    beta = 1.0 / (remd.KB_KJ_PER_MOL_K * 300.0)
    acc = remd.analytic_acceptance(lad, beta, n=200000)
    # p000..p004: only the distance target moves by 0.5 Å at k = 6 kcal/mol/Å²
    k = 6.0 / (0.0019872041 * 300.0)
    want = math.erfc(0.5 * math.sqrt(k / 2.0))
    for a in acc[2:]:
        assert a == pytest.approx(want, abs=0.01)
    assert acc[0] is None  # a000 has every guest restraint off


# ── Config ───────────────────────────────────────────────────────────────────


def _cfg(**kw):
    return Config(h1="A", h2="B", h3="C", **kw)


def test_remd_config_validation():
    _cfg(remd=True).validate()
    assert _cfg(remd=True).uses_shared_topology()
    assert _cfg(shared_topology=True).uses_shared_topology()
    assert not _cfg(shared_topology=True, implicit=True).uses_shared_topology()
    assert _cfg(remd=True, remd_cycle_ps=2.5).remd_cycles_per_frame() == 4
    for bad, msg in (
        ({"implicit": True}, "implicit"),
        ({"remd_cycle_ps": 3.0}, "divide"),
        ({"remd_cycle_ps": 0.0}, "positive"),
        ({"remd_cycle_ps": 0.005, "use_hmr": False}, "whole number"),
    ):
        with pytest.raises(ConfigError, match=msg):
            _cfg(remd=True, **bad).validate()


def test_run_rejects_window_subset_with_remd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class A:
        tags, window, ns = ["uu"], "p00*", None

    with pytest.raises(RuntimeError, match="--window"):
        run._stage_run_remd(_cfg(remd=True), A())


# ── REMD <-> non-REMD restarts ───────────────────────────────────────────────


def _rcfg(**kw):
    base = dict(
        h1="A",
        h2="B",
        h3="C",
        platform="Reference",
        use_hmr=False,
        rest2=True,
        remd=True,
        remd_cycle_ps=5.0,
        checkpoint_ps=20.0,
        tags=[remd_toy.TAG],
        mps_per_gpu=4,
    )
    base.update(kw)
    return Config(**base)


def _frames(d):
    return dcd_frame_count(d / "production.dcd")


def test_nonremd_remd_nonremd_round_trip(md_ladder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wdir = md_ladder["dir"]
    ladder = md_ladder["ladder_windows"]
    cfg_plain = _rcfg(remd=False)
    cfg = _rcfg()

    # 1. non-REMD: one pull window gets 2 frames on its own
    run._run_production(cfg_plain, wdir / "p001", 0.02, None)
    assert _frames(wdir / "p001") == 2 == rest2.duds_count(wdir / "p001")

    # 2. REMD to 3 frames everywhere (p001 resumes from its checkpoint)
    summary = remd.run_tag_remd(cfg, remd_toy.TAG, ns=0.03, backend="inline")
    for w in ladder:
        d = wdir / w
        assert _frames(d) == 3, w
        assert run.completed_frames(d) == 3
        assert (d / "production.pdb").exists() and (d / "production.rst").exists()
        if w.startswith("p"):
            x = rest2.load_duds(d)
            assert len(x) == 3 and np.all(np.isfinite(x))
        else:
            assert not (d / rest2.DUDS).exists()
    st = json.loads((wdir / "remd" / remd.STATE_JSON).read_text())
    assert st["complete"] and st["frames"] == [3] * len(ladder)
    assert (wdir / "remd" / remd.SUMMARY_JSON).exists()
    assert len(summary["pair_acceptance"]) == len(ladder) - 1

    # 3. non-REMD extension of one window continues the same files
    run._run_production(cfg_plain, wdir / "p002", 0.05, None)
    assert _frames(wdir / "p002") == 5 == rest2.duds_count(wdir / "p002")
    import mdtraj

    assert (
        mdtraj.load(
            str(wdir / "p002/production.dcd"), top=str(wdir / "p002/system.pdb")
        ).n_frames
        == 5
    )

    # 4. a crash leaves an extra frame past the checkpoint: REMD truncates it
    run._run_production(cfg_plain, wdir / "a001", 0.04, None)
    chk = (wdir / "a001" / run.CHECKPOINT).read_text()
    run._run_production(cfg_plain, wdir / "a001", 0.05, None)
    (wdir / "a001" / run.CHECKPOINT).write_text(chk)  # back to frame 4
    assert _frames(wdir / "a001") == 5
    remd.run_tag_remd(cfg, remd_toy.TAG, ns=0.06, backend="inline")
    for w in ladder:
        d = wdir / w
        assert _frames(d) == 6 == run.completed_frames(d), w
        if w.startswith("p"):
            assert rest2.duds_count(d) == 6
    st2 = json.loads((wdir / "remd" / remd.STATE_JSON).read_text())
    assert sum(st2["stats"]["pair_attempts"]) >= sum(st["stats"]["pair_attempts"])

    # 5. already complete → no-op
    assert remd.run_tag_remd(cfg, remd_toy.TAG, ns=0.06, backend="inline") == {}


def test_worker_nan_retry_rebuilds_context(md_ladder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _rcfg()
    windows = remd.ladder_windows(cfg, remd_toy.TAG)
    lad = remd.build_ladder([md_ladder["dir"] / w for w in windows], remd_toy.GUEST)
    setup = {
        "ladder": lad,
        "timestep_ps": 0.002,
        "cycle_steps": 50,
        "report_steps": 5000,
        "topology_pdb": str(md_ladder["dir"] / "a000" / "system.pdb"),
    }
    runner = remd.CycleRunner(cfg, setup)
    _, (pos, vel, box) = remd.initial_state(md_ladder["dir"] / "p002", 5)
    calls = {"n": 0}
    real = runner._md

    def flaky(task, dt, n):
        calls["n"] += 1
        if calls["n"] == 1:
            raise remd._NaNError("boom")
        assert dt == pytest.approx(0.001) and n == 100
        return real(task, dt, n)

    monkeypatch.setattr(runner, "_md", flaky)
    task = {"replica": 0, "state": 4, "write_frame": False, "expected_frame": 0,
            "checkpoint": False, "final": False,
            "positions": pos, "velocities": vel, "box": box}  # fmt: skip
    res = runner.run(task)
    assert res["half_step"] and np.all(np.isfinite(res["positions"]))
    assert runner.integrator.getStepSize().value_in_unit(
        unit.picosecond
    ) == pytest.approx(0.002)


# ── cuPotential live box swap ────────────────────────────────────────────────


def _cupo_ok():
    from paprika.workflows.common.engine import cupotential_import_error

    if cupotential_import_error() is not None:
        return False
    try:
        openmm.Platform.getPlatformByName("CUDA")
    except Exception:
        return False
    return True


def _lj_box(n, L, seed):
    rng = np.random.default_rng(seed)
    system = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9)
    pos = []
    while len(pos) < n:
        p = rng.uniform(0, L, 3)
        if all(np.linalg.norm((p - q) - L * np.round((p - q) / L)) > 0.3 for q in pos):
            pos.append(p)
    for i in range(n):
        system.addParticle(20.0)
        nb.addParticle(0.4 if i % 2 else -0.4, 0.3, 0.5)
    system.addForce(nb)
    system.setDefaultPeriodicBoxVectors(*[openmm.Vec3(*(L * e)) for e in np.eye(3)])
    return system, np.array(pos)


@pytest.mark.skipif(not _cupo_ok(), reason="nv_openmm_plugin / CUDA unavailable")
def test_cupotential_live_box_swap_matches_fresh_context():
    """As in a worker: an NPT (barostat) Context built for 3.4 nm takes a
    replica in a 3.8 nm box (inside the 1.15x cell-list envelope) and gives
    the energy / forces of a fresh Context built for it."""
    from paprika.workflows.common.engine import (
        convert_system,
        langevin_integrator,
        monte_carlo_barostat,
    )

    def ctx_for(system, L):
        s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
        s.addForce(monte_carlo_barostat("cupotential", 1.0, 300.0))
        s = convert_system(s, "cupotential")
        integ = langevin_integrator("cupotential", 300, 1.0, 0.002)
        return openmm.Context(
            s, integ, openmm.Platform.getPlatformByName("CUDA"),
            {"CudaPrecision": "mixed"},
        )  # fmt: skip

    sys_a, pos_a = _lj_box(300, 3.4, 1)
    _, pos_b = _lj_box(300, 3.8, 2)
    box_b = [openmm.Vec3(*(3.8 * e)) for e in np.eye(3)]

    def ev(ctx):
        st = ctx.getState(getEnergy=True, getForces=True)
        return (
            st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
        )

    # live: replica A (3.4 nm) runs, then replica B (3.8 nm) is swapped in
    live = ctx_for(sys_a, 3.4)
    live.setPositions(pos_a)
    live.setVelocitiesToTemperature(300.0)
    live.getIntegrator().step(20)
    live.setPeriodicBoxVectors(*box_b)
    live.setPositions(pos_b)
    e1, f1 = ev(live)
    # same creation box, B set directly: must be identical (no stale state)
    ref = ctx_for(sys_a, 3.4)
    ref.setPeriodicBoxVectors(*box_b)
    ref.setPositions(pos_b)
    e2, f2 = ev(ref)
    assert abs(e1 - e2) < 1e-6 * abs(e2)
    assert np.max(np.abs(f1 - f2)) < 1e-3
    # a Context built for 3.8 nm differs only by its PME grid (Ewald tolerance)
    sys_b = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(sys_a))
    sys_b.setDefaultPeriodicBoxVectors(*box_b)
    fresh = ctx_for(sys_b, 3.8)
    fresh.setPositions(pos_b)
    e3, _ = ev(fresh)
    assert abs(e1 - e3) < 5e-4 * abs(e3)


def test_async_re_mixing_diagnostics():
    """AsyncRE.stats() reports displacement, visited span, cut crossings,
    interior bottleneck count, and active residence (excluding idle res_cur=0 churn)."""
    coord = remd.AsyncRE([10] * 6, [0] * 6, 1, 5, np.random.default_rng(0))
    # Give every replica at least 1 active cycle, then swap 0<->1, 1<->2, 2<->3
    for r in range(6):
        coord.res_cur[r] = 2
    coord._swap(0, 1)  # rep 0 -> 1, rep 1 -> 0
    # Back-to-back idle swap with res_cur == 0 must NOT dilute active residence
    coord._swap(1, 2)  # rep 0 -> 2 (res_cur=0), rep 2 -> 1 (res_cur=2)
    coord._swap(2, 3)  # rep 0 -> 3 (res_cur=0), rep 3 -> 2 (res_cur=2)

    st = coord.stats()
    mx = st["mixing"]
    # state_of = [3, 0, 1, 2, 4, 5], dk = [3, -1, -1, -1, 0, 0]
    assert mx["max_displacement"] == 3
    assert mx["rms_displacement"] == pytest.approx(math.sqrt(12 / 6))
    assert mx["mean_abs_displacement"] == pytest.approx(6 / 6)
    assert mx["max_visited_span"] == 3
    assert mx["cut_crossings"] == [1, 1, 1, 0, 0]
    # Interior cuts are indices 1, 2, 3 -> cut 3 has 0 crossings (bottleneck!)
    assert mx["interior_zero_crossings"] == 1
    # Active residence excludes res_cur == 0 swaps, so every recorded active
    # state has active residence == 2.0 (unlike raw mean_residence_cycles < 2.0).
    assert st["mean_active_residence_cycles"][0] == pytest.approx(2.0)
    assert st["mean_active_residence_cycles"][1] == pytest.approx(2.0)
    assert st["mean_residence_cycles"][1] < 2.0

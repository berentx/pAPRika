"""Production resume / checkpoint accounting on a tiny periodic toy system
(Reference platform, no GPU)."""

from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from paprika.workflows.apr import run
from paprika.workflows.apr.config import Config
from paprika.workflows.common.openmm_run import dcd_frame_count, truncate_dcd


def _make_window(d: Path) -> None:
    """Three particles held by a harmonic well (non-periodic, so no barostat):
    system.xml, minimized.pdb, equilibration.rst."""
    top = app.Topology()
    chain = top.addChain()
    for i in range(3):
        res = top.addResidue("AR", chain)
        top.addAtom("AR", app.element.argon, res)
    system = openmm.System()
    well = openmm.CustomExternalForce("100*(x^2+y^2+z^2)")
    for i in range(3):
        system.addParticle(39.9)
        well.addParticle(i, [])
    system.addForce(well)
    pos = [
        openmm.Vec3(0.1, 0.0, 0.0),
        openmm.Vec3(0.0, 0.1, 0.0),
        openmm.Vec3(0.0, 0.0, 0.1),
    ] * unit.nanometer
    (d / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    with open(d / "minimized.pdb", "w") as f:
        app.PDBFile.writeFile(top, pos, f)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300)
    st = ctx.getState(getPositions=True, getVelocities=True)
    (d / "equilibration.rst").write_text(openmm.XmlSerializer.serialize(st))


def test_truncate_periodic_dcd_then_openmm_append(tmp_path):
    """Truncation of a DCD with unit-cell records, followed by an OpenMM
    append, must read back with the expected frame count."""
    top = app.Topology()
    res = top.addResidue("AR", top.addChain())
    for _ in range(2):
        top.addAtom("AR", app.element.argon, res)
    top.setPeriodicBoxVectors(
        [openmm.Vec3(2, 0, 0), openmm.Vec3(0, 2, 0), openmm.Vec3(0, 0, 2)]
        * unit.nanometer
    )
    pos = [openmm.Vec3(0.1, 0.2, 0.3), openmm.Vec3(1, 1, 1)] * unit.nanometer
    path = tmp_path / "t.dcd"
    with open(path, "wb") as f:
        dcd = app.DCDFile(f, top, 0.002, 0, 10)
        for _ in range(6):
            dcd.writeModel(pos)
    assert dcd_frame_count(path) == 6
    truncate_dcd(path, 4)
    assert dcd_frame_count(path) == 4
    with open(path, "r+b") as f:
        dcd = app.DCDFile(f, top, 0.002, 0, 10, append=True)
        dcd.writeModel(pos)
    assert dcd_frame_count(path) == 5
    pdb = tmp_path / "t.pdb"
    with open(pdb, "w") as f:
        app.PDBFile.writeFile(top, pos, f)
    assert _mdtraj_frames(path, pdb) == 5


@pytest.fixture
def window(tmp_path):
    d = tmp_path / "p000"
    d.mkdir()
    _make_window(d)
    return d


@pytest.fixture
def cfg():
    # 2 fs (no HMR) → 5000 steps per 10 ps frame; checkpoint every 2 frames.
    return Config(
        h1="A",
        h2="B",
        h3="C",
        platform="Reference",
        use_hmr=False,
        checkpoint_ps=20.0,
        rest2=False,
        remd=False,
    )


def _mdtraj_frames(dcd, pdb):
    import mdtraj

    return mdtraj.load(str(dcd), top=str(pdb)).n_frames


def test_fresh_then_extend(window, cfg):
    run._run_production(cfg, window, 0.03, None)
    assert dcd_frame_count(window / "production.dcd") == 3
    assert run.completed_frames(window) == 3
    assert run._production_complete(window, 0.03)
    assert not run._production_complete(window, 0.05)
    run._run_production(cfg, window, 0.05, None)
    assert dcd_frame_count(window / "production.dcd") == 5
    assert _mdtraj_frames(window / "production.dcd", window / "minimized.pdb") == 5
    # already complete → no-op
    run._run_production(cfg, window, 0.05, None)
    assert dcd_frame_count(window / "production.dcd") == 5


def test_interrupted_extension_truncates_to_checkpoint(window, cfg):
    run._run_production(cfg, window, 0.05, None)
    chk5 = (window / run.CHECKPOINT).read_text()
    # A later pass wrote frames 6-7 but "died" before checkpointing them.
    run._run_production(cfg, window, 0.07, None)
    assert dcd_frame_count(window / "production.dcd") == 7
    (window / run.CHECKPOINT).write_text(chk5)
    assert run.completed_frames(window) == 5
    run._run_production(cfg, window, 0.08, None)
    # 5 checkpointed + 3 new, no duplicated frames from the dead pass
    assert dcd_frame_count(window / "production.dcd") == 8
    assert _mdtraj_frames(window / "production.dcd", window / "minimized.pdb") == 8


def test_partial_frame_after_checkpoint_is_dropped(window, cfg):
    """OpenMM bumps the DCD header's frame count BEFORE writing the frame, so
    a crash mid-frame leaves header = N+1 with only N complete frames plus a
    partial record. Resuming must drop the partial record and fix the header,
    or the append lands after garbage."""
    import struct

    run._run_production(cfg, window, 0.05, None)
    dcd = window / "production.dcd"
    with open(dcd, "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<i", 6))
        f.seek(0, 2)
        f.write(b"\x00" * 10)
    assert dcd_frame_count(dcd) == 5
    run._run_production(cfg, window, 0.07, None)
    assert dcd_frame_count(dcd) == 7
    assert _mdtraj_frames(dcd, window / "minimized.pdb") == 7
    xyz = __import__("mdtraj").load(str(dcd), top=str(window / "minimized.pdb")).xyz
    assert np.abs(xyz).max() < 1.0  # no garbage frame (well keeps atoms near 0)


def test_orphan_dcd_without_checkpoint_restarts(window, cfg):
    run._run_production(cfg, window, 0.02, None)
    (window / run.CHECKPOINT).unlink()
    (window / "production.rst").unlink()
    run._run_production(cfg, window, 0.03, None)
    assert dcd_frame_count(window / "production.dcd") == 3


def test_complete_legacy_dcd_without_state_is_kept(window, cfg):
    run._run_production(cfg, window, 0.03, None)
    (window / run.CHECKPOINT).unlink()
    (window / "production.rst").unlink()
    before = (window / "production.dcd").read_bytes()
    assert run._production_complete(window, 0.03)
    run._run_production(cfg, window, 0.03, None)
    assert (window / "production.dcd").read_bytes() == before


def test_unreadable_dcd_raises(window, cfg):
    (window / "production.dcd").write_bytes(b"garbage" * 100)
    (window / "production.rst").write_text("x")
    with pytest.raises(RuntimeError, match="not a readable DCD"):
        run.completed_frames(window)


def test_dcd_shorter_than_checkpoint_raises(window, cfg):
    run._run_production(cfg, window, 0.04, None)
    truncate_dcd(window / "production.dcd", 2)
    with pytest.raises(RuntimeError, match="lost data"):
        run.completed_frames(window)


def test_nan_retry_rolls_back_only_current_pass(window, cfg, monkeypatch):
    run._run_production(cfg, window, 0.04, None)
    first4 = np.fromfile(window / "production.dcd", dtype=np.uint8)
    orig = run._production_pass
    calls = []

    def flaky(cfg_, wd, ns, gpu, ts):
        calls.append(ts)
        if len(calls) == 1:
            # write some frames of this pass, then blow up
            orig(cfg_, wd, 0.06, gpu, ts)
            raise openmm.OpenMMException("Particle coordinate is NaN")
        return orig(cfg_, wd, ns, gpu, ts)

    monkeypatch.setattr(run, "_production_pass", flaky)
    run._run_production(cfg, window, 0.07, None)
    assert calls == [0.002, 0.001]
    assert dcd_frame_count(window / "production.dcd") == 7
    after = np.fromfile(window / "production.dcd", dtype=np.uint8)
    # the 4 frames from the earlier completed pass are byte-identical
    # (header differs only in the frame count / last-step fields)
    hdr = 276
    n4 = len(first4)
    assert np.array_equal(after[hdr:n4], first4[hdr:n4])
    assert np.array_equal(after[:8], first4[:8])


# ── REST2 windows: dU/ds records stay in step with the DCD ───────────────────


def _make_rest2_window(d: Path, s: float = 0.6) -> None:
    from paprika.workflows.apr import rest2
    from paprika.workflows.apr.tests import rest2_toy

    system, top, pos = rest2_toy.toy_system(n_env=10, dispersion=False)
    system.getForce(0).setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    counts = rest2.apply_rest2(system, rest2_toy.GUEST)
    well = openmm.CustomExternalForce("50*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for p in ("x0", "y0", "z0"):
        well.addPerParticleParameter(p)
    for i in range(4, system.getNumParticles()):
        well.addParticle(i, list(pos[i].value_in_unit(unit.nanometer)))
    system.addForce(well)
    (d / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    rest2.write_meta(d, s, 300.0, counts)
    with open(d / "minimized.pdb", "w") as f:
        app.PDBFile.writeFile(top, pos, f)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(pos)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300, 1)
    st = ctx.getState(getPositions=True, getVelocities=True)
    (d / "equilibration.rst").write_text(openmm.XmlSerializer.serialize(st))


@pytest.fixture
def rwindow(tmp_path):
    d = tmp_path / "p003"
    d.mkdir()
    _make_rest2_window(d)
    return d


@pytest.fixture
def rcfg():
    # 1 fs is not a workflow timestep; use 2 fs (no HMR) with 500-step frames
    # by shrinking the frame spacing for speed.
    return Config(
        h1="A",
        h2="B",
        h3="C",
        platform="Reference",
        use_hmr=False,
        checkpoint_ps=2.0,
        rest2=True,
    )


@pytest.fixture
def fast_frames(monkeypatch):
    monkeypatch.setattr(run, "FRAME_PS", 1.0)  # 500 steps per frame at 2 fs


def _n(d):
    from paprika.workflows.apr import rest2

    return rest2.duds_count(d)


def test_rest2_records_follow_dcd(rwindow, rcfg, fast_frames):
    from paprika.workflows.apr import rest2

    run._run_production(rcfg, rwindow, 0.003, None)
    assert dcd_frame_count(rwindow / "production.dcd") == 3 == _n(rwindow)
    run._run_production(rcfg, rwindow, 0.005, None)
    assert dcd_frame_count(rwindow / "production.dcd") == 5 == _n(rwindow)
    x = rest2.load_duds(rwindow)
    assert np.all(np.isfinite(x)) and np.any(x != 0)


def test_rest2_interrupted_extension_truncates(rwindow, rcfg, fast_frames):
    run._run_production(rcfg, rwindow, 0.004, None)
    chk4 = (rwindow / run.CHECKPOINT).read_text()
    run._run_production(rcfg, rwindow, 0.006, None)
    assert _n(rwindow) == 6
    (rwindow / run.CHECKPOINT).write_text(chk4)
    # plus a partial record from a crash mid-write
    with open(rwindow / "rest2_duds.dat", "a") as f:
        f.write("-1.23")
    run._run_production(rcfg, rwindow, 0.007, None)
    assert dcd_frame_count(rwindow / "production.dcd") == 7 == _n(rwindow)


def test_rest2_missing_records_refuse_resume(rwindow, rcfg, fast_frames):
    from paprika.workflows.apr import rest2

    run._run_production(rcfg, rwindow, 0.004, None)
    rest2.truncate_duds(rwindow, 2)
    with pytest.raises(RuntimeError, match="dU/ds data lost"):
        run.completed_frames(rwindow)


def test_rest2_orphan_records_restart(rwindow, rcfg, fast_frames):
    run._run_production(rcfg, rwindow, 0.002, None)
    (rwindow / run.CHECKPOINT).unlink()
    (rwindow / "production.rst").unlink()
    run._run_production(rcfg, rwindow, 0.003, None)
    assert dcd_frame_count(rwindow / "production.dcd") == 3 == _n(rwindow)


def test_rest2_nan_retry_rolls_back_records(rwindow, rcfg, fast_frames, monkeypatch):
    run._run_production(rcfg, rwindow, 0.003, None)
    first3 = (rwindow / "rest2_duds.dat").read_text()
    orig = run._production_pass
    calls = []

    def flaky(cfg_, wd, ns, gpu, ts):
        calls.append(ts)
        if len(calls) == 1:
            orig(cfg_, wd, 0.005, gpu, ts)
            raise openmm.OpenMMException("Particle coordinate is NaN")
        return orig(cfg_, wd, ns, gpu, ts)

    monkeypatch.setattr(run, "_production_pass", flaky)
    run._run_production(rcfg, rwindow, 0.006, None)
    assert calls == [0.002, 0.001]
    assert dcd_frame_count(rwindow / "production.dcd") == 6 == _n(rwindow)
    assert (rwindow / "rest2_duds.dat").read_text().startswith(first3)


def test_rest2_config_mismatch_raises(rwindow, cfg, fast_frames):
    with pytest.raises(RuntimeError, match="rest2"):
        run._run_production(cfg, rwindow, 0.002, None)


def test_rest2_scale_applied_from_metadata(rwindow, rcfg):
    from paprika.workflows.apr import rest2

    sim = run._window_simulation(rcfg, rwindow, "minimized.pdb", 0.002, None)
    assert rest2.get_scale(sim.context) == pytest.approx(0.6)


def test_rest2_scale_survives_resume(rwindow, rcfg, fast_frames, monkeypatch):
    """The Context production steps with is at the window's s after setState
    from equilibration.rst and from a checkpoint."""
    from paprika.workflows.apr import rest2

    seen = []
    orig = rest2.Rest2Reporter.report

    def spy(self, simulation, state):
        seen.append(rest2.get_scale(simulation.context))
        return orig(self, simulation, state)

    monkeypatch.setattr(rest2.Rest2Reporter, "report", spy)
    run._run_production(rcfg, rwindow, 0.002, None)
    run._run_production(rcfg, rwindow, 0.004, None)
    assert len(seen) == 4 and all(x == pytest.approx(0.6) for x in seen)


def test_minimize_with_clash_recovery_cpu_fallback(rwindow, rcfg):
    """_minimize_with_clash_recovery falls back to CPU with stock system.xml
    when minimizeEnergy fails with OpenMM's missing-kernel error, keeping the
    REST2 scale intact on the original Context."""
    from paprika.workflows.apr import rest2

    sim = run._window_simulation(rcfg, rwindow, "minimized.pdb", 0.002, None)
    assert rest2.get_scale(sim.context) == pytest.approx(0.6)

    def kernel_err(**_kw):
        raise openmm.OpenMMException(
            "Specified a Platform for a Context which does not support "
            "all required kernels"
        )

    sim.minimizeEnergy = kernel_err
    run._minimize_with_clash_recovery(sim, rwindow)
    assert rest2.get_scale(sim.context) == pytest.approx(0.6)
    e = sim.context.getState(getEnergy=True).getPotentialEnergy()
    assert np.isfinite(e.value_in_unit(unit.kilojoule_per_mole))


def test_reseed_from_neighbors_prefers_equil_then_initial(tmp_path):
    """On MinimizationError, _reseed_from_neighbors searches neighbouring
    windows' equilibrated (.rst) and initial (system.pdb) coordinates and
    copies a clean solute pose while preserving the target window's solvent."""
    import openmm.app as app

    from paprika.workflows.apr.config import Config
    from paprika.workflows.common.engine import MinimizationError

    top = app.Topology()
    ch = top.addChain()
    r_h = top.addResidue("MOL", ch)
    top.addAtom("C1", app.element.carbon, r_h)
    r_g = top.addResidue("CHL", ch)
    top.addAtom("C2", app.element.carbon, r_g)
    r_w = top.addResidue("HOH", ch)
    top.addAtom("O", app.element.oxygen, r_w)

    def make_sys():
        s = openmm.System()
        for m in (12.0, 12.0, 16.0):
            s.addParticle(m)
        f = openmm.CustomExternalForce("10*(x^2 + y^2 + z^2)")
        for i in range(3):
            f.addParticle(i, [])
        s.addForce(f)
        return s

    win_root = tmp_path / "windows"
    p000 = win_root / "p000"
    p001 = win_root / "p001"
    p002 = win_root / "p002"
    for d in (p000, p001, p002):
        d.mkdir(parents=True)
        (d / "system.xml").write_text(openmm.XmlSerializer.serialize(make_sys()))

    # p000 has a clean initial system.pdb (host-guest dist = 0.50 nm >= 0.25 nm)
    with open(p000 / "system.pdb", "w") as f:
        app.PDBFile.writeFile(
            top,
            [
                openmm.Vec3(0.0, 0.0, 0.0),
                openmm.Vec3(0.0, 0.0, 0.5),
                openmm.Vec3(1.0, 1.0, 1.0),
            ]
            * unit.nanometer,
            f,
        )
    # p002 has an equilibrated state (equilibration.rst) with host-guest dist = 0.60 nm
    sim2 = app.Simulation(
        top,
        make_sys(),
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim2.context.setPositions(
        [
            openmm.Vec3(0.0, 0.0, 0.0),
            openmm.Vec3(0.0, 0.0, 0.6),
            openmm.Vec3(2.0, 2.0, 2.0),
        ]
        * unit.nanometer
    )
    (p002 / "equilibration.rst").write_text(
        openmm.XmlSerializer.serialize(sim2.context.getState(getPositions=True))
    )

    cfg = Config(h1="C1", h2="C1", h3="C1", host_resname="MOL", guest_resname="CHL")
    donors = list(run._donor_solute_pose(cfg, p001, top, n_solute=2))
    # Equilibrated p002/equilibration.rst comes before initial p000/system.pdb
    assert [lbl for lbl, _ in donors] == ["p002/equilibration.rst", "p000/system.pdb"]

    # Now test _reseed_from_neighbors copying p000/system.pdb when no .rst exists
    (p002 / "equilibration.rst").unlink()
    sim1 = app.Simulation(
        top,
        make_sys(),
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    base_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.3, 0.4, 0.5]])
    sim1.context.setPositions(base_pos * unit.nanometer)

    # Mock minimize to leave positions unchanged (only testing transplant + check)
    orig_min = run._minimize_with_clash_recovery
    try:
        run._minimize_with_clash_recovery = lambda _s, _d: None
        run._reseed_from_neighbors(
            cfg, sim1, p001, reason="test failure", base_positions_nm=base_pos
        )
    finally:
        run._minimize_with_clash_recovery = orig_min

    pos_after = (
        sim1.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    # Guest (idx 1) copied from p000/system.pdb (z=0.5), water (idx 2) preserved!
    assert pos_after[1][2] == pytest.approx(0.5, abs=1e-4)
    assert pos_after[2][0] == pytest.approx(0.3, abs=1e-4)

    # If no clean donor exists, raises MinimizationError clearly
    (p000 / "system.pdb").unlink()
    with pytest.raises(MinimizationError, match="none available"):
        run._reseed_from_neighbors(
            cfg, sim1, p001, reason="test failure", base_positions_nm=base_pos
        )


def test_reseed_from_neighbors_on_demand_and_lock(tmp_path):
    """When no clean on-disk donor exists, _reseed_from_neighbors equilibrates
    the nearest idle neighbour on demand (skipping locked in-flight neighbours)
    and transplants its fresh equilibration.rst solute pose."""
    import openmm.app as app

    from paprika.workflows.apr.config import Config
    from paprika.workflows.common.engine import MinimizationError

    top = app.Topology()
    ch = top.addChain()
    r_h = top.addResidue("MOL", ch)
    top.addAtom("C1", app.element.carbon, r_h)
    r_g = top.addResidue("CHL", ch)
    top.addAtom("C2", app.element.carbon, r_g)
    r_w = top.addResidue("HOH", ch)
    top.addAtom("O", app.element.oxygen, r_w)

    def make_sys():
        s = openmm.System()
        for m in (12.0, 12.0, 16.0):
            s.addParticle(m)
        f = openmm.CustomExternalForce("10*(x^2 + y^2 + z^2)")
        for i in range(3):
            f.addParticle(i, [])
        s.addForce(f)
        return s

    win_root = tmp_path / "windows"
    p000 = win_root / "p000"
    p001 = win_root / "p001"
    for d in (p000, p001):
        d.mkdir(parents=True)
        (d / "system.xml").write_text(openmm.XmlSerializer.serialize(make_sys()))
        # Jammed initial system.pdb (host-guest dist = 0.05 nm < 0.25 nm)
        with open(d / "system.pdb", "w") as f:
            app.PDBFile.writeFile(
                top,
                [
                    openmm.Vec3(0.0, 0.0, 0.0),
                    openmm.Vec3(0.0, 0.0, 0.05),
                    openmm.Vec3(1.0, 1.0, 1.0),
                ]
                * unit.nanometer,
                f,
            )

    cfg = Config(h1="C1", h2="C1", h3="C1", host_resname="MOL", guest_resname="CHL")
    sim1 = app.Simulation(
        top,
        make_sys(),
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    base_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.3, 0.4, 0.5]])
    sim1.context.setPositions(base_pos * unit.nanometer)

    equil_calls = []

    def fake_equil(_cfg, cand_dir, _gpu, *, _reseed_depth=0, _lock_held=False):
        equil_calls.append((cand_dir.name, _reseed_depth, _lock_held))
        s = app.Simulation(
            top,
            make_sys(),
            openmm.VerletIntegrator(0.001 * unit.picoseconds),
            openmm.Platform.getPlatformByName("Reference"),
        )
        s.context.setPositions(
            [
                openmm.Vec3(0.0, 0.0, 0.0),
                openmm.Vec3(0.0, 0.0, 0.55),
                openmm.Vec3(2.0, 2.0, 2.0),
            ]
            * unit.nanometer
        )
        (cand_dir / "equilibration.rst").write_text(
            openmm.XmlSerializer.serialize(s.context.getState(getPositions=True))
        )

    orig_equil = run._run_minimize_and_equil
    orig_min = run._minimize_with_clash_recovery
    try:
        run._run_minimize_and_equil = fake_equil
        run._minimize_with_clash_recovery = lambda _s, _d: None

        # 1) When p000 is locked by another worker, skip inline equil without racing
        with run._window_equil_lock(p000, blocking=True) as locked:
            assert locked
            with pytest.raises(MinimizationError, match="none available"):
                run._reseed_from_neighbors(
                    cfg,
                    sim1,
                    p001,
                    reason="test jam",
                    base_positions_nm=base_pos,
                    gpu_index="0",
                )
        assert equil_calls == []

        # 2) Once p000 is idle/unlocked, equilibrate it on demand and transplant solute
        run._reseed_from_neighbors(
            cfg,
            sim1,
            p001,
            reason="test jam",
            base_positions_nm=base_pos,
            gpu_index="0",
        )
        assert equil_calls == [("p000", 1, True)]
        pos_after = (
            sim1.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(unit.nanometer)
        )
        assert pos_after[1][2] == pytest.approx(0.55, abs=1e-4)
        assert pos_after[2][0] == pytest.approx(0.3, abs=1e-4)
    finally:
        run._run_minimize_and_equil = orig_equil
        run._minimize_with_clash_recovery = orig_min


def test_stage_run_remd_retries_failed_equil_windows(tmp_path, monkeypatch):
    """_stage_run_remd retries failed equil windows once newly equilibrated
    neighbours exist on disk, and stops immediately if zero windows progressed."""
    import types

    from paprika.workflows.apr import remd as remd_mod
    from paprika.workflows.apr.config import Config
    from paprika.workflows.apr.dispatch import JobsFailed

    win_dir = tmp_path / "ud" / "windows"
    for w in ("p020", "p021", "p022"):
        d = win_dir / w
        d.mkdir(parents=True)
        (d / "system.xml").write_text("<System/>")
    (tmp_path / "ud" / "pull.done").write_text("ok")

    monkeypatch.chdir(tmp_path)
    cfg = Config(
        h1="C1",
        h2="C1",
        h3="C1",
        tags=["ud"],
        remd=True,
        shared_topology=True,
        host_conformational=False,
    )
    args = types.SimpleNamespace(tags=["ud"], window="all", ns=None)

    monkeypatch.setattr(run, "_seeding_mode", lambda _T: "shared")
    monkeypatch.setattr(remd_mod, "ladder_windows", lambda _c, _t: ["p020", "p021", "p022"])
    remd_called = []
    monkeypatch.setattr(
        remd_mod, "run_tag_remd", lambda _c, tag, **_kw: remd_called.append(tag)
    )

    pool_calls = []

    def fake_equil_pool(_cfg, jobs, _log_dir):
        pool_calls.append(list(jobs))
        if len(pool_calls) == 1:
            raise JobsFailed("1 failed", [("ud/p021", 1, "equil_ud_p021.log")])

    monkeypatch.setattr(run, "run_equil_pool", fake_equil_pool)
    run._stage_run_remd(cfg, args)
    assert pool_calls == [
        [("ud", "p020"), ("ud", "p021"), ("ud", "p022")],
        [("ud", "p021")],
    ]
    assert remd_called == ["ud"]

    # If ALL windows fail in pass 1 (no progress), do not retry blindly
    pool_calls.clear()
    remd_called.clear()

    def all_fail(_cfg, jobs, _log_dir):
        pool_calls.append(list(jobs))
        raise JobsFailed(
            "all failed", [(f"{t}/{w}", 1, "log") for t, w in jobs]
        )

    monkeypatch.setattr(run, "run_equil_pool", all_fail)
    with pytest.raises(JobsFailed):
        run._stage_run_remd(cfg, args)
    assert len(pool_calls) == 1
    assert remd_called == []

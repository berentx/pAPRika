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
        h1="A", h2="B", h3="C", platform="Reference", use_hmr=False, checkpoint_ps=20.0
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

"""engine: openmm | cupotential — validation logic (no GPU needed) plus one
GPU/plugin smoke test that skips when either is unavailable."""

import openmm
import openmm.unit as unit
import pytest

from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.common import engine


def _cfg(**kw):
    base = dict(h1="A", h2="B", h3="C")
    base.update(kw)
    return Config(**base)


def _box(x, y, z):
    return [
        openmm.Vec3(x, 0, 0) * unit.nanometer,
        openmm.Vec3(0, y, 0) * unit.nanometer,
        openmm.Vec3(0, 0, z) * unit.nanometer,
    ]


def test_default_engine_is_openmm_and_valid():
    cfg = _cfg()
    assert cfg.engine == "openmm"
    cfg.validate()


def test_unknown_engine_rejected():
    with pytest.raises(ConfigError, match="engine 'gromacs'"):
        _cfg(engine="gromacs").validate()


@pytest.fixture
def plugin_ok(monkeypatch):
    monkeypatch.setattr(
        "paprika.workflows.apr.config.cupotential_import_error", lambda: None
    )


def test_cupotential_rejects_implicit(plugin_ok):
    with pytest.raises(ConfigError, match="explicit solvent"):
        _cfg(engine="cupotential", implicit=True).validate()


@pytest.mark.parametrize("plat", ["CPU", "OpenCL", "Reference"])
def test_cupotential_rejects_non_cuda(plugin_ok, plat):
    with pytest.raises(ConfigError, match="platform: CUDA"):
        _cfg(engine="cupotential", platform=plat).validate()


def test_cupotential_requires_plugin(monkeypatch):
    monkeypatch.setattr(
        "paprika.workflows.apr.config.cupotential_import_error",
        lambda: "ImportError: No module named 'nv_openmm_plugin'",
    )
    cfg = _cfg(engine="cupotential")
    # validate() must not need the plugin (analysis runs without it) ...
    cfg.validate()
    # ... the simulating stages do.
    with pytest.raises(ConfigError, match="nv_openmm_plugin is not usable"):
        cfg.require_engine()
    _cfg(engine="openmm").require_engine()


def test_cupotential_valid_when_plugin_present(plugin_ok):
    _cfg(engine="cupotential").validate()
    _cfg(engine="cupotential", rest2=True, r1=24.0, pull_offset=0.4).validate()


def test_box_check_thresholds():
    cut = 0.9
    hard = 3 * cut
    fresh_need = hard / (1 - engine.CUPO_FRESH_BOX_SHRINK)
    npt_need = hard * (1 + engine.CUPO_NPT_MARGIN)
    # a-but sized boxes pass both checks
    engine.check_cupotential_box(_box(3.40, 3.43, 6.86), cut, True, "p020")
    engine.check_cupotential_box(_box(3.00, 3.02, 6.05), cut, False, "p020")
    with pytest.raises(engine.EngineError, match="smallest box side"):
        engine.check_cupotential_box(_box(fresh_need - 0.01, 4, 6), cut, True, "w")
    engine.check_cupotential_box(_box(fresh_need + 0.01, 4, 6), cut, True, "w")
    with pytest.raises(engine.EngineError, match="hard limit"):
        engine.check_cupotential_box(_box(4, 4, npt_need - 0.01), cut, False, "w")
    engine.check_cupotential_box(_box(4, 4, npt_need + 0.01), cut, False, "w")


def test_openmm_engine_helpers_are_stock():
    s = openmm.System()
    assert engine.convert_system(s, "openmm") is s
    i = engine.langevin_integrator("openmm", 300, 1.0, 0.002)
    assert type(i) is openmm.LangevinMiddleIntegrator
    b = engine.monte_carlo_barostat("openmm", 1.0, 300, 25)
    assert type(b) is openmm.MonteCarloBarostat


def _cuda_and_plugin():
    if engine.cupotential_import_error() is not None:
        return False
    try:
        openmm.Platform.getPlatformByName("CUDA")
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _cuda_and_plugin(), reason="needs CUDA + nv_openmm_plugin")
def test_cupotential_matches_stock_restraints_and_rest2():
    """Water-free charged LJ box (3 x 3 x 3 nm): the plugin's nonbonded energy
    agrees with stock to ~1e-3 relative, a custom restraint force is identical,
    and REST2 offsets + setParameter work."""
    import numpy as np

    from paprika.workflows.apr import rest2
    from paprika.workflows.apr.tests import rest2_toy as T

    def build():
        system, top, pos = T.toy_system(n_env=200, seed=3, dispersion=True)
        system.setDefaultPeriodicBoxVectors(*_box(3.0, 3.0, 3.0))
        pos = pos * (3.0 / T.BOX_NM)
        rest2.apply_rest2(system, T.GUEST)
        r = openmm.CustomBondForce("0.5*kr*(r-0.5)^2")
        r.addGlobalParameter("kr", 1000.0)
        r.addBond(0, 4, [])
        r.setForceGroup(10)
        system.addForce(r)
        return system, pos

    out = {}
    for eng in ("openmm", "cupotential"):
        system, pos = build()
        system = engine.convert_system(system, eng)
        plat = openmm.Platform.getPlatformByName("CUDA")
        ctx = openmm.Context(
            system,
            engine.langevin_integrator(eng, 300, 1.0, 0.002),
            plat,
            {"CudaPrecision": "mixed"},
        )
        ctx.setPositions(pos)
        e = {}
        for s in (1.0, 0.5):
            rest2.set_scale(ctx, s)
            e[s] = T.energy(ctx)
        e["restraint"] = T.energy(ctx, {10})
        e["duds"] = rest2.duds(ctx, 0.5)
        out[eng] = e
        del ctx
    a, b = out["openmm"], out["cupotential"]
    assert b["restraint"] == pytest.approx(a["restraint"], rel=1e-6)
    assert b[1.0] == pytest.approx(a[1.0], rel=2e-3)
    assert (b[0.5] - b[1.0]) == pytest.approx(a[0.5] - a[1.0], rel=1e-2, abs=0.5)
    assert np.isfinite(b["duds"])
    assert b["duds"] == pytest.approx(a["duds"], rel=1e-2, abs=0.5)


def test_minimize_energy_cpu_fallback_copies_positions_and_params():
    """On a missing-kernel OpenMMException, minimize_energy minimizes the stock
    system on CPU (preserving box vectors and global parameters like REST2) and
    copies the minimized positions back to the original Context."""
    import openmm.app as app

    top = app.Topology()
    res = top.addResidue("AR", top.addChain())
    top.addAtom("AR", app.element.argon, res)

    def make_sys():
        s = openmm.System()
        s.addParticle(39.9)
        f = openmm.CustomExternalForce("100*((x-x0)^2 + y^2 + z^2)")
        f.addGlobalParameter("x0", 0.0)
        f.addParticle(0, [])
        s.addForce(f)
        return s

    sim = app.Simulation(
        top,
        make_sys(),
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim.context.setPositions([openmm.Vec3(1.0, 0.5, -0.5)] * unit.nanometer)
    # Non-default global parameter: CPU fallback must carry this over so the
    # minimum lands at x = 0.25 nm, not the default x = 0.0 nm.
    sim.context.setParameter("x0", 0.25)

    def boom(**_kw):
        raise openmm.OpenMMException(
            "Specified a Platform for a Context which does not support "
            "all required kernels"
        )

    sim.minimizeEnergy = boom
    used_fallback = engine.minimize_energy(
        sim,
        tolerance=1.0 * unit.kilojoules_per_mole / unit.nanometer,
        max_iterations=500,
        stock_system=make_sys,
        where="p010",
    )
    assert used_fallback is True
    pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
    xyz = pos.value_in_unit(unit.nanometer)[0]
    assert xyz[0] == pytest.approx(0.25, abs=1e-3)
    assert xyz[1] == pytest.approx(0.0, abs=1e-3)
    assert xyz[2] == pytest.approx(0.0, abs=1e-3)


def test_minimize_energy_re_raises_unrelated_or_without_stock():
    import openmm.app as app

    top = app.Topology()
    res = top.addResidue("AR", top.addChain())
    top.addAtom("AR", app.element.argon, res)
    sys_ = openmm.System()
    sys_.addParticle(39.9)
    sim = app.Simulation(
        top,
        sys_,
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim.context.setPositions([openmm.Vec3(0.0, 0.0, 0.0)] * unit.nanometer)

    # Without stock_system, missing-kernel error propagates.
    def kernel_err(**_kw):
        raise openmm.OpenMMException(
            "Specified a Platform for a Context which does not support "
            "all required kernels"
        )

    sim.minimizeEnergy = kernel_err
    with pytest.raises(openmm.OpenMMException, match="required kernels"):
        engine.minimize_energy(sim, max_iterations=10, stock_system=None)

    # Unrelated OpenMMException propagates even with stock_system set.
    def nan_err(**_kw):
        raise openmm.OpenMMException("Particle coordinate is NaN")

    sim.minimizeEnergy = nan_err
    with pytest.raises(openmm.OpenMMException, match="NaN"):
        engine.minimize_energy(sim, max_iterations=10, stock_system=lambda: sys_)


def test_minimize_energy_fallback_on_silent_stall():
    """If minimizeEnergy returns without raising while leaving huge residual
    forces (as cuPotential can), minimize_energy triggers the stock-OpenMM
    fallback and converges cleanly."""
    import openmm.app as app

    top = app.Topology()
    res = top.addResidue("AR", top.addChain())
    top.addAtom("AR", app.element.argon, res)

    def make_sys():
        s = openmm.System()
        s.addParticle(39.9)
        f = openmm.CustomExternalForce("50000*((x-x0)^2 + y^2 + z^2)")
        f.addGlobalParameter("x0", 0.0)
        f.addParticle(0, [])
        s.addForce(f)
        return s

    sim = app.Simulation(
        top,
        make_sys(),
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    # Force at x=1.0 is 100,000 kJ/(mol*nm) >> 1e4 limit.
    sim.context.setPositions([openmm.Vec3(1.0, 0.0, 0.0)] * unit.nanometer)
    sim.context.setParameter("x0", 0.2)

    # Simulate a silent stall: minimizeEnergy does nothing and returns cleanly.
    sim.minimizeEnergy = lambda **_kw: None
    used_fallback = engine.minimize_energy(
        sim,
        tolerance=1.0 * unit.kilojoules_per_mole / unit.nanometer,
        max_iterations=500,
        stock_system=make_sys,
        where="p001",
    )
    assert used_fallback is True
    e_kj, max_f = engine.check_minimized_state(sim, where="p001")
    assert e_kj < 1.0
    assert max_f < 10.0
    pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
    assert pos.value_in_unit(unit.nanometer)[0][0] == pytest.approx(0.2, abs=1e-3)


def test_check_minimized_state_raises_clear_diagnostics():
    import openmm.app as app

    top = app.Topology()
    res = top.addResidue("CHL", top.addChain())
    top.addAtom("H152", app.element.hydrogen, res)

    s = openmm.System()
    s.addParticle(1.0)
    f = openmm.CustomExternalForce("50000*(x^2 + y^2 + z^2)")
    f.addParticle(0, [])
    s.addForce(f)

    sim = app.Simulation(
        top,
        s,
        openmm.VerletIntegrator(0.001 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim.context.setPositions([openmm.Vec3(1.0, 0.0, 0.0)] * unit.nanometer)
    with pytest.raises(
        engine.MinimizationError, match=r"\[p001\].*max\|F\|.*CHL1:H152"
    ):
        engine.check_minimized_state(sim, energy_limit=0.0, where="p001")

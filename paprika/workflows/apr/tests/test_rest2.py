"""REST2 ramp: scaling, dU/ds, schedule, analysis quadrature (CPU/Reference)."""

import math

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from paprika.workflows.apr import rest2
from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.apr.tests import rest2_toy as T


def _cfg(**kw):
    base = dict(h1="A", h2="B", h3="C", platform="Reference")
    base.update(kw)
    return Config(**base)


@pytest.fixture(params=[False, True], ids=["nodisp", "dispcorr"])
def toy(request):
    return T.toy_system(dispersion=request.param)


def test_s1_reproduces_unmodified_system(toy):
    system, top, pos = toy
    scaled = T.copy_system(system)
    counts = rest2.apply_rest2(scaled, T.GUEST)
    assert counts == {"charges": 4, "epsilons": 4, "exceptions": 1, "torsions": 3}
    c0, c1 = T.context(system, pos), T.context(scaled, pos)
    e0, e1 = T.energy(c0), T.energy(c1)
    assert abs(e1 - e0) <= 1e-10 * abs(e0)
    assert np.abs(T.forces(c1) - T.forces(c0)).max() < 1e-8
    # and after a round trip through another s
    rest2.set_scale(c1, 0.5)
    rest2.set_scale(c1, 1.0)
    assert abs(T.energy(c1) - e0) <= 1e-10 * abs(e0)


def test_offsets_match_explicit_scaling_except_dispersion_constant(toy):
    """Offsets reproduce explicit REST2 scaling of the parameters exactly
    (forces always; energy up to the dispersion-correction constant, which
    OpenMM evaluates from the default offsets, i.e. at s = 1)."""
    system, top, pos = toy
    scaled = T.copy_system(system)
    rest2.apply_rest2(scaled, T.GUEST)
    c = T.context(scaled, pos)
    for s in (0.8, 0.5):
        rest2.set_scale(c, s)
        ex = T.context(T.explicitly_scaled(system, T.GUEST, s), pos)
        assert np.abs(T.forces(c) - T.forces(ex)).max() < 1e-8
        dE = T.energy(c) - T.energy(ex)
        if not system.getForce(0).getUseDispersionCorrection():
            assert abs(dE) < 1e-8
        else:
            # constant offset = E_disp(s=1) - E_disp(s); position independent
            assert dE != 0.0
            pos2 = pos * 1.0
            pos2[0] = pos2[0] + openmm.Vec3(0.01, 0, 0) * unit.nanometer
            c.setPositions(pos2)
            ex.setPositions(pos2)
            assert abs((T.energy(c) - T.energy(ex)) - dE) < 1e-8
            c.setPositions(pos)


def _fit_form(system, pos):
    """Coefficients (U_gg, U_ge, U_rest) of U(s) = s U_gg + sqrt(s) U_ge + U_rest
    for the offset system, from three scales."""
    scaled = T.copy_system(system)
    rest2.apply_rest2(scaled, T.GUEST)
    c = T.context(scaled, pos)
    pts = (1.0, 0.5, 0.25)
    U = []
    for s in pts:
        rest2.set_scale(c, s)
        U.append(T.energy(c))
    A = np.array([[s, math.sqrt(s), 1.0] for s in pts])
    return np.linalg.solve(A, U), c


def test_energy_has_rest2_form_and_fd_matches_analytic(toy):
    system, top, pos = toy
    coef, c = _fit_form(system, pos)
    for s in (0.9, 0.7, 0.4):
        rest2.set_scale(c, s)
        pred = coef @ [s, math.sqrt(s), 1.0]
        assert abs(T.energy(c) - pred) < 1e-7 * max(1.0, abs(pred))
    for s in (1.0, 0.75, 0.5):
        rest2.set_scale(c, s)
        analytic = coef[0] + coef[1] / (2.0 * math.sqrt(s))
        fd = rest2.duds(c, s)
        # truncation error bound (delta^2/16) s^-5/2 |U_ge| plus round-off
        bound = rest2.DELTA**2 / 16.0 * s**-2.5 * abs(coef[1]) * 1.01 + 1e-6
        assert abs(fd - analytic) < bound
        assert rest2.get_scale(c) == pytest.approx(s)  # context restored


def test_delta_choice_error_scales_as_delta_squared():
    system, top, pos = T.toy_system(dispersion=False)
    coef, c = _fit_form(system, pos)
    s = 0.6
    rest2.set_scale(c, s)
    analytic = coef[0] + coef[1] / (2.0 * math.sqrt(s))
    errs = [abs(rest2.duds(c, s, d) - analytic) for d in (0.04, 0.02, 0.01)]
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.05)
    assert errs[1] / errs[2] == pytest.approx(4.0, rel=0.05)
    # at the chosen delta the error is < 1e-4 of the derivative itself
    assert errs[2] < 1e-4 * abs(analytic)


def test_reporter_does_not_perturb_dynamics(tmp_path):
    """Evaluating U(s±δ) at frames must leave the trajectory bit-identical."""
    import openmm.app as app

    def run(with_reporter):
        system, top, pos = T.toy_system(dispersion=True)
        rest2.apply_rest2(system, T.GUEST)
        integ = openmm.LangevinMiddleIntegrator(300, 5.0, 0.001)
        integ.setRandomNumberSeed(1234)
        sim = app.Simulation(
            top, system, integ, openmm.Platform.getPlatformByName("Reference")
        )
        sim.context.setPositions(pos)
        rest2.set_scale(sim.context, 0.6)
        sim.context.setVelocitiesToTemperature(300, 99)
        rep = None
        if with_reporter:
            rep = rest2.Rest2Reporter(tmp_path / "d.dat", 10, 0.6, rest2.DELTA, False)
            sim.reporters.append(rep)
        sim.step(50)
        if rep:
            rep.close()
        st = sim.context.getState(getPositions=True, getVelocities=True)
        return (
            st.getPositions(asNumpy=True)._value,
            st.getVelocities(asNumpy=True)._value,
        )

    p0, v0 = run(False)
    p1, v1 = run(True)
    assert np.array_equal(p0, p1) and np.array_equal(v0, v1)
    assert len((tmp_path / "d.dat").read_text().split()) == 5


# ── schedule / validation ────────────────────────────────────────────────────


def test_default_schedule_ramps():
    cfg = _cfg(rest2=True, r0=6.0, r1=24.0, pull_offset=0.4, pull_schedule=None)
    assert cfg.rest2_spacing == "linear-sqrt-s"
    assert cfg.rest2_max_temp_K == "auto"

    # Default (n_hot=None falls back to T_phys = 580 K, linear-sqrt-s spacing)
    s = cfg.rest2_scales()
    temps = [300.0 / x for x in s]
    assert len(s) == 46
    assert temps[:6] == pytest.approx(
        [300.0, 336.8, 380.7, 433.9, 499.0, 580.0], abs=0.1
    )
    assert temps[-6:] == pytest.approx(
        [580.0, 499.0, 433.9, 380.7, 336.8, 300.0], abs=0.1
    )
    assert all(t == pytest.approx(580.0) for t in temps[5:-5])
    # Constant Δ√s across all 5 ramp rungs
    dsqrt = np.diff(np.sqrt(s[:6]))
    assert np.allclose(dsqrt, dsqrt[0])
    assert s[0] == 1.0 and s[-1] == 1.0
    assert _cfg(rest2=False).rest2_scales() is None


def test_auto_t_max_two_ceiling():
    cfg = _cfg(rest2=True, r0=6.0, r1=24.0, pull_offset=0.4, pull_schedule=None)
    # Small/medium guests hit the T_phys = 580 K pose-stability ceiling
    assert cfg.rest2_t_max(n_hot=20) == pytest.approx(580.0)
    assert cfg.rest2_t_max(n_hot=40) == pytest.approx(580.0)
    # Larger guests hit the exchange-budget ceiling T_exch < 580 K
    assert cfg.rest2_t_max(n_hot=74) == pytest.approx(480.0, abs=0.2)
    assert cfg.rest2_t_max(n_hot=150) == pytest.approx(412.4, abs=0.2)
    s74 = cfg.rest2_scales(n_hot=74)
    assert 300.0 / s74[5] == pytest.approx(480.0, abs=0.2)
    dsqrt = np.diff(np.sqrt(s74[:6]))
    assert np.allclose(dsqrt, dsqrt[0])


def test_legacy_geom_T_and_explicit_t_max():
    cfg = _cfg(
        rest2=True,
        rest2_max_temp_K=600.0,
        rest2_spacing="geom-T",
        r0=6.0,
        r1=24.0,
        pull_offset=0.4,
        pull_schedule=None,
    )
    s = cfg.rest2_scales(n_hot=74)  # explicit float ignores n_hot
    temps = [300.0 / x for x in s]
    assert temps[:6] == pytest.approx(
        [300.0, 344.6, 395.9, 454.7, 522.3, 600.0], abs=0.1
    )
    assert temps[-6:] == pytest.approx(
        [600.0, 522.3, 454.7, 395.9, 344.6, 300.0], abs=0.1
    )
    assert all(t == pytest.approx(600.0) for t in temps[5:-5])


def test_rest2_validation():
    _cfg(rest2=True, r0=6.0, r1=12.0, pull_offset=0.5, pull_schedule=None).validate()
    _cfg(
        rest2=True,
        rest2_max_temp_K="AUTO",
        rest2_spacing="linear-sqrt-s",
        r0=6.0,
        r1=12.0,
        pull_offset=0.5,
        pull_schedule=None,
    ).validate()
    with pytest.raises(ConfigError, match="needs >= 13 pull windows"):
        _cfg(
            rest2=True, r0=6.0, r1=11.5, pull_offset=0.5, pull_schedule=None
        ).validate()
    with pytest.raises(ConfigError, match="implicit"):
        _cfg(rest2=True, implicit=True, remd=False).validate()
    with pytest.raises(ConfigError, match="rest2_max_temp_K"):
        _cfg(rest2=True, rest2_max_temp_K=300.0).validate()
    with pytest.raises(ConfigError, match="rest2_max_temp_K"):
        _cfg(rest2=True, rest2_max_temp_K=True).validate()
    with pytest.raises(ConfigError, match="rest2_max_temp_K"):
        _cfg(rest2=True, rest2_max_temp_K="fast").validate()
    with pytest.raises(ConfigError, match="rest2_max_temp_K"):
        _cfg(rest2=True, rest2_max_temp_K=float("nan")).validate()
    with pytest.raises(ConfigError, match="rest2_spacing"):
        _cfg(rest2=True, rest2_spacing="linear-s").validate()
    with pytest.raises(ConfigError, match="rest2_ramp_windows"):
        _cfg(rest2=True, rest2_ramp_windows=0).validate()
    with pytest.raises(ConfigError, match="rest2 must be"):
        _cfg(rest2="yes").validate()


# ── analysis quadrature ──────────────────────────────────────────────────────


def _fake_window(d, s, values):
    d.mkdir(parents=True)
    rest2.write_meta(d, s, 300.0, {})
    (d / rest2.DUDS).write_text("".join(f"{v}\n" for v in values))


def test_rest2_work_trapezoid_and_sem(tmp_path):
    s = [1.0, 0.8, 0.5, 0.5, 0.8, 1.0]
    rng = np.random.default_rng(0)
    names = [f"p{i:03d}" for i in range(len(s))]
    means = [-10.0, -12.0, -15.0, -14.0, -6.0, -5.0]
    for n, si, m in zip(names, s, means):
        _fake_window(tmp_path / n, si, m + rng.normal(0, 1.0, 200))
    res = rest2.rest2_work(tmp_path, names)
    w = rest2.trapezoid_weights(np.array(s))
    assert w.sum() == pytest.approx(0.0)  # closed loop in s
    # the plateau segment (p002-p003, ds = 0) contributes nothing
    assert w == pytest.approx([-0.1, -0.25, -0.15, 0.15, 0.25, 0.1])
    exact = float(np.dot(w, res["mean_duds"]))
    assert res["W"] == pytest.approx(exact)
    expected_sem = np.sqrt(np.sum((w * np.array(res["sem_duds"])) ** 2))
    assert res["sem"] == pytest.approx(expected_sem)
    # W ≈ ∫ with the true means
    assert res["W"] == pytest.approx(np.dot(w, means), abs=4 * res["sem"])


def test_rest2_work_requires_data(tmp_path):
    _fake_window(tmp_path / "p000", 1.0, [1.0] * 10)
    (tmp_path / "p001").mkdir()
    rest2.write_meta(tmp_path / "p001", 0.5, 300.0, {})
    with pytest.raises(rest2.Rest2Error, match="no dU/ds data"):
        rest2.rest2_work(tmp_path, ["p000", "p001"])
    with pytest.raises(rest2.Rest2Error, match="trajectory frames"):
        rest2.rest2_work(tmp_path, ["p000"], frames=lambda d: 9)


def test_truncate_drops_partial_record(tmp_path):
    p = tmp_path / rest2.DUDS
    p.write_text("1.0\n2.0\n3.0\n4.")
    assert rest2.duds_count(tmp_path) == 3
    rest2.truncate_duds(tmp_path, 2)
    assert p.read_text() == "1.0\n2.0\n"
    with pytest.raises(rest2.Rest2Error):
        rest2.truncate_duds(tmp_path, 5)


def test_pull_free_energy_with_rest2_ramp_matches_unscaled():
    """Fast (deterministic-seed) version of the scratch validation: the toy pull
    ΔG with the REST2 ramp + W_rest2 equals the unscaled pull ΔG within error,
    and dropping W_rest2 is detectably wrong."""
    from paprika.workflows.apr.tests import rest2_pull_toy as P

    r = P.compute(n_windows=19, n_samples=600, n_equil=2000, seed=11, host_q=0.5)
    err = math.hypot(r["sem_off"], r["sem_on"])
    assert abs(r["dG_on"] - r["dG_off"]) < 3.0 * err
    err_now = math.hypot(r["sem_off"], r["sem_on_noW"])
    assert abs(r["dG_on_noW"] - r["dG_off"]) > 6.0 * err_now
    assert r["W_rest2"] > 10.0 * r["sem_W"]


def test_analysis_rest2_term_from_disk(tmp_path, monkeypatch):
    """_rest2_for_tag reads rest2.json / rest2_duds.dat (not the config),
    checks frame counts, and raises when REST2 data is missing."""
    import types

    import paprika.restraints.restraints as pr
    from paprika.workflows.apr import analysis

    names = [f"p{i:03d}" for i in range(9)]
    monkeypatch.setattr(pr, "create_window_list", lambda g: ["a000"] + names)
    monkeypatch.setattr(analysis, "dcd_frame_count", lambda p: 50)
    T = types.SimpleNamespace(windows_dir=tmp_path)
    cfg = _cfg(
        rest2=True,
        rest2_ramp_windows=3,
        r0=6.0,
        r1=10.0,
        pull_offset=0.5,
        pull_schedule=None,
    )
    with pytest.raises(RuntimeError, match="built without REST2"):
        analysis._rest2_for_tag(cfg, T, None, "ud")
    s = cfg.rest2_scales()
    for n, si in zip(names, s):
        _fake_window(tmp_path / n, si, np.full(50, -10.0 * si))
    res = analysis._rest2_for_tag(_cfg(rest2=False), T, None, "ud")  # config says off
    w = rest2.trapezoid_weights(np.array(s))
    assert res["W"] == pytest.approx(float(np.dot(w, -10.0 * np.array(s))))
    (tmp_path / "p004" / rest2.DUDS).unlink()
    with pytest.raises(rest2.Rest2Error, match="no dU/ds data"):
        analysis._rest2_for_tag(cfg, T, None, "ud")

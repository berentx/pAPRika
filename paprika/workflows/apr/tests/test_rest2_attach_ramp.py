"""rest2_ramp_phase: attach — REST2 up-ramp over the attach windows of the
REMD ladder (a000 at s = 1 ... p000 at s_min), the pull plateau from p000, the
unchanged ramp-down; REMD exchange energies and dU/ds on the attach windows;
fe_rest2 integrated over attach + pull (CPU / Reference)."""

from __future__ import annotations

import json
import math
import types

import numpy as np
import openmm
import pytest

from paprika.workflows.apr import remd, rest2, run
from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.apr.system import rest2_ladder_scales
from paprika.workflows.apr.tests import remd_toy

pytestmark = pytest.mark.filterwarnings("ignore")


def _cfg(**kw):
    base = dict(h1="A", h2="B", h3="C", platform="Reference")
    base.update(kw)
    return Config(**base)


def _fake_window(d, s, values):
    d.mkdir(parents=True)
    rest2.write_meta(d, s, 300.0, {})
    (d / rest2.DUDS).write_text("".join(f"{v}\n" for v in values))


# ── Schedule ─────────────────────────────────────────────────────────────────


def test_default_is_pull_and_unchanged():
    a = _cfg()
    b = _cfg(rest2_ramp_phase="pull")
    assert a.rest2_ramp_phase == "pull"
    assert a.rest2_scales(n_hot=74) == b.rest2_scales(n_hot=74)
    assert a.rest2_attach_scales(9, n_hot=74) is None
    assert not a.rest2_attach_ramp()
    # explicit expectation of the stock rule (p000 at 1, 5-rung up-ramp)
    s = a.rest2_scales(n_hot=74)
    assert s[0] == 1.0 and s[-1] == 1.0
    assert s[5] == pytest.approx(min(s))


@pytest.mark.parametrize("spacing", ["linear-sqrt-s", "geom-T"])
def test_attach_ramp_ladder(spacing):
    pull_mode = _cfg(rest2_spacing=spacing)
    cfg = _cfg(rest2_ramp_phase="attach", rest2_spacing=spacing)
    cfg.validate()
    n_hot, n_a = 74, 9
    s_min = 300.0 / cfg.rest2_t_max(n_hot=n_hot)
    # same T_max / s_min as the pull-ramp control (auto keyed to ramp windows)
    assert s_min == pytest.approx(300.0 / pull_mode.rest2_t_max(n_hot=n_hot))
    if spacing == "linear-sqrt-s":
        assert s_min == pytest.approx(0.6249, abs=1e-3)  # 480 K for 74 atoms
    a = cfg.rest2_attach_scales(n_a, n_hot=n_hot)
    p = cfg.rest2_scales(n_hot=n_hot)
    p_ctrl = pull_mode.rest2_scales(n_hot=n_hot)
    assert len(a) == n_a and a[0] == 1.0
    assert p[0] == pytest.approx(s_min)
    full = np.array(a + [p[0]])
    assert np.all(np.diff(full) < 0)  # monotone heating across attach
    if spacing == "linear-sqrt-s":
        d = np.diff(np.sqrt(full))
        assert np.allclose(d, d[0])  # constant Δ√s over the 9 attach intervals
        assert d[0] == pytest.approx(-(1 - math.sqrt(s_min)) / n_a)
    else:
        lt = np.log(300.0 / full)
        assert np.allclose(np.diff(lt), np.diff(lt)[0])
    # plateau from p000 up to the stock ramp-down, which is unchanged
    n = cfg.rest2_ramp_windows
    assert all(x == pytest.approx(s_min) for x in p[: len(p) - n])
    assert p[-(n + 1) :] == pytest.approx(p_ctrl[-(n + 1) :])
    assert p[-1] == 1.0
    # ladder dict in window order, s = 1 at both ends (closed path)
    wl = [f"a{i:03d}" for i in range(n_a)] + [f"p{i:03d}" for i in range(len(p))]
    wl += ["r001", "r002"]
    lad = rest2_ladder_scales(cfg, wl, n_hot)
    assert list(lad) == wl[:-2]
    v = list(lad.values())
    assert v[0] == 1.0 and v[-1] == 1.0
    assert rest2_ladder_scales(pull_mode, wl, n_hot) == dict(
        zip([w for w in wl if w[0] == "p"], p_ctrl)
    )


def test_attach_ramp_validation():
    with pytest.raises(ConfigError, match="rest2_ramp_phase must be one of"):
        _cfg(rest2_ramp_phase="release").validate()
    with pytest.raises(ConfigError, match="shared attach phase"):
        _cfg(
            rest2_ramp_phase="attach",
            tags=["uu", "ud"],
            share_phases={"attach": {"ud": "uu"}},
        ).validate()
    with pytest.raises(ConfigError, match="needs >= 6 pull windows"):
        _cfg(
            rest2_ramp_phase="attach",
            r0=6.0,
            r1=8.0,
            pull_offset=0.5,
            pull_schedule=None,
        ).validate()
    # rest2 off: the option is inert
    c = _cfg(rest2=False, rest2_ramp_phase="attach")
    c.validate()
    assert c.rest2_attach_scales(9) is None


# ── REMD ladder with REST2 on the attach windows ─────────────────────────────

A_SCALES = [1.0, 0.84]
P_SCALES = [0.7, 0.7, 0.7, 0.8, 1.0]


@pytest.fixture
def attach_ladder(tmp_path):
    info = remd_toy.make_ladder(
        tmp_path,
        rest2_on=True,
        wall=True,
        torsion=False,
        attach_scales=A_SCALES,
        pull_scales=P_SCALES,
    )
    info["ladder_windows"] = [w for w in info["windows"] if w[0] in "ap"]
    return info


def test_ladder_states_carry_attach_scales_and_verify(attach_ladder):
    dirs = [attach_ladder["dir"] / w for w in attach_ladder["ladder_windows"]]
    lad = remd.build_ladder(dirs, remd_toy.GUEST)
    assert lad.windows == ["a000", "a001", "p000", "p001", "p002", "p003", "p004"]
    np.testing.assert_allclose(lad.s, A_SCALES + P_SCALES)
    assert lad.rest2_window == [True] * 7
    assert lad.probes() == [1.0, pytest.approx(0.85), pytest.approx(0.7)]
    rng = np.random.default_rng(5)
    pos = [
        remd_toy.perturbed(attach_ladder["struct"], w, rng) for w in ("a000", "p004")
    ]
    remd.verify_ladder(lad, pos)


def test_exchange_energies_include_rest2_between_attach_windows(attach_ladder):
    """u(x, j) from restraints + 3-probe REST2 decomposition == β U_j(x) from
    each window's own system.xml at its own s (up to one constant)."""
    wdir = attach_ladder["dir"]
    dirs = [wdir / w for w in attach_ladder["ladder_windows"]]
    lad = remd.build_ladder(dirs, remd_toy.GUEST)
    tmpl = openmm.XmlSerializer.deserialize(lad.template_xml)
    plat = openmm.Platform.getPlatformByName("Reference")
    ctx = openmm.Context(tmpl, openmm.VerletIntegrator(0.001), plat)
    beta = 1.0 / (remd.KB_KJ_PER_MOL_K * 300.0)
    rng = np.random.default_rng(7)
    for w0 in ("a000", "a001", "p000"):
        x = remd_toy.perturbed(attach_ladder["struct"], w0, rng, sigma_ang=0.2)
        ctx.setPositions(x)
        remd.apply_state(ctx, lad, 0)
        es = []
        for s in lad.probes():
            rest2.set_scale(ctx, s)
            es.append(ctx.getState(getEnergy=True).getPotentialEnergy()._value)
        ugg, uge = remd.rest2_decompose(lad.probes(), es)
        u = remd.reduced_potentials(lad, beta, x, ugg, uge)
        direct = []
        for d, m in zip(dirs, lad.s):
            sysk = openmm.XmlSerializer.deserialize((d / "system.xml").read_text())
            c = openmm.Context(sysk, openmm.VerletIntegrator(0.001), plat)
            c.setPositions(x)
            rest2.set_scale(c, float(m))
            direct.append(beta * c.getState(getEnergy=True).getPotentialEnergy()._value)
        direct = np.array(direct)
        np.testing.assert_allclose(u - u[0], direct - direct[0], atol=1e-6, rtol=1e-8)
        # the a000 -> a001 difference really contains the REST2 part
        r_only = remd.restraint_energies(lad.terms, remd.term_cvs(lad.terms, x))
        d_r2 = (lad.s[1] - lad.s[0]) * ugg + (math.sqrt(lad.s[1]) - 1.0) * uge
        assert abs(d_r2) > 1e-3
        assert (u[1] - u[0]) == pytest.approx(beta * (r_only[1] - r_only[0] + d_r2))


def _rcfg(**kw):
    base = dict(
        h1="A",
        h2="B",
        h3="C",
        platform="Reference",
        use_hmr=False,
        rest2=True,
        rest2_ramp_phase="attach",
        remd=True,
        remd_cycle_ps=5.0,
        checkpoint_ps=20.0,
        tags=[remd_toy.TAG],
        mps_per_gpu=4,
    )
    base.update(kw)
    return Config(**base)


def test_remd_writes_duds_on_attach_windows(attach_ladder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wdir = attach_ladder["dir"]
    cfg = _rcfg()
    remd.run_tag_remd(cfg, remd_toy.TAG, ns=0.03, backend="inline")
    for w in attach_ladder["ladder_windows"]:
        d = wdir / w
        x = rest2.load_duds(d)
        assert len(x) == 3 == run.completed_frames(d), w
        assert np.all(np.isfinite(x))
    # non-REMD runner on an attach window: applies its s, appends dU/ds
    run._run_production(_rcfg(remd=False), wdir / "a001", 0.05, None)
    assert rest2.duds_count(wdir / "a001") == 5
    # the config check catches a mismatch between config and attach windows
    with pytest.raises(RuntimeError, match="rest2_ramp_phase"):
        run._run_production(
            _rcfg(remd=False, rest2_ramp_phase="pull"), wdir / "a001", 0.06, None
        )


# ── fe_rest2 over attach + pull ──────────────────────────────────────────────


def _setup_disk(tmp_path, monkeypatch, a_s, p_s, g):
    import paprika.restraints.restraints as pr
    from paprika.workflows.apr import analysis

    a = [f"a{i:03d}" for i in range(len(a_s))]
    p = [f"p{i:03d}" for i in range(len(p_s))]
    monkeypatch.setattr(pr, "create_window_list", lambda _g: a + p + ["r001"])
    monkeypatch.setattr(analysis, "dcd_frame_count", lambda _p: 40)
    for n, s in zip(a + p, list(a_s) + list(p_s)):
        _fake_window(tmp_path / n, s, np.full(40, g(s)))
    return analysis, types.SimpleNamespace(windows_dir=tmp_path), a, p


def test_fe_rest2_integrates_attach_and_pull(tmp_path, monkeypatch):
    cfg = _cfg(
        rest2_ramp_phase="attach",
        rest2_ramp_windows=3,
        r0=6.0,
        r1=10.0,
        pull_offset=0.5,
        pull_schedule=None,
    )
    a_s = cfg.rest2_attach_scales(4, n_hot=74)
    p_s = cfg.rest2_scales(n_hot=74)

    def g(s):  # <dU/ds> of the form U = s Ugg + sqrt(s) Uge: Ugg + Uge / 2 sqrt s
        return -20.0 + 8.0 / (2.0 * math.sqrt(s))

    analysis, T, a, p = _setup_disk(tmp_path, monkeypatch, a_s, p_s, g)
    res = analysis._rest2_for_tag(cfg, T, None, "ud")
    s_all = np.array(a_s + p_s)
    assert res["windows"] == a + p
    np.testing.assert_allclose(res["s"], s_all)
    w = rest2.trapezoid_weights(s_all)
    assert w.sum() == pytest.approx(0.0)
    assert res["W"] == pytest.approx(float(np.dot(w, [g(x) for x in s_all])))
    # if <dU/ds> depends on s only, the closed loop in s gives ~0 (exactly
    # the quadrature mismatch of the two legs), while each leg is large
    assert abs(res["W_attach"]) > 1.0
    assert res["W_attach"] + res["W_pull"] == pytest.approx(res["W"])
    exact_leg = (-20.0 * (s_all[len(a)] - 1.0)) + 8.0 * (math.sqrt(s_all[len(a)]) - 1.0)
    assert res["W_attach"] == pytest.approx(exact_leg, abs=0.02)
    assert abs(res["W"]) < 0.05
    # attach windows' s must be present on disk when the config asks for them
    for n in a:
        (tmp_path / n / rest2.META).unlink()
    with pytest.raises(RuntimeError, match="attach windows have no"):
        analysis._rest2_for_tag(cfg, T, None, "ud")


def test_fe_rest2_rejects_open_path_and_partial_attach(tmp_path, monkeypatch):
    cfg = _cfg(rest2_ramp_phase="attach")
    analysis, T, a, p = _setup_disk(
        tmp_path, monkeypatch, [0.9, 0.8], [0.7, 0.8, 1.0], lambda s: -1.0
    )
    with pytest.raises(RuntimeError, match="path not closed"):
        analysis._rest2_for_tag(cfg, T, None, "ud")
    (tmp_path / "a001" / rest2.META).unlink()
    with pytest.raises(RuntimeError, match="metadata missing for attach"):
        analysis._rest2_for_tag(cfg, T, None, "ud")


def test_stock_analysis_ignores_unscaled_attach(tmp_path, monkeypatch):
    """Pull-ramp windows on disk (no attach rest2.json): only pull is
    integrated, as before."""
    cfg = _cfg(
        rest2_ramp_windows=1, r0=6.0, r1=7.0, pull_offset=0.5, pull_schedule=None
    )
    p_s = cfg.rest2_scales(n_hot=74)
    import paprika.restraints.restraints as pr
    from paprika.workflows.apr import analysis

    p = [f"p{i:03d}" for i in range(len(p_s))]
    (tmp_path / "a000").mkdir()
    monkeypatch.setattr(pr, "create_window_list", lambda _g: ["a000"] + p)
    monkeypatch.setattr(analysis, "dcd_frame_count", lambda _p: 40)
    for n, s in zip(p, p_s):
        _fake_window(tmp_path / n, s, np.full(40, -3.0 * s))
    res = analysis._rest2_for_tag(
        cfg, types.SimpleNamespace(windows_dir=tmp_path), None, "ud"
    )
    assert res["windows"] == p and "W_attach" not in res
    json.dumps(res)

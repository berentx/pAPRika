"""Config loading/validation, tag/anchor truth table, pull schedule and the
single host-conformational gate."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from paprika.workflows.apr import run
from paprika.workflows.apr.build import get_tag_anchors, signed_d0
from paprika.workflows.apr.config import TAGS, Config, ConfigError, load_config
from paprika.workflows.apr.paths import DATA_DIR, paths

ANCHORS = {"h1": "C1", "h2": "C13", "h3": "C25"}


def _write(tmp_path, d, name="config.yml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d))
    return p


# ── loading ──────────────────────────────────────────────────────────────────


def test_unknown_keys_rejected_and_listed(tmp_path):
    p = _write(tmp_path, {**ANCHORS, "smd_velocity_nm_per_ns": 0.5, "name": "x"})
    with pytest.raises(ConfigError) as e:
        load_config(p)
    assert "name" in str(e.value) and "smd_velocity_nm_per_ns" in str(e.value)


def test_internal_field_is_not_a_yaml_key(tmp_path):
    with pytest.raises(ConfigError, match="config_dir"):
        load_config(_write(tmp_path, {**ANCHORS, "config_dir": "/x"}))


@pytest.mark.parametrize("missing", ["h1", "h2", "h3"])
def test_missing_host_anchor_is_an_error(tmp_path, missing):
    d = dict(ANCHORS)
    d.pop(missing)
    with pytest.raises(ConfigError, match=missing):
        load_config(_write(tmp_path, d))


def test_template_has_every_key_with_default_values():
    data = yaml.safe_load((DATA_DIR / "config_template.yml").read_text())
    assert sorted(data) == sorted(Config.yaml_keys())
    defaults = Config()
    for k, v in data.items():
        assert v == getattr(defaults, k), k


@pytest.mark.parametrize(
    "extra, msg",
    [
        ({"host_fc_flat_width": 5.0}, "host_fc_flat_width"),
        (
            {
                "pull_schedule": [
                    {"r_start": 6.0, "r_end": 8.0, "delta": 0.5, "k_dist": 10.0},
                    {"r_start": 8.0, "r_end": 10.0, "delta": 1.0, "k_dist": 6.0},
                ]
            },
            "non-uniform",
        ),
        (
            {"pull_schedule": [{"r_start": 7.0, "r_end": 8.0, "delta": 0.5}]},
            "start at r0",
        ),
        (
            {
                "pull_schedule": [
                    {"r_start": 6.0, "r_end": 8.0, "delta": 0.5},
                    {"r_start": 9.0, "r_end": 10.0, "delta": 0.5},
                ]
            },
            "contiguous",
        ),
        ({"share_phases": {"pull": {"ud": "uu"}}}, "cannot be shared"),
        ({"tags": ["xx"]}, "unknown tag"),
        ({"platform": "Metal"}, "platform"),
    ],
)
def test_rejected_options(tmp_path, extra, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(_write(tmp_path, {**ANCHORS, **extra}))


def test_share_phases_default_is_empty():
    assert Config().share_phases == {}


def test_relative_inputs_resolve_against_config_dir(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    p = _write(proj, {**ANCHORS, "host": "in/h.sdf", "host_mol2": "/abs/h.mol2"})
    elsewhere = tmp_path / "run"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg = load_config(p)
    assert cfg.input_path(cfg.host) == (proj / "in/h.sdf").resolve()
    assert cfg.input_path(cfg.host_mol2) == Path("/abs/h.mol2")
    P = paths(cfg)
    assert P.complex_pdb == (proj / "complex.pdb").resolve()
    assert P.root == elsewhere.resolve()  # outputs stay in the cwd
    # survives the round trip to dispatch workers
    assert Config.from_dict(cfg.to_dict()).input_path("x") == (proj / "x").resolve()


# ── tags / anchors ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "tag, expected, d0",
    [
        ("uu", ("A", "B"), -6.0),
        ("ud", ("B", "A"), +6.0),
        ("du", ("B", "A"), -6.0),
        ("dd", ("A", "B"), +6.0),
        ("single", ("A", "B"), -6.0),
    ],
)
def test_tag_anchor_truth_table(tag, expected, d0):
    cfg = Config(g1="A", g2="B", d0_ang=6.0, **ANCHORS)
    assert get_tag_anchors(cfg, tag) == expected
    assert signed_d0(cfg, tag) == d0
    # G1 is swapped iff exactly one of {flipped pose, d0 > 0}
    swap = TAGS[tag]["flip_guest"] ^ (TAGS[tag]["d0_sign"] > 0)
    assert (expected == ("B", "A")) == swap


def test_single_tag_is_unflipped():
    assert TAGS["single"] == {"flip_guest": False, "d0_sign": -1}


# ── pull schedule ────────────────────────────────────────────────────────────


def test_uniform_pull_distances():
    cfg = Config(r0=6.0, r1=8.0, pull_offset=0.5, pull_schedule=None, **ANCHORS)
    np.testing.assert_allclose(cfg.pull_distances(), [6.0, 6.5, 7.0, 7.5, 8.0])
    assert cfg.max_pull_distance() == 8.0


def test_pull_schedule_distances():
    cfg = Config(
        r0=6.0,
        r1=99.0,
        k_dist=6.0,
        rest2=False,
        pull_schedule=[
            {"r_start": 6.0, "r_end": 7.0, "delta": 0.25},
            {"r_start": 7.0, "r_end": 9.0, "delta": 1.0, "k_dist": 6.0},
        ],
        **ANCHORS,
    )
    cfg.validate()
    np.testing.assert_allclose(cfg.pull_distances(), [6.0, 6.25, 6.5, 6.75, 7.0, 8.0])
    # r1 is ignored with a schedule; box sizing uses the last target
    assert cfg.max_pull_distance() == 8.0


# ── the single host-conformational gate ─────────────────────────────────────


def test_host_conf_gate_is_the_explicit_flag():
    # on by default; explicitly disabling turns it off even with host_fc > 0
    assert Config(**ANCHORS).has_host_conformational()
    assert not Config(host_conformational=False, **ANCHORS).has_host_conformational()
    with pytest.raises(ConfigError, match="host_fc > 0"):
        Config(host_conformational=True, host_fc=0.0, **ANCHORS).validate()
    Config(host_conformational=True, **ANCHORS).validate()


@pytest.mark.parametrize("host_conf, expect_release", [(False, False), (True, True)])
def test_release_windows_dispatched_iff_host_conformational(
    tmp_path, monkeypatch, host_conf, expect_release
):
    monkeypatch.chdir(tmp_path)
    for w in ("a000", "p000", "r001"):
        d = tmp_path / "single" / "windows" / w
        d.mkdir(parents=True)
        (d / "system.xml").write_text("<System/>")
    cfg = Config(tags=["single"], host_conformational=host_conf, **ANCHORS)
    jobs = run._enumerate_jobs(cfg, ["single"], "all", 1.0)
    names = [w for _, w, _ in jobs]
    assert ("r001" in names) == expect_release
    assert "a000" in names and "p000" in names


def test_enumerate_unknown_window_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "single" / "windows" / "a000").mkdir(parents=True)
    cfg = Config(tags=["single"], **ANCHORS)
    with pytest.raises(RuntimeError, match="matched nothing"):
        run._enumerate_jobs(cfg, ["single"], "p123", 1.0)


def _windows(tmp_path, names):
    for w in names:
        d = tmp_path / "single" / "windows" / w
        d.mkdir(parents=True)
        (d / "system.xml").write_text("<System/>")


def test_per_phase_ns_is_the_default_and_ns_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _windows(tmp_path, ["a000", "p000", "r001"])
    cfg = Config(
        tags=["single"],
        host_conformational=True,
        ns_attach=3.0,
        ns_pull=4.0,
        ns_release=0.5,
        **ANCHORS,
    )
    jobs = run._enumerate_jobs(cfg, ["single"], "all", None)
    assert {w: ns for _, w, ns in jobs} == {"a000": 3.0, "p000": 4.0, "r001": 0.5}
    jobs = run._enumerate_jobs(cfg, ["single"], "all", 7.0)
    assert {ns for _, _, ns in jobs} == {7.0}


@pytest.mark.parametrize("bad", [0, -1.0, "long", True])
def test_per_phase_ns_must_be_positive(bad):
    with pytest.raises(ConfigError, match="ns_release"):
        Config(ns_release=bad, **ANCHORS).validate()


def test_window_patterns_and_lists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _windows(tmp_path, ["a000", "a001", "p000", "p001", "p010"])
    cfg = Config(tags=["single"], **ANCHORS)

    def sel(f):
        return sorted(w for _, w, _ in run._enumerate_jobs(cfg, ["single"], f, 1.0))

    assert sel("p*") == ["p000", "p001", "p010"]
    assert sel("a001, p01?") == ["a001", "p010"]
    assert sel("p000,p000") == ["p000"]
    # every listed name / pattern must match something
    with pytest.raises(RuntimeError, match=r"\['r\*'\]"):
        sel("p000,r*")


# ── geometry / restraint keys ────────────────────────────────────────────────


def test_geometry_restraint_defaults():
    c = Config()
    assert c.host_axis == "principal"
    assert c.k_host_angle == 250.0
    assert c.k_angle == 100.0 and c.k_beta == 25.0
    assert c.beta_target == "auto" and c.beta_target_value() == "auto"


def test_window_setup_defaults():
    c = Config()
    assert c.r0 == 6.0 and c.r1 == 24.0 and c.pull_offset == 0.5
    assert c.pull_schedule == [
        {"r_start": 6.0, "r_end": 8.0, "delta": 0.40},
        {"r_start": 8.0, "r_end": 22.0, "delta": 0.50},
        {"r_start": 22.0, "r_end": 24.50, "delta": 0.45},
    ]
    assert len(c.attach_fractions.split()) == 10
    assert len(c.release_fractions.split()) == 10
    assert c.k_dist == 2.5
    assert c.host_conformational is True
    assert c.rest2 is True and c.rest2_ramp_windows == 5
    assert c.rest2_max_temp_K == "auto" and c.rest2_spacing == "linear-sqrt-s"
    assert c.shared_topology is True and c.remd is True and c.remd_cycle_ps == 2.0
    assert (c.ns_attach, c.ns_pull, c.ns_release) == (2.0, 5.0, 2.0)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("none", None),
        (None, None),
        (150, 150.0),
        (180.0, 180.0),
    ],
)
def test_beta_target_accepted(tmp_path, value, expected):
    cfg = load_config(_write(tmp_path, {**ANCHORS, "beta_target": value}))
    assert cfg.beta_target_value() == expected


@pytest.mark.parametrize(
    "extra, msg",
    [
        ({"host_axis": "z"}, "host_axis"),
        ({"k_host_angle": 0}, "k_host_angle"),
        ({"k_host_angle": -5.0}, "k_host_angle"),
        ({"k_beta": 0.0}, "k_beta"),
        ({"k_beta": True}, "k_beta"),
        ({"k_beta": "25"}, "k_beta"),
        ({"beta_target": True}, "beta_target"),
        ({"beta_target": 0}, "beta_target"),
        ({"beta_target": 181.0}, "beta_target"),
        ({"beta_target": -10}, "beta_target"),
        ({"beta_target": ".nan"}, "beta_target"),
        ({"beta_target": "fixed"}, "beta_target"),
        ({"beta_target": [180]}, "beta_target"),
    ],
)
def test_rejected_geometry_options(tmp_path, extra, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(_write(tmp_path, {**ANCHORS, **extra}))


def test_beta_target_nan_rejected():
    with pytest.raises(ConfigError, match="beta_target"):
        Config(**ANCHORS, beta_target=float("nan")).validate()


@pytest.mark.parametrize("wm", ["tip3p", "opc", "opc3", "tip4pew", "OPC"])
def test_water_model_accepted(wm):
    c = Config(**ANCHORS, water_model=wm)
    c.validate()
    assert c.water_model == wm


def test_water_model_unknown_rejected():
    with pytest.raises(ConfigError, match="water_model"):
        Config(**ANCHORS, water_model="spce").validate()

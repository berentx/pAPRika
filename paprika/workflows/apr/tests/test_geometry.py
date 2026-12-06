"""Build orientation (host principal axis), static host-orientation restraints
(k_host_angle, near-linear guard, equilibration), and the guest β (D1-G1-G2)
restraint (beta_target / k_beta) incl. the reference-state work."""

import logging
import math

import numpy as np
import openmm
import openmm.unit as unit
import parmed as pmd
import pytest

from paprika import analysis as apr_analysis
from paprika.workflows.apr import build, equil, windows
from paprika.workflows.apr.config import Config
from paprika.workflows.apr.restraints import (
    measure_angle,
    ref_state_restraints,
    setup_guest_restraints,
    setup_static_restraints,
)

ANCHORS = {"h1": "C0", "h2": "C4", "h3": "C8"}
N_RING = 12


def _rot(axis, deg):
    """Rotation matrix about `axis` by `deg` degrees."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.identity(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _complex(host_xyz, guest_xyz, rot=None, shift=(0.0, 0.0, 0.0)):
    """Host residue MOL (atoms C0..Cn) + guest LIG (O1, C4), optionally
    rigidly rotated and shifted."""
    s = pmd.Structure()
    for i in range(len(host_xyz)):
        s.add_atom(
            pmd.topologyobjects.Atom(name=f"C{i}", atomic_number=6, mass=12.0),
            "MOL",
            1,
        )
    for name, z in (("O1", 8), ("C4", 6)):
        s.add_atom(
            pmd.topologyobjects.Atom(name=name, atomic_number=z, mass=12.0), "LIG", 2
        )
    xyz = np.vstack([host_xyz, guest_xyz]).astype(float)
    if rot is not None:
        xyz = xyz @ rot.T
    s.coordinates = xyz + np.asarray(shift)
    return s


def _ring(radius=6.0, n=N_RING, pucker=0.3):
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z = pucker * np.cos(2 * phi)  # slightly non-planar, still a clear ring
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi), z])


def _guest(g1=(0.3, 0.0, -2.0), g2=(0.0, 0.5, 3.0)):
    return np.array([g1, g2], dtype=float)


def _xyz(s, resname, name):
    a = next(a for a in s.atoms if a.residue.name == resname and a.name == name)
    return np.array([a.xx, a.xy, a.xz])


def _host_axis_tilt_deg(cfg, s):
    axis, _, _ = build.host_principal_axis(cfg, s)
    return math.degrees(math.acos(min(1.0, abs(axis[2]))))


# ── host principal-axis orientation ──────────────────────────────────────────


@pytest.mark.parametrize("deg", [0.0, 25.0, 90.0, 140.0, 180.0])
def test_principal_axis_straightens_tilted_ring(deg):
    cfg = Config(**ANCHORS)
    s = _complex(_ring(), _guest(), rot=_rot([1, 2, 0.5], deg), shift=(3, -4, 7))
    s = build.orient_complex(cfg, s)
    assert _host_axis_tilt_deg(cfg, s) == pytest.approx(0.0, abs=1e-6)
    host = np.array([[a.xx, a.xy, a.xz] for a in s.atoms if a.residue.name == "MOL"])
    np.testing.assert_allclose(host.mean(0), 0.0, atol=1e-8)
    # cfg.g1 on −z, cfg.g2 on +z: (g2 − g1)·Z > 0
    assert _xyz(s, "LIG", "C4")[2] > _xyz(s, "LIG", "O1")[2]


def test_principal_axis_respects_guest_direction_sign():
    """Same host, guest reversed (g1 above g2 in the input) → the complex is
    turned over so cfg.g1 still ends on −z."""
    cfg = Config(**ANCHORS)
    s = _complex(_ring(), _guest(g1=(0, 0, 3.0), g2=(0.4, 0, -2.0)))
    s = build.orient_complex(cfg, s)
    assert _xyz(s, "LIG", "O1")[2] < 0 < _xyz(s, "LIG", "C4")[2]
    assert _host_axis_tilt_deg(cfg, s) == pytest.approx(0.0, abs=1e-6)


def test_principal_axis_keeps_guest_tilt_unlike_guest_mode():
    """The guest axis is tilted 20° from the ring normal: principal keeps the
    ring on Z (guest tilted); guest mode puts the guest on Z (ring tilted)."""
    g = np.array([[0, 0, -2.0], [0, 0, 3.0]]) @ _rot([1, 0, 0], 20.0).T
    cfg_p = Config(**ANCHORS, host_axis="principal")
    cfg_g = Config(**ANCHORS, host_axis="guest")
    sp = build.orient_complex(cfg_p, _complex(_ring(pucker=0.0), g))
    sg = build.orient_complex(cfg_g, _complex(_ring(pucker=0.0), g))
    assert _host_axis_tilt_deg(cfg_p, sp) == pytest.approx(0.0, abs=1e-6)
    assert _host_axis_tilt_deg(cfg_g, sg) == pytest.approx(20.0, abs=1e-6)
    v = _xyz(sg, "LIG", "C4") - _xyz(sg, "LIG", "O1")
    np.testing.assert_allclose(v / np.linalg.norm(v), [0, 0, 1], atol=1e-8)


def test_flip_guest_is_mirror_symmetric_after_principal_align():
    """After the principal align the (planar) ring lies in z=0, so the
    180°-about-x guest flip maps the guest through the host's equator."""
    cfg = Config(**ANCHORS)
    s = _complex(_ring(pucker=0.0), _guest(), rot=_rot([0.3, 1, 0], 35.0))
    s = build.orient_complex(cfg, s)
    host_z = [a.xz for a in s.atoms if a.residue.name == "MOL"]
    np.testing.assert_allclose(host_z, 0.0, atol=1e-8)
    before = {n: _xyz(s, "LIG", n) for n in ("O1", "C4")}
    build._flip_guest_180_about_x_at_origin(cfg, s)
    for n, p in before.items():
        np.testing.assert_allclose(_xyz(s, "LIG", n), p * [1, -1, -1], atol=1e-10)


def test_spherical_host_falls_back_to_guest_axis(caplog):
    cube = np.array(
        [[x, y, z] for x in (-3, 3) for y in (-3, 3) for z in (-3, 3)], float
    )
    cfg = Config(**ANCHORS)
    s = _complex(cube, _guest(), rot=_rot([1, 1, 0], 30.0))
    with caplog.at_level(logging.WARNING, logger="build"):
        s = build.orient_complex(cfg, s)
    assert "falling back" in caplog.text
    v = _xyz(s, "LIG", "C4") - _xyz(s, "LIG", "O1")
    np.testing.assert_allclose(v / np.linalg.norm(v), [0, 0, 1], atol=1e-8)


def test_too_few_host_atoms_falls_back(caplog):
    cfg = Config(**ANCHORS)
    s = _complex(np.array([[0, 0, 0], [1, 0, 0]], float), _guest())
    with caplog.at_level(logging.WARNING, logger="build"):
        build.orient_complex(cfg, s)
    assert "falling back" in caplog.text


def test_host_axis_guest_is_legacy_zalign():
    cfg = Config(**ANCHORS, host_axis="guest")
    s = build.orient_complex(cfg, _complex(_ring(), _guest(), rot=_rot([1, 0, 0], 50)))
    v = _xyz(s, "LIG", "C4") - _xyz(s, "LIG", "O1")
    np.testing.assert_allclose(v / np.linalg.norm(v), [0, 0, 1], atol=1e-8)


def test_perpendicular_guest_axis_warns(caplog):
    cfg = Config(**ANCHORS)
    s = _complex(_ring(), _guest(g1=(-2, 0, 0.1), g2=(2, 0, 0.3)))
    with caplog.at_level(logging.WARNING, logger="build"):
        build.orient_complex(cfg, s)
    assert "perpendicular" in caplog.text


def test_rotation_to_z_handles_parallel_and_antiparallel():
    for v in ([0, 0, 1], [0, 0, -1], [1, 0, 0], [0.2, -0.7, 0.4]):
        R = build._rotation_to_z(v)
        np.testing.assert_allclose(R @ R.T, np.identity(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        u = np.asarray(v, float) / np.linalg.norm(v)
        np.testing.assert_allclose(R @ u, [0, 0, 1], atol=1e-12)


def test_g1_radial_offset_warning(caplog):
    with caplog.at_level(logging.INFO, logger="build"):
        assert build.check_g1_radial_offset((0.6, 0.8, -3.0)) == pytest.approx(1.0)
    assert "WARNING" not in [r.levelname for r in caplog.records]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="build"):
        assert build.check_g1_radial_offset((1.2, 1.6, -3.0), "ud") == pytest.approx(
            2.0
        )
    assert "off-axis" in caplog.text


def test_dummy_stack_keeps_r0_and_linear_d2_d1_g1():
    s = _complex(_ring(), _guest())
    g1 = (0.7, -0.4, -2.0)
    s = build._add_dummy_stack(s, -6.0, g1)
    d1, d2 = _xyz(s, "DM1", "DUM"), _xyz(s, "DM2", "DUM")
    assert np.linalg.norm(d1 - np.asarray(g1)) == pytest.approx(6.0)
    u, v = d2 - d1, np.asarray(g1) - d1
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    assert cos == pytest.approx(-1.0)


# ── static host-orientation restraints ───────────────────────────────────────


def _apr_structure(beta_deg=180.0, h1_on_axis=False):
    """Dummies + 3 host anchors + guest G1/G2, D1-G1 = 6 Å along +z; G2 at
    angle D1-G1-G2 = beta_deg."""
    s = pmd.Structure()
    atoms = [
        ("DM1", 1, "DUM"),
        ("DM2", 2, "DUM"),
        ("DM3", 3, "DUM"),
        ("MOL", 4, "C0"),
        ("MOL", 4, "C4"),
        ("MOL", 4, "C8"),
        ("LIG", 5, "G1"),
        ("LIG", 5, "G2"),
    ]
    for resname, resnum, name in atoms:
        s.add_atom(
            pmd.topologyobjects.Atom(name=name, atomic_number=6, mass=12.0),
            resname,
            resnum,
        )
    t = math.radians(180.0 - beta_deg)
    g2 = [2 * math.sin(t), 0.0, 6.0 + 2 * math.cos(t)]
    h1 = [0.0, 0.0, 9.0] if h1_on_axis else [5.0, 0.0, 9.0]
    s.coordinates = np.array(
        [
            [0, 0, 0],
            [0, 0, -3],
            [0, 2.2, -5.2],
            h1,
            [-2.5, 4.3, 9.0],
            [-2.5, -4.3, 9.5],
            [0, 0, 6],
            g2,
        ],
        dtype=float,
    )
    # static_DAT_restraint needs an AmberParm (it reads it through pytraj)
    at = pmd.topologyobjects.AtomType("CT", 1, 12.0, 6)
    at.set_lj_params(0.1, 1.9)
    for a in s.atoms:
        a.type, a.atom_type, a.charge = "CT", at, 0.0
    return pmd.amber.AmberParm.from_structure(s)


STATIC_MASKS = [":MOL&@C0", ":MOL&@C4", ":MOL&@C8", ":DM1", ":DM2", ":DM3"]
GUEST_MASKS = [":LIG&@G1", ":LIG&@G2"]


def _static(s, **kw):
    return setup_static_restraints(s, [3, 3, 0], *STATIC_MASKS, *GUEST_MASKS, **kw)


def _fcs(r, phase="attach"):
    return np.asarray(getattr(r.phase[phase]["force_constants"], "magnitude", None))


def test_static_restraints_use_k_host_angle():
    st = _static(_apr_structure(), k_host_dist=20.0, k_host_angle=250.0)
    assert len(st) == 6
    np.testing.assert_allclose(_fcs(st[0]), 20.0)
    for r in st[1:]:
        np.testing.assert_allclose(_fcs(r), 250.0)
        np.testing.assert_allclose(_fcs(r, "pull"), 250.0)


def test_static_restraints_default_k_host_angle_is_250():
    for r in _static(_apr_structure())[1:]:
        np.testing.assert_allclose(_fcs(r), 250.0)


def test_static_restraints_warn_on_near_linear_reference(caplog):
    with caplog.at_level(logging.WARNING, logger="restraints"):
        _static(_apr_structure())
    assert "linear" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="restraints"):
        _static(_apr_structure(h1_on_axis=True))
    assert "D2-D1-H1" in caplog.text and "linear" in caplog.text


# ── guest β restraint ────────────────────────────────────────────────────────


def _guest_r(s, **kw):
    kw.setdefault("k_angle", 100.0)
    return setup_guest_restraints(
        s,
        ":DM1",
        ":DM2",
        *GUEST_MASKS,
        initial_distance=6.0,
        final_distance=7.0,
        windows=[3, 3, 0],
        attach_fractions=[0.0, 0.5, 1.0],
        release_fractions=[],
        k_dist=5.0,
        **kw,
    )


def _targets(r, phase):
    return np.asarray(r.phase[phase]["targets"].magnitude, dtype=float)


def test_measure_angle():
    s = _apr_structure(beta_deg=150.0)
    assert measure_angle(s, ":DM1", *GUEST_MASKS) == pytest.approx(150.0)


def test_beta_auto_keeps_measured_angle_constant_across_phases():
    g = _guest_r(_apr_structure(beta_deg=150.0), beta_target="auto")
    assert len(g) == 3
    beta = g[2]
    for phase in ("attach", "pull"):
        np.testing.assert_allclose(_targets(beta, phase), 150.0, atol=1e-6)
    # never ramped: pull targets constant, pull force constant = k_beta
    np.testing.assert_allclose(_fcs(beta, "pull"), 25.0)


def test_beta_auto_snaps_near_linear_to_180():
    g = _guest_r(_apr_structure(beta_deg=172.0), beta_target="auto")
    for phase in ("attach", "pull"):
        np.testing.assert_allclose(_targets(g[2], phase), 180.0)


def test_beta_explicit_angle():
    g = _guest_r(_apr_structure(beta_deg=150.0), beta_target=160.0)
    np.testing.assert_allclose(_targets(g[2], "pull"), 160.0)
    np.testing.assert_allclose(_targets(g[2], "attach"), 160.0)


@pytest.mark.parametrize("bt", [None, "none", "None"])
def test_beta_none_returns_r_theta_only(bt):
    g = _guest_r(_apr_structure(), beta_target=bt)
    assert len(g) == 2
    assert (g[0].mask1, g[0].mask2) == (":DM1", ":LIG&@G1")
    assert g[1].mask3 == ":LIG&@G1"


def test_k_beta_is_separate_from_k_angle():
    g = _guest_r(_apr_structure(), k_angle=100.0, k_beta=30.0)
    np.testing.assert_allclose(_fcs(g[1], "pull"), 100.0)
    np.testing.assert_allclose(_fcs(g[2], "pull"), 30.0)
    np.testing.assert_allclose(_fcs(g[2])[-1], 30.0)
    np.testing.assert_allclose(_targets(g[1], "pull"), 180.0)


def test_beta_restraint_energy_uses_beta0_and_k_beta():
    from paprika.restraints.openmm import apply_dat_restraint

    s = _apr_structure(beta_deg=150.0)
    beta = _guest_r(s, k_beta=25.0)[2]
    system = openmm.System()
    for _ in range(len(s.atoms)):
        system.addParticle(12.0)
    apply_dat_restraint(system, beta, "pull", 1, force_group=11)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )

    def energy(deg):
        ctx.setPositions(_apr_structure(beta_deg=deg).coordinates * 0.1)
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        return e.value_in_unit(unit.kilocalorie_per_mole)

    assert energy(150.0) == pytest.approx(0.0, abs=1e-8)
    assert energy(140.0) == pytest.approx(25.0 * math.radians(10.0) ** 2, rel=1e-5)


def _ref_work(guest):
    fe = apr_analysis.fe_calc()
    fe.temperature = 300.0
    fe.compute_ref_state_work(ref_state_restraints(guest))
    w = fe.results["ref_state_work"]
    return float(getattr(w, "magnitude", w))


def test_ref_state_work_with_two_and_three_guest_restraints():
    s = _apr_structure(beta_deg=150.0)
    w3 = _ref_work(_guest_r(s))
    w2 = _ref_work(_guest_r(s, beta_target="none"))
    assert math.isfinite(w3) and math.isfinite(w2)
    # releasing the extra β restraint costs (negative) work
    assert w3 < w2
    assert ref_state_restraints(_guest_r(s, beta_target="none"))[4] is None
    assert ref_state_restraints(_guest_r(s))[4] is not None


# ── static restraints in the shared equilibration ────────────────────────────


def test_equil_applies_static_restraints_from_solvated_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # uu: (G1, G2) = (cfg.g1, cfg.g2); use the synthetic guest atom names
    cfg = Config(**ANCHORS, g1="G1", g2="G2", tags=["uu"])
    ref = _apr_structure()
    loaded = []

    def fake_load(top, rst=None, structure=True):
        loaded.append((top, rst))
        return ref

    monkeypatch.setattr(windows.pmd, "load_file", fake_load)

    system = openmm.System()
    for _ in range(len(ref.atoms)):
        system.addParticle(12.0)
    n = equil.apply_static_restraints(cfg, "uu", system)
    assert n == 6

    from paprika.workflows.apr.paths import paths

    T = paths(cfg).tag("uu")
    assert loaded == [(str(T.solvated_top), str(T.solvated_rst7))]
    groups = [f.getForceGroup() for f in system.getForces()]
    assert groups.count(10) == 6

    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )

    def energy(xyz):
        ctx.setPositions(xyz * 0.1)
        return (
            ctx.getState(getEnergy=True, groups={10})
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalorie_per_mole)
        )

    xyz0 = ref.coordinates.copy()
    assert energy(xyz0) == pytest.approx(0.0, abs=1e-6)
    # Tilting the host (rigid rotation about its center) costs energy.
    tilted = xyz0.copy()
    host = slice(3, 6)
    c = tilted[host].mean(0)
    tilted[host] = (tilted[host] - c) @ _rot([1, 0, 0], 10.0).T + c
    assert energy(tilted) > 1.0


def test_stage_equil_adds_static_before_engine_conversion():
    """stage_equil adds the static restraints before serializing the stock
    system / converting it for the engine (source order)."""
    import inspect

    src = inspect.getsource(equil.stage_equil)
    i_static = src.index("apply_static_restraints(")
    assert i_static < src.index("XmlSerializer.serialize(system)")
    assert i_static < src.index("convert_system(system")
    assert i_static < src.index("make_simulation(")


def test_windows_restraint_reference_is_solvated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config(**ANCHORS)
    loaded = []
    monkeypatch.setattr(
        windows.pmd, "load_file", lambda *a, **k: loaded.append(a) or "S"
    )
    assert windows.restraint_reference(cfg, "ud") == "S"
    from paprika.workflows.apr.paths import paths

    T = paths(cfg).tag("ud")
    assert loaded == [(str(T.solvated_top), str(T.solvated_rst7))]
    import inspect

    src = inspect.getsource(windows._build_restraints_for_tag)
    assert "equil_rst7" not in src

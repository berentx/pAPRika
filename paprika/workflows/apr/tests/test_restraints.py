"""Restraint energies (Reference platform) vs hand-computed k(x-x0)^2, phase
lambdas, orientation averaging and phase-sharing validation."""

import math
import types

import numpy as np
import openmm
import openmm.unit as unit
import parmed as pmd
import pytest

from paprika.io import save_restraints
from paprika.restraints.openmm import apply_dat_restraint
from paprika.workflows.apr import analysis
from paprika.workflows.apr.config import Config
from paprika.workflows.apr.restraints import (
    changing_restraint_signature,
    check_phase_sharing,
    setup_guest_restraints,
)

KCAL_A2 = unit.kilocalorie_per_mole / unit.angstrom**2
ATTACH = [0.0, 0.25, 1.0]


def _structure(g1_name="G1", g2_name="G2"):
    """D1 at origin, D2 below it, guest G1/G2 on +z: both guest angles are
    exactly 180° so only the distance restraint contributes."""
    s = pmd.Structure()
    for resname, resnum, name in [
        ("DM1", 1, "DUM"),
        ("DM2", 2, "DUM"),
        ("DM3", 3, "DUM"),
        ("LIG", 4, g1_name),
        ("LIG", 4, g2_name),
    ]:
        s.add_atom(
            pmd.topologyobjects.Atom(name=name, atomic_number=6, mass=12.0),
            resname,
            resnum,
        )
    s.coordinates = np.array(
        [[0, 0, 0], [0, 0, -3], [0, 2, -5], [0, 0, 6], [0, 0, 8]], dtype=float
    )
    return s


def _guest(s, k_dist=5.0, g1="G1", g2="G2", k_beta=100.0, beta_target="auto"):
    return setup_guest_restraints(
        s,
        ":DM1",
        ":DM2",
        f":LIG&@{g1}",
        f":LIG&@{g2}",
        initial_distance=6.0,
        final_distance=7.0,
        windows=[3, 3, 0],
        attach_fractions=ATTACH,
        release_fractions=[],
        k_dist=k_dist,
        k_angle=100.0,
        k_beta=k_beta,
        beta_target=beta_target,
    )


def _energy(restraints, phase, window, r):
    system = openmm.System()
    for _ in range(5):
        system.addParticle(12.0)
    for rest in restraints:
        apply_dat_restraint(system, rest, phase, window, force_group=11)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    pos = np.array([[0, 0, 0], [0, 0, -3], [0, 2, -5], [0, 0, r], [0, 0, r + 2]])
    ctx.setPositions(pos * 0.1)
    return (
        ctx.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilocalorie_per_mole)
    )


@pytest.mark.parametrize(
    "phase, window, r, k, x0",
    [
        ("attach", 0, 6.8, 0.0, 6.0),
        ("attach", 1, 6.8, 0.25 * 5.0, 6.0),
        ("attach", 2, 6.8, 5.0, 6.0),
        ("pull", 0, 6.8, 5.0, 6.0),
        ("pull", 1, 6.8, 5.0, 6.5),
        ("pull", 2, 6.3, 5.0, 7.0),
    ],
)
def test_distance_restraint_energy_is_k_dx2(phase, window, r, k, x0):
    e = _energy(_guest(_structure()), phase, window, r)
    assert e == pytest.approx(k * (r - x0) ** 2, rel=1e-6, abs=1e-9)


def test_angle_restraint_energy_is_k_dtheta2():
    s = _structure()
    angle = _guest(s)[2]  # D1-G1-G2, target 180° (auto), k_beta 100 kcal/mol/rad²
    system = openmm.System()
    for _ in range(5):
        system.addParticle(12.0)
    apply_dat_restraint(system, angle, "attach", 2, force_group=11)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    theta = math.radians(170.0)
    g2 = [2 * math.sin(math.pi - theta), 0, 6 + 2 * math.cos(math.pi - theta)]
    pos = np.array([[0, 0, 0], [0, 0, -3], [0, 2, -5], [0, 0, 6], g2])
    ctx.setPositions(pos * 0.1)
    e = (
        ctx.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilocalorie_per_mole)
    )
    assert e == pytest.approx(100.0 * (math.pi - theta) ** 2, rel=1e-6)


def test_phase_lambdas_are_force_constant_fractions():
    g = _guest(_structure())
    assert analysis._phase_lambdas(g, "attach") == pytest.approx(ATTACH)
    assert analysis._phase_lambdas(g, "pull") == pytest.approx([6.0, 6.5, 7.0])


def test_release_lambdas_are_force_constant_fractions():
    # Core paprika/analysis.py sorts release windows by ascending force_constants
    # (0 -> 1) when building fe_matrix/sem_matrix, so _phase_lambdas matches it.
    r = types.SimpleNamespace(
        phase={"release": {"targets": [108.7] * 3, "force_constants": [6.0, 1.5, 0.0]}}
    )
    assert analysis._phase_lambdas([r], "release") == pytest.approx([0.0, 0.25, 1.0])


# ── orientation averaging ────────────────────────────────────────────────────


def _per_tag(**fes):
    return {t: {"fe_bind": fe, "sem": 0.0} for t, fe in fes.items()}


def test_two_equal_poses_give_dg_minus_kt_ln2():
    T = 300.0
    kT = analysis.KB * T
    out = analysis._orientation_averaged(_per_tag(ud=-3.0, dd=-3.0), T)
    assert out["avg_logsumexp_kcal_mol"] == pytest.approx(-3.0 - kT * math.log(2))


def test_two_paths_of_one_pose_average_not_sum():
    out = analysis._orientation_averaged(_per_tag(uu=-3.0, ud=-3.0), 300.0)
    assert out["avg_logsumexp_kcal_mol"] == pytest.approx(-3.0)


def test_orientation_average_is_seeded():
    pt = {"ud": {"fe_bind": -3.0, "sem": 0.5}, "dd": {"fe_bind": -2.0, "sem": 0.4}}
    a = analysis._orientation_averaged(pt, 300.0, seed=7)
    b = analysis._orientation_averaged(pt, 300.0, seed=7)
    c = analysis._orientation_averaged(pt, 300.0, seed=8)
    assert a == b and a != c


# ── phase sharing validation ─────────────────────────────────────────────────


def _project(tmp_path, tag, g1, g2):
    d = tmp_path / tag / "windows"
    d.mkdir(parents=True)
    save_restraints(
        (
            _guest(_structure(), g1="G1", g2="G2")
            if g1 == "G1"
            else _guest(_structure(), g1="G2", g2="G1")
        ),
        filepath=str(d / "guest_restraints.json"),
    )
    save_restraints([], filepath=str(d / "host_restraints.json"))


def test_sharing_rejected_when_g1_differs(tmp_path, monkeypatch):
    from paprika.workflows.apr.paths import paths

    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "uu", "G1", "G2")
    _project(tmp_path, "ud", "G2", "G1")
    cfg = Config(
        h1="a", h2="b", h3="c", tags=["uu", "ud"], share_phases={"attach": {"ud": "uu"}}
    )
    with pytest.raises(RuntimeError, match="cannot reuse"):
        check_phase_sharing(cfg, paths(cfg), ["uu", "ud"])


def test_sharing_allowed_when_identical(tmp_path, monkeypatch):
    from paprika.workflows.apr.paths import paths

    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "uu", "G1", "G2")
    _project(tmp_path, "ud", "G1", "G2")
    cfg = Config(
        h1="a", h2="b", h3="c", tags=["uu", "ud"], share_phases={"attach": {"ud": "uu"}}
    )
    assert check_phase_sharing(cfg, paths(cfg), ["uu", "ud"]) == {
        "attach": {"ud": "uu"}
    }


def test_changing_signature_ignores_constant_restraints():
    g = _guest(_structure())
    # attach: all three change (fc ramps); pull: only the distance target
    assert len(changing_restraint_signature(g, "attach")) == 3
    assert len(changing_restraint_signature(g, "pull")) == 1


def test_pool_release_inflates_sem_on_disagreement():
    pt = {
        "ud": {
            "fe_attach": -10.0,
            "sem_attach": 0.2,
            "fe_pull": -12.0,
            "sem_pull": 0.3,
            "fe_release": 9.45,
            "sem_release": 0.3,
            "fe_ref": 5.5,
            "fe_bind": -7.05,
            "sem": 0.47,
        },
        "dd": {
            "fe_attach": -10.0,
            "sem_attach": 0.2,
            "fe_pull": -12.0,
            "sem_pull": 0.3,
            "fe_release": 12.75,
            "sem_release": 0.3,
            "fe_ref": 5.5,
            "fe_bind": -3.75,
            "sem": 0.47,
        },
    }
    meta = analysis.pool_release_across_tags(pt)
    assert meta is not None
    assert meta["fe_release"] == pytest.approx(11.10, abs=1e-6)
    # Between-orientation empirical SEM = |12.75 - 9.45| / 2 = 1.65 >> ivw 0.212
    assert meta["sem_release"] == pytest.approx(1.65, abs=1e-6)
    assert pt["ud"]["fe_release"] == pytest.approx(11.10)
    assert pt["dd"]["fe_release"] == pytest.approx(11.10)
    assert pt["ud"]["fe_bind"] == pytest.approx(-5.40)
    assert pt["dd"]["fe_bind"] == pytest.approx(-5.40)


def test_shared_release_covariance_preserves_full_sem():
    # Two identical poses sharing a single release phase with sem_release=1.0
    # and zero noise in attach/pull. Combined SEM MUST equal 1.0 (not 1/sqrt(2))!
    pt = {
        "ud": {
            "fe_attach": -10.0,
            "sem_attach": 0.0,
            "fe_pull": -10.0,
            "sem_pull": 0.0,
            "fe_release": 10.0,
            "sem_release": 1.0,
            "fe_ref": 5.0,
            "fe_bind": -5.0,
            "sem": 1.0,
        },
        "dd": {
            "fe_attach": -10.0,
            "sem_attach": 0.0,
            "fe_pull": -10.0,
            "sem_pull": 0.0,
            "fe_release": 10.0,
            "sem_release": 1.0,
            "fe_ref": 5.0,
            "fe_bind": -5.0,
            "sem": 1.0,
        },
    }
    out_shared = analysis._orientation_averaged(
        pt, 300.0, seed=42, n_mc=40000, shared_phases={"dd": {"release": "ud"}}
    )
    out_indep = analysis._orientation_averaged(pt, 300.0, seed=42, n_mc=40000)
    assert out_shared["avg_logsumexp_sem"] == pytest.approx(1.0, abs=0.03)
    assert out_indep["avg_logsumexp_sem"] < 0.85


def test_combine_separate_tasks_pools_release():
    raw = {
        "ud": {
            "fe_attach": -10.0,
            "sem_attach": 0.2,
            "fe_pull": -12.0,
            "sem_pull": 0.3,
            "fe_release": 10.0,
            "sem_release": 0.4,
            "fe_ref": 5.5,
            "fe_bind": -6.5,
            "sem": 0.54,
        },
        "dd": {
            "fe_attach": -10.0,
            "sem_attach": 0.2,
            "fe_pull": -12.0,
            "sem_pull": 0.3,
            "fe_release": 10.2,
            "sem_release": 0.4,
            "fe_ref": 5.5,
            "fe_bind": -6.3,
            "sem": 0.54,
        },
    }
    out = analysis.combine_separate_tasks(raw, temperature_K=300.0, pool_release=True)
    assert out["pooled_release"]["fe_release"] == pytest.approx(10.1)
    assert out["pooled_release"]["sem_release"] == pytest.approx(
        0.4 / np.sqrt(2), abs=1e-4
    )
    assert out["combined"]["avg_logsumexp_kcal_mol"] == pytest.approx(
        -6.4 - analysis.KB * 300.0 * np.log(2.0), abs=0.05
    )

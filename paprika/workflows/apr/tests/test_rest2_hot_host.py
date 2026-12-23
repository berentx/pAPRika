"""REST2 hot region covalently bonded to cold atoms (rest2_hot_host).

The reference for s < 1 is independent of the offset machinery: the
unmodified system is split into hot-only (A), cold-only (B) and the rest
(U_hc = full - A - B) by zeroing parameters, and U(s) must equal
s A + sqrt(s) U_hc + B for every s (no dispersion correction: OpenMM holds
that constant at its s = 1 value by design, see rest2.py).
"""

import math

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from paprika.workflows.apr import rest2
from paprika.workflows.apr.config import Config
from paprika.workflows.apr.tests import rest2_toy as T

# Toy: atoms 0-3 guest chain (all hot), 4-5 host diatomic (cold, from the
# base toy). Here a 4-atom host chain 6-7-8-9 is added; 8 and 9 are a hot
# "substituent" bonded to cold 7, so there are boundary 1-4 pairs and
# boundary torsions.
HOST_CHAIN = [6, 7, 8, 9]
HOT = [0, 1, 2, 3, 8, 9]


def bonded_toy(dispersion=False):
    system, top, pos = T.toy_system(n_env=40, dispersion=dispersion)
    nb = system.getForce(0)
    n0 = system.getNumParticles()
    # move four env particles to make the host chain: re-use indices 6..9
    q = [0.2, -0.3, 0.25, -0.15]
    for k, i in enumerate(HOST_CHAIN):
        _q, sig, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q[k], 0.32, 0.55)
    # keep the box neutral: compensate on another env particle
    dq = sum(q) - sum(
        (0.5 if i % 2 else -0.5) + (1.0 if i == 0 else 0.0) for i in range(4)
    )
    qi, s_, e_ = nb.getParticleParameters(12)
    nb.setParticleParameters(12, qi - dq * unit.elementary_charge, s_, e_)
    a, b, c, d = HOST_CHAIN
    for i, j in ((a, b), (b, c), (c, d), (a, c), (b, d)):
        nb.addException(i, j, 0.0, 0.1, 0.0)
    nb.addException(a, d, q[0] * q[3] / 1.2, 0.32, 0.55 / 2.0)  # 1-4, cold-hot
    bonds = [f for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce)][
        0
    ]
    for i, j in ((a, b), (b, c), (c, d)):
        bonds.addBond(i, j, 0.153, 2.0e5)
    angles = [
        f for f in system.getForces() if isinstance(f, openmm.HarmonicAngleForce)
    ][0]
    angles.addAngle(a, b, c, math.radians(112), 400.0)
    angles.addAngle(b, c, d, math.radians(112), 400.0)
    tors = [
        f for f in system.getForces() if isinstance(f, openmm.PeriodicTorsionForce)
    ][0]
    tors.addTorsion(a, b, c, d, 3, 0.0, 5.0)  # mixed (2 cold, 2 hot)
    tors.addTorsion(a, b, c, d, 1, 0.3, 2.0)  # mixed
    pos = pos.value_in_unit(unit.nanometer).copy()
    pos[a:d + 1] = [[0.4, 0.4, 0.4], [0.55, 0.4, 0.4], [0.6, 0.54, 0.4],
                    [0.75, 0.55, 0.46]]  # fmt: skip
    assert system.getNumParticles() == n0
    return system, top, pos * unit.nanometer


def _zeroed(system, keep):
    """Copy with every nonbonded / torsion term not entirely inside `keep`
    switched off; bonds and angles kept only if keep_bonded."""
    s2 = T.copy_system(system)
    keep = set(keep)
    for f in s2.getForces():
        if isinstance(f, openmm.NonbondedForce):
            for i in range(f.getNumParticles()):
                if i not in keep:
                    _q, sig, _e = f.getParticleParameters(i)
                    f.setParticleParameters(i, 0.0, sig, 0.0)
            for k in range(f.getNumExceptions()):
                i, j, qq, sig, eps = f.getExceptionParameters(k)
                if not (i in keep and j in keep):
                    f.setExceptionParameters(k, i, j, 0.0, sig, 0.0)
        elif isinstance(f, openmm.PeriodicTorsionForce):
            for t in range(f.getNumTorsions()):
                a, b, c, d, per, ph, kk = f.getTorsionParameters(t)
                if not {a, b, c, d} <= keep:
                    f.setTorsionParameters(t, a, b, c, d, per, ph, 0.0)
    return s2


def _bonded_energy(system, pos):
    s2 = T.copy_system(system)
    for i in reversed(range(s2.getNumForces())):
        if not isinstance(
            s2.getForce(i), (openmm.HarmonicBondForce, openmm.HarmonicAngleForce)
        ):
            s2.removeForce(i)
    return T.energy(T.context(s2, pos))


def test_boundary_counts_and_s1_identity():
    system, top, pos = bonded_toy()
    scaled = T.copy_system(system)
    counts = rest2.apply_rest2(scaled, HOT)
    assert counts["boundary_exceptions"] == 1
    assert counts["boundary_torsions"] == 2
    names = [f.getName() for f in scaled.getForces()]
    assert "Rest2BoundaryTorsions" in names
    c0, c1 = T.context(system, pos), T.context(scaled, pos)
    e0 = T.energy(c0)
    assert abs(T.energy(c1) - e0) <= 1e-10 * abs(e0)
    assert np.abs(T.forces(c1) - T.forces(c0)).max() < 1e-8


@pytest.mark.parametrize("s", [0.9, 0.62, 0.4])
def test_boundary_scaling_matches_independent_decomposition(s):
    system, top, pos = bonded_toy(dispersion=False)
    cold = [i for i in range(system.getNumParticles()) if i not in HOT]
    full = T.energy(T.context(system, pos))
    ebond = _bonded_energy(system, pos)
    A = T.energy(T.context(_zeroed(system, HOT), pos)) - ebond  # hot-hot
    B = T.energy(T.context(_zeroed(system, cold), pos))  # cold-cold + bonded
    U_hc = full - A - B
    assert abs(U_hc) > 1.0  # the boundary terms are not trivially zero
    scaled = T.copy_system(system)
    rest2.apply_rest2(scaled, HOT)
    c = T.context(scaled, pos)
    rest2.set_scale(c, s)
    want = s * A + math.sqrt(s) * U_hc + B
    assert abs(T.energy(c) - want) < 1e-6 * max(1.0, abs(want))
    # dU/ds by finite difference vs analytic A + U_hc / (2 sqrt(s))
    # (central-difference truncation error (delta^2 / 16) s^-5/2 |U_hc|)
    d = rest2.duds(c, s)
    tol = 1.05 * rest2.DELTA**2 / 16 * s**-2.5 * abs(U_hc) + 1e-6
    assert abs(d - (A + U_hc / (2 * math.sqrt(s)))) < tol


def test_boundary_torsion_split_only_mixed_terms():
    """Mixed torsions go to the sqrt(s) force, all-hot to the s force,
    all-cold stay in PeriodicTorsionForce."""
    system, top, pos = bonded_toy()
    scaled = T.copy_system(system)
    rest2.apply_rest2(scaled, HOT)
    by = {f.getName(): f for f in scaled.getForces()}
    hot_t = by["Rest2GuestTorsions"]
    b_t = by["Rest2BoundaryTorsions"]
    for t in range(b_t.getNumTorsions()):
        a, b, c, d, _p = b_t.getTorsionParameters(t)
        assert 0 < len({a, b, c, d} & set(HOT)) < 4
    for t in range(hot_t.getNumTorsions()):
        a, b, c, d, _p = hot_t.getTorsionParameters(t)
        assert {a, b, c, d} <= set(HOT)
    assert "sqrt(rest2_s)" in b_t.getEnergyFunction()


def test_guest_only_system_unchanged_by_boundary_support():
    """Default hot region: no boundary force, no extra counts keys."""
    system, top, pos = T.toy_system()
    scaled = T.copy_system(system)
    counts = rest2.apply_rest2(scaled, T.GUEST)
    assert set(counts) == {"charges", "epsilons", "exceptions", "torsions"}
    assert "Rest2BoundaryTorsions" not in [f.getName() for f in scaled.getForces()]


# ── substituent selection rule ──────────────────────────────────────────────


def _glucose_cd_topology(n_units=3, arm=True):
    """Bond graph of a small cyclic glucan, each unit: ring C1-C5,O5; C6;
    O2, O3, O4 (glycosidic to next unit's C1), O6; H on carbons and OH;
    with arm=True, O6 carries -CH2-CH2-O-CH3 instead of H."""
    top = app.Topology()
    res = top.addResidue("MOL", top.addChain())
    E = app.element
    units = []

    def add(name, el):
        return top.addAtom(name, el, res)

    for u in range(n_units):
        a = {}
        for n in ("C1", "C2", "C3", "C4", "C5"):
            a[n] = add(n, E.carbon)
        a["O5"] = add("O5", E.oxygen)
        a["C6"] = add("C6", E.carbon)
        for n in ("O2", "O3", "O4", "O6"):
            a[n] = add(n, E.oxygen)
        for x, y in (("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"),
                     ("C5", "O5"), ("O5", "C1"), ("C5", "C6"), ("C2", "O2"),
                     ("C3", "O3"), ("C4", "O4"), ("C6", "O6")):  # fmt: skip
            top.addBond(a[x], a[y])
        for n in ("C1", "C2", "C3", "C4", "C5", "C6", "C6", "O2", "O3"):
            top.addBond(a[n], add("H", E.hydrogen))
        if arm:
            ca, cb, oc, cd = (add("CA", E.carbon), add("CB", E.carbon),
                              add("OC", E.oxygen), add("CD", E.carbon))  # fmt: skip
            for x, y in ((a["O6"], ca), (ca, cb), (cb, oc), (oc, cd)):
                top.addBond(x, y)
            for c, nh in ((ca, 2), (cb, 2), (cd, 3)):
                for _ in range(nh):
                    top.addBond(c, add("H", E.hydrogen))
        else:
            top.addBond(a["O6"], add("H", E.hydrogen))
        units.append(a)
    for u in range(n_units):
        top.addBond(units[u]["O4"], units[(u + 1) % n_units]["C1"])
    g = top.addResidue("CHL", top.addChain())
    top.addAtom("O1", E.oxygen, g)
    return top, units


def test_substituent_rule_selects_arms_beyond_linking_oxygen():
    top, units = _glucose_cd_topology(3, arm=True)
    sub = rest2.host_substituent_atoms(top, "MOL")
    atoms = list(top.atoms())
    assert len(sub) == 3 * 11  # C4H7O... = CA,CB,OC,CD + 7 H
    names = {atoms[i].name for i in sub}
    assert names == {"CA", "CB", "OC", "CD", "H"}
    o6 = {units[u]["O6"].index for u in range(3)}
    assert not (o6 & set(sub))  # linking oxygen stays cold
    hot = rest2.hot_atoms(top, "CHL", "MOL", "substituents")
    assert len(hot) == 3 * 11 + 1
    assert rest2.hot_atoms(top, "CHL", "MOL", "none") == [atoms[-1].index]


def test_native_cd_has_no_substituents():
    top, _ = _glucose_cd_topology(3, arm=False)
    assert rest2.host_substituent_atoms(top, "MOL") == []
    with pytest.raises(rest2.Rest2Error, match="no substituent"):
        rest2.hot_atoms(top, "CHL", "MOL", "substituents")


def test_config_hot_host_validation_and_auto_t_max():
    base = dict(h1="A", h2="B", h3="C", platform="Reference")
    assert Config(**base).rest2_hot_host == "none"
    errs = Config(**base, rest2_hot_host="arms")._rest2_errors()
    assert any("rest2_hot_host" in e for e in errs)
    assert not Config(**base, rest2_hot_host="substituents")._rest2_errors()
    c = Config(**base)
    # auto T_max decreases with the hot-region size (guest 74 -> +112 arms)
    assert c.rest2_t_max(n_hot=186) < c.rest2_t_max(n_hot=74)


# ── rest2_hot_host: all (whole host hot, no covalent boundary) ──────────────


def test_hot_host_all_selects_guest_and_every_host_atom():
    top, _units = _glucose_cd_topology(3, arm=True)
    atoms = list(top.atoms())
    host = [a.index for a in atoms if a.residue.name == "MOL"]
    hot = rest2.hot_atoms(top, "CHL", "MOL", "all")
    assert hot == sorted(host + [atoms[-1].index])
    # native CD: "all" is still defined (unlike "substituents")
    top2, _ = _glucose_cd_topology(3, arm=False)
    assert len(rest2.hot_atoms(top2, "CHL", "MOL", "all")) == top2.getNumAtoms()
    with pytest.raises(rest2.Rest2Error, match="residue name"):
        rest2.hot_atoms(top, "CHL", "XXX", "all")


def test_whole_bonded_host_hot_has_no_boundary_terms():
    """Hot = guest + the complete bonded host chain: the boundary code path
    must produce nothing (counts and forces as for a guest-only region)."""
    system, top, pos = bonded_toy()
    hot = T.GUEST + HOST_CHAIN
    scaled = T.copy_system(system)
    counts = rest2.apply_rest2(scaled, hot)
    assert set(counts) == {"charges", "epsilons", "exceptions", "torsions"}
    names = [f.getName() for f in scaled.getForces()]
    assert "Rest2BoundaryTorsions" not in names
    # host-chain 1-4 pair and both host torsions are now hot-hot (x s)
    assert counts["exceptions"] == 2  # guest 1-4 + host 1-4
    assert counts["torsions"] == 3 + 2  # 3 guest (non-zero) + 2 host
    c0, c1 = T.context(system, pos), T.context(scaled, pos)
    assert abs(T.energy(c1) - T.energy(c0)) <= 1e-10 * abs(T.energy(c0))


@pytest.mark.parametrize("s", [0.9, 0.8156, 0.5])
def test_whole_host_hot_matches_independent_decomposition(s):
    system, top, pos = bonded_toy(dispersion=False)
    hot = T.GUEST + HOST_CHAIN
    cold = [i for i in range(system.getNumParticles()) if i not in hot]
    full = T.energy(T.context(system, pos))
    ebond = _bonded_energy(system, pos)
    A = T.energy(T.context(_zeroed(system, hot), pos)) - ebond  # hot-hot
    B = T.energy(T.context(_zeroed(system, cold), pos))  # cold-cold + bonded
    U_hc = full - A - B
    scaled = T.copy_system(system)
    rest2.apply_rest2(scaled, hot)
    c = T.context(scaled, pos)
    rest2.set_scale(c, s)
    want = s * A + math.sqrt(s) * U_hc + B
    assert abs(T.energy(c) - want) < 1e-6 * max(1.0, abs(want))
    # the explicit-parameter reference (no offsets) agrees too
    ref = T.energy(T.context(T.explicitly_scaled(system, hot, s), pos))
    assert abs(T.energy(c) - ref) < 1e-6 * max(1.0, abs(ref))


def test_config_hot_host_all_validation_and_auto_t_max():
    base = dict(h1="A", h2="B", h3="C", platform="Reference")
    assert not Config(**base, rest2_hot_host="all")._rest2_errors()
    c = Config(**base)
    t = c.rest2_t_max(n_hot=346)
    assert t < c.rest2_t_max(n_hot=186) < c.rest2_t_max(n_hot=74)
    # two-ceiling rule: sqrt(s_min) = 1 - 5 sqrt(1 / (7.7 * 346))
    sq = 1.0 - 5 * math.sqrt(1.0 / (7.7 * 346))
    assert t == pytest.approx(300.0 / sq**2)
    assert t == pytest.approx(367.8, abs=0.1)

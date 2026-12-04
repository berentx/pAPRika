"""Small periodic toy systems for the REST2 tests (no AMBER, no GPU)."""

from __future__ import annotations

import math

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

GUEST = [0, 1, 2, 3]
GUEST_Q = [-0.45, 0.15, -0.25, -0.45]  # net -1, like a-but
BOX_NM = 2.6


def toy_system(n_env: int = 60, seed: int = 7, dispersion: bool = True):
    """(system, topology, positions): a 4-atom charged guest chain (bonds,
    angles, two proper torsions, one improper-like torsion, scaled 1-4
    exceptions), a 2-atom 'host', and n_env charged LJ 'solvent' particles,
    neutral overall, PME with a 0.9 nm cutoff in a 2.6 nm cube."""
    rng = np.random.default_rng(seed)
    top = app.Topology()
    chain = top.addChain()
    res_g = top.addResidue("LIG", chain)
    for i in range(4):
        top.addAtom(f"C{i}", app.element.carbon, res_g)
    res_h = top.addResidue("MOL", chain)
    for i in range(2):
        top.addAtom(f"H{i}", app.element.oxygen, res_h)
    for i in range(n_env):
        r = top.addResidue("ENV", chain)
        top.addAtom("X", app.element.neon, r)
    n = 6 + n_env

    system = openmm.System()
    for i in range(n):
        system.addParticle(12.0 if i < 6 else 20.0)
    a = BOX_NM
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(a, 0, 0), openmm.Vec3(0, a, 0), openmm.Vec3(0, 0, a)
    )

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9)
    nb.setUseDispersionCorrection(dispersion)
    for q in GUEST_Q:
        nb.addParticle(q, 0.34, 0.45)
    nb.addParticle(0.3, 0.30, 0.6)  # host
    nb.addParticle(-0.3, 0.30, 0.6)
    q_env = [0.5 if i % 2 else -0.5 for i in range(n_env)]
    q_env[0] += 1.0  # neutralise the guest's -1
    for q in q_env:
        nb.addParticle(q, 0.30, 0.5)
    # guest exclusions / 1-4 exceptions
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
        nb.addException(i, j, 0.0, 0.1, 0.0)
    nb.addException(0, 3, GUEST_Q[0] * GUEST_Q[3] / 1.2, 0.34, 0.45 / 2.0)
    nb.addException(4, 5, 0.0, 0.1, 0.0)
    system.addForce(nb)

    bonds = openmm.HarmonicBondForce()
    for i, j in ((0, 1), (1, 2), (2, 3), (4, 5)):
        bonds.addBond(i, j, 0.153, 2.0e5)
    system.addForce(bonds)
    angles = openmm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, math.radians(112), 400.0)
    angles.addAngle(1, 2, 3, math.radians(112), 400.0)
    system.addForce(angles)
    tors = openmm.PeriodicTorsionForce()
    tors.addTorsion(0, 1, 2, 3, 3, 0.0, 6.0)
    tors.addTorsion(0, 1, 2, 3, 1, math.pi, 3.0)
    tors.addTorsion(0, 2, 1, 3, 2, math.pi, 4.0)  # improper-like
    tors.addTorsion(0, 1, 2, 4, 2, 0.0, 0.0)  # zero term (skipped)
    system.addForce(tors)

    pos = np.zeros((n, 3))
    pos[0:4] = [[1.0, 1.0, 1.0], [1.15, 1.0, 1.0], [1.2, 1.14, 1.0], [1.35, 1.15, 1.06]]
    pos[4:6] = [[1.6, 1.3, 1.3], [1.75, 1.3, 1.3]]
    k = 6
    while k < n:
        p = rng.uniform(0, a, 3)
        d = pos[:k] - p
        d -= a * np.round(d / a)
        if np.min(np.linalg.norm(d, axis=1)) > 0.32:
            pos[k] = p
            k += 1
    return system, top, pos * unit.nanometer


def explicitly_scaled(system, guest, s):
    """A deep copy of `system` with the REST2 scaling applied directly to the
    parameters (no offsets / global parameters)."""
    sys2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    gset = set(guest)
    for f in sys2.getForces():
        if isinstance(f, openmm.NonbondedForce):
            for i in gset:
                q, sig, eps = f.getParticleParameters(i)
                f.setParticleParameters(i, q * math.sqrt(s), sig, eps * s)
            for k in range(f.getNumExceptions()):
                i, j, qq, sig, eps = f.getExceptionParameters(k)
                if i in gset and j in gset:
                    f.setExceptionParameters(k, i, j, qq * s, sig, eps * s)
        if isinstance(f, openmm.PeriodicTorsionForce):
            for t in range(f.getNumTorsions()):
                a, b, c, d, per, ph, kk = f.getTorsionParameters(t)
                if {a, b, c, d} <= gset:
                    f.setTorsionParameters(t, a, b, c, d, per, ph, kk * s)
    return sys2


def copy_system(system):
    return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))


def context(system, positions, platform="Reference"):
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName(platform),
    )
    ctx.setPositions(positions)
    return ctx


def energy(ctx, groups=-1):
    st = ctx.getState(getEnergy=True, groups=groups)
    return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def forces(ctx):
    st = ctx.getState(getForces=True)
    return st.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )

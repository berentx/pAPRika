"""Toy pull free energy with and without the REST2 ramp (CPU/Reference).

A charged 4-atom guest (net -1, torsions, 1-4 exceptions) is pulled away from
a fixed +1 'host' site in vacuum by a harmonic distance restraint whose target
moves r_0 -> r_N. The pull free energy is computed

  off   : TI over the restraint target at s = 1 in every window
  on    : TI over the target with the guest REST2-scaled per the workflow's
          ramp schedule, plus W_rest2 = ∫<dU/ds> ds
  on-noW: the same without W_rest2 (wrong)

Uses the workflow's rest2 module (apply_rest2, set_scale, duds, rest2_work's
trapezoid weights and paprika's blocking SEM).
"""

from __future__ import annotations

import math

import numpy as np
import openmm
import openmm.unit as unit

from paprika.workflows.apr import rest2

KT = 0.0083144626 * 300.0  # kJ/mol


def build(host_q: float = 1.0, pme: bool = False):
    """pme: 3 nm periodic box, PME (0.9 nm cutoff), plus a held counter-charge
    so the box is neutral at s = 1 and NON-neutral at s < 1 (the guest's -1
    becomes -sqrt(s)); otherwise vacuum, no cutoff."""
    system = openmm.System()
    masses = [12.0] * 4 + [100.0] + ([100.0] if pme else [])
    for m in masses:
        system.addParticle(m)
    nb = openmm.NonbondedForce()
    if pme:
        nb.setNonbondedMethod(openmm.NonbondedForce.PME)
        nb.setCutoffDistance(0.9)
        system.setDefaultPeriodicBoxVectors(
            openmm.Vec3(3, 0, 0), openmm.Vec3(0, 3, 0), openmm.Vec3(0, 0, 3)
        )
    else:
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    q = [-0.45, 0.15, -0.25, -0.45]
    for qi in q:
        nb.addParticle(qi, 0.34, 0.45)
    nb.addParticle(host_q, 0.30, 0.6)  # host site
    if pme:
        nb.addParticle(1.0 - host_q, 0.30, 0.6)  # counter-charge, held
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
        nb.addException(i, j, 0.0, 0.1, 0.0)
    nb.addException(0, 3, q[0] * q[3] / 1.2, 0.34, 0.45 / 2.0)
    system.addForce(nb)
    b = openmm.HarmonicBondForce()
    for i, j in ((0, 1), (1, 2), (2, 3)):
        b.addBond(i, j, 0.153, 2.0e5)
    system.addForce(b)
    a = openmm.HarmonicAngleForce()
    a.addAngle(0, 1, 2, math.radians(112), 400.0)
    a.addAngle(1, 2, 3, math.radians(112), 400.0)
    system.addForce(a)
    t = openmm.PeriodicTorsionForce()
    t.addTorsion(0, 1, 2, 3, 3, 0.0, 6.0)
    t.addTorsion(0, 1, 2, 3, 1, math.pi, 3.0)
    system.addForce(t)
    hold = openmm.CustomExternalForce("5000*(x^2+y^2+z^2)")
    hold.addParticle(4, [])
    if pme:
        far = openmm.CustomExternalForce("5000*(x^2+(y-1.5)^2+(z-1.5)^2)")
        far.addParticle(5, [])
        system.addForce(far)
    system.addForce(hold)
    pull = openmm.CustomBondForce("0.5*kpull*(r-r0)^2")
    pull.addGlobalParameter("kpull", 1000.0)  # kJ/mol/nm^2
    pull.addGlobalParameter("r0", 0.4)
    pull.addBond(4, 0, [])
    pull.setForceGroup(10)
    system.addForce(pull)
    pos = np.array(
        [[0.4, 0, 0], [0.55, 0, 0], [0.6, 0.14, 0], [0.75, 0.15, 0.06], [0, 0, 0]]
    )
    if pme:
        pos = np.vstack([pos, [0.0, 1.5, 1.5]])
    return system, pos * unit.nanometer


def scales(n, ramp, t_max, t0=300.0):
    out = []
    for i in range(n):
        k = min(i, ramp, n - 1 - i)
        out.append(t0 / (t0 * (t_max / t0) ** (k / ramp)))
    return out


def run_window(args):
    r0, s, use_rest2, n_equil, n_samples, stride, seed, host_q, pme = args
    system, pos = build(host_q, pme)
    if use_rest2:
        rest2.apply_rest2(system, [0, 1, 2, 3])
    integ = openmm.LangevinMiddleIntegrator(300, 5.0, 0.001)
    integ.setRandomNumberSeed(seed)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("Reference"))
    x0 = np.array(pos.value_in_unit(unit.nanometer))
    x0[:4, 0] += r0 - 0.4
    ctx.setPositions(x0 * unit.nanometer)
    ctx.setParameter("r0", r0)
    if use_rest2:
        rest2.set_scale(ctx, s)
    ctx.setVelocitiesToTemperature(300, seed)
    integ.step(n_equil)
    dudr, duds = [], []
    for _ in range(n_samples):
        integ.step(stride)
        st = ctx.getState(getPositions=True)
        x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        r = float(np.linalg.norm(x[0] - x[4]))
        dudr.append(-1000.0 * (r - r0))  # dU/dr0
        if use_rest2:
            duds.append(rest2.duds(ctx, s))
    return np.array(dudr), np.array(duds)


def _sem(x):
    return rest2._block_sem(np.asarray(x))


def compute(
    n_windows=13,
    r_first=0.4,
    r_last=1.6,
    ramp=3,
    t_max=600.0,
    n_equil=5000,
    n_samples=600,
    stride=100,
    seed=11,
    processes=1,
    host_q=1.0,
    pme=False,
):
    """Return dict with dG_off, dG_on, dG_on_noW, W_rest2 and their SEMs (kJ/mol)."""
    r0s = np.linspace(r_first, r_last, n_windows)
    s_on = scales(n_windows, ramp, t_max)
    jobs = []
    for mode in (False, True):
        for k, r0 in enumerate(r0s):
            s = s_on[k] if mode else 1.0
            jobs.append(
                (float(r0), s, mode, n_equil, n_samples, stride, seed + k, host_q, pme)
            )
    if processes > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(processes) as pool:
            res = pool.map(run_window, jobs)
    else:
        res = [run_window(j) for j in jobs]
    off, on = res[:n_windows], res[n_windows:]
    wr = rest2.trapezoid_weights(r0s)
    ws = rest2.trapezoid_weights(np.array(s_on))

    def integ(w, data):
        m = np.array([d.mean() for d in data])
        e = np.array([_sem(d) for d in data])
        return float(w @ m), float(np.sqrt(np.sum((w * e) ** 2)))

    g_off, e_off = integ(wr, [d[0] for d in off])
    g_pull_on, e_pull_on = integ(wr, [d[0] for d in on])
    W, eW = integ(ws, [d[1] for d in on])
    return {
        "dG_off": g_off,
        "sem_off": e_off,
        "dG_on": g_pull_on + W,
        "sem_on": math.hypot(e_pull_on, eW),
        "dG_on_noW": g_pull_on,
        "sem_on_noW": e_pull_on,
        "W_rest2": W,
        "sem_W": eW,
        "s": s_on,
        "r0": r0s.tolist(),
        "mean_duds": [float(d[1].mean()) for d in on],
    }

"""A tiny non-periodic APR ladder for the REMD tests (Reference platform, no
AMBER / tleap / GPU): a 6-atom ring 'host' (MOL), a 4-atom charged chain
'guest' (LIG) on the ring axis, and the three dummies. Every window gets the
workflow's real restraints (paprika DAT restraints applied with
apply_dat_restraint, positional dummy restraints from one reference PDB) and,
optionally, REST2 terms on the pull windows."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import parmed as pmd

from paprika import restraints as pr
from paprika.io import save_restraints
from paprika.restraints.openmm import apply_dat_restraint, apply_positional_restraints
from paprika.restraints.restraints import create_window_list
from paprika.restraints.utils import parse_window
from paprika.workflows.apr import rest2
from paprika.workflows.apr.restraints import (
    setup_guest_restraints,
    setup_guest_wall_restraints,
    setup_static_restraints,
)

TAG = "uu"
ATTACH = [0.0, 0.5, 1.0]
PULL = [6.0, 6.5, 7.0, 7.5, 8.0]
SCALES = [1.0, 0.8, 0.7, 0.8, 1.0]
GUEST_Q = [-0.4, 0.1, -0.3, -0.4]
# zig-zag chain (Å) along -z from G1 = C1; no collinear triples
GUEST_XYZ = [(0.0, 0.0, 1.5), (0.8, 0.0, 0.9), (0.0, 0.2, 0.3), (0.8, 0.5, -0.3)]


def structure() -> pmd.Structure:
    s = pmd.Structure()
    xyz = []
    for i in range(6):
        a = 2 * math.pi * i / 6
        s.add_atom(pmd.Atom(name=f"C{i + 1}", atomic_number=6, mass=12.0), "MOL", 1)
        xyz.append([4.0 * math.cos(a), 4.0 * math.sin(a), 0.0])
    for i, p in enumerate(GUEST_XYZ):
        s.add_atom(pmd.Atom(name=f"C{i + 1}", atomic_number=6, mass=12.0), "LIG", 2)
        xyz.append(list(p))
    for k, (x, y, z) in enumerate([(0, 0, 7.5), (0, 0, 10.5), (0, -2.2, 12.7)]):
        s.add_atom(
            pmd.Atom(name="DUM", atomic_number=82, mass=207.0), f"DM{k + 1}", 3 + k
        )
        xyz.append([x, y, z])
    s.coordinates = np.array(xyz)
    return s


MASKS = {
    "H1": ":MOL@C1",
    "H2": ":MOL@C3",
    "H3": ":MOL@C5",
    "D1": ":DM1",
    "D2": ":DM2",
    "D3": ":DM3",
    "G1": ":LIG@C1",
    "G2": ":LIG@C4",
}
HOST = list(range(6))
GUEST = list(range(6, 10))


def base_system() -> openmm.System:
    s = openmm.System()
    for m in [12.0] * 10 + [207.0] * 3:
        s.addParticle(m)
    bonds = openmm.HarmonicBondForce()
    ring = [(i, (i + 1) % 6) for i in range(6)]
    for i, j in ring:
        bonds.addBond(i, j, 0.4, 5.0e4)
    for i, j in ((6, 7), (7, 8), (8, 9)):
        r0 = float(np.linalg.norm(np.subtract(GUEST_XYZ[i - 6], GUEST_XYZ[j - 6])))
        bonds.addBond(i, j, 0.1 * r0, 5.0e4)
    s.addForce(bonds)
    g = np.array(GUEST_XYZ) * 0.1

    def ang(i, j, k):
        a, b = g[i] - g[j], g[k] - g[j]
        return math.acos(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))

    angles = openmm.HarmonicAngleForce()
    angles.addAngle(6, 7, 8, ang(0, 1, 2), 200.0)
    angles.addAngle(7, 8, 9, ang(1, 2, 3), 200.0)
    s.addForce(angles)
    tors = openmm.PeriodicTorsionForce()
    tors.addTorsion(6, 7, 8, 9, 2, 0.0, 2.0)
    s.addForce(tors)
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for _ in HOST:
        nb.addParticle(0.1, 0.30, 0.4)
    for q in GUEST_Q:
        nb.addParticle(q, 0.30, 0.4)
    for _ in range(3):
        nb.addParticle(0.0, 0.1, 0.0)
    pairs = ring + [(6, 7), (7, 8), (8, 9), (6, 8), (7, 9)]
    for i, j in pairs:
        nb.addException(i, j, 0.0, 0.1, 0.0)
    nb.addException(6, 9, GUEST_Q[0] * GUEST_Q[3] / 1.2, 0.3, 0.2)
    s.addForce(nb)
    return s


def torsion_restraint(struct, windows):
    """A host-conformational-like dihedral (λ-ramped in attach, constant in
    pull) with its target near 180° so the wrap of the difference matters."""
    r = pr.DAT_restraint()
    r.mask1, r.mask2, r.mask3, r.mask4 = ":MOL@C2", ":MOL@C1", ":LIG@C1", ":LIG@C2"
    r.topology = struct
    r.auto_apr = True
    r.continuous_apr = True
    r.amber_index = False
    r.attach["target"] = 175.0
    r.attach["fraction_list"] = ATTACH
    r.attach["fc_final"] = 6.0
    r.pull["target_final"] = 175.0
    r.pull["num_windows"] = windows[1]
    r.release["target"] = 175.0
    r.release["fraction_list"] = []
    r.release["fc_final"] = 6.0
    r.initialize()
    return [r]


def window_positions(struct, window: str) -> np.ndarray:
    """Å; pull windows have the guest moved along -z (away from D1)."""
    xyz = struct.coordinates.copy()
    n, phase = parse_window(window)
    if phase == "pull":
        xyz[GUEST, 2] -= PULL[n] - PULL[0]
    return xyz


def make_ladder(
    root: Path,
    rest2_on=True,
    wall=True,
    torsion=False,
    seed=3,
    attach_scales=None,
    pull_scales=None,
) -> dict:
    """Write <root>/<TAG>/{complex/solvated.pdb, windows/<w>/...}: system.xml,
    system.pdb, minimized.pdb, equilibration.rst (+ rest2.json) per window
    and the restraint JSONs. Returns {"windows": [...], "struct": ...}.
    `attach_scales` (one s per attach window of the ladder) also puts the
    REST2 terms on the attach windows (rest2_ramp_phase: attach);
    `pull_scales` replaces SCALES for the pull windows."""
    struct = structure()
    windows = (len(ATTACH), len(PULL), 0)
    T = Path(root) / TAG
    wdir = T / "windows"
    (T / "complex").mkdir(parents=True, exist_ok=True)
    wdir.mkdir(parents=True, exist_ok=True)
    ref_pdb = T / "complex" / "solvated.pdb"
    struct.save(str(ref_pdb), overwrite=True)

    m = MASKS
    static = setup_static_restraints(
        str(ref_pdb), list(windows), m["H1"], m["H2"], m["H3"], m["D1"], m["D2"],
        m["D3"], m["G1"], m["G2"], k_host_dist=20.0, k_host_angle=250.0,
    )  # fmt: skip
    guest = setup_guest_restraints(
        struct, m["D1"], m["D2"], m["G1"], m["G2"], initial_distance=PULL[0],
        final_distance=PULL[-1], windows=list(windows), attach_fractions=ATTACH,
        release_fractions=[], k_dist=6.0, k_angle=100.0, target_list=PULL,
        k_beta=25.0, beta_target="auto",
    )  # fmt: skip
    host = torsion_restraint(struct, windows) if torsion else []
    walls = (
        setup_guest_wall_restraints(
            struct, ":MOL", m["G1"], list(windows), ATTACH, r_wall=4.0, k_wall=10.0
        )
        if wall
        else []
    )
    save_restraints(static + host + guest, filepath=str(wdir / "restraints.json"))
    save_restraints(host, filepath=str(wdir / "host_restraints.json"))
    save_restraints(guest, filepath=str(wdir / "guest_restraints.json"))

    rng = np.random.default_rng(seed)
    names = create_window_list(guest)
    for w in names:
        n, phase = parse_window(w)
        d = wdir / w
        d.mkdir(exist_ok=True)
        system = base_system()
        apply_positional_restraints(str(ref_pdb), system, force_group=15)
        for r in static:
            apply_dat_restraint(system, r, phase, n, force_group=10)
        for r in guest:
            apply_dat_restraint(system, r, phase, n, force_group=11)
        for r in host:
            apply_dat_restraint(system, r, phase, n, force_group=12)
        if phase == "attach":
            for r in walls:
                apply_dat_restraint(system, r, "attach", n, force_group=13)
        s_w = None
        if phase == "pull" and rest2_on:
            s_w = (SCALES if pull_scales is None else pull_scales)[n]
        elif phase == "attach" and rest2_on and attach_scales is not None:
            s_w = attach_scales[n]
        if s_w is not None:
            counts = rest2.apply_rest2(system, GUEST)
            rest2.write_meta(d, s_w, 300.0, counts)
        (d / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
        win = struct.copy(pmd.Structure)
        win.coordinates = window_positions(struct, w)
        win.save(str(d / "system.pdb"), overwrite=True)
        win.save(str(d / "minimized.pdb"), overwrite=True)
        ctx = openmm.Context(
            system,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )
        if s_w is not None:
            rest2.set_scale(ctx, s_w)
        ctx.setPositions(win.coordinates * 0.1)
        openmm.LocalEnergyMinimizer.minimize(ctx, 1.0, 500)
        ctx.setVelocitiesToTemperature(300.0, int(rng.integers(1 << 30)))
        st = ctx.getState(getPositions=True, getVelocities=True)
        (d / "equilibration.rst").write_text(openmm.XmlSerializer.serialize(st))
    return {"windows": names, "struct": struct, "dir": wdir}


def perturbed(struct, window: str, rng, sigma_ang=0.3) -> np.ndarray:
    """nm positions near a window's pose (non-zero restraint energies)."""
    xyz = window_positions(struct, window)
    return (xyz + rng.normal(0.0, sigma_ang, xyz.shape)) * 0.1


def pdb_topology(path: Path):
    return app.PDBFile(str(path)).topology


__all__ = ["make_ladder", "perturbed", "TAG", "GUEST", "HOST", "unit"]

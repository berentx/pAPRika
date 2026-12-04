"""
Stage: minimize + NVT + NPT equilibration of the per-tag solvated complex.

Heavy-atom positional restraints on host + guest hold the bound state while
solvent + ions relax around it; dummy atoms are restrained at all times by
the standard paprika positional restraints (applied later in production
too). Output: <tag>/equil.{pdb,rst7}.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import parmed as pmd

from paprika.restraints.openmm import apply_positional_restraints

from ..common.engine import (
    check_cupotential_box,
    convert_system,
    langevin_integrator,
    monte_carlo_barostat,
)
from ..common.openmm_run import make_simulation
from .config import Config
from .paths import paths
from .system import create_system

logger = logging.getLogger("equil")


def _heavy_guest_indices(cfg: Config, struct: pmd.Structure) -> list[int]:
    # Restrain only the GUEST heavy atoms during shared equilibration — this
    # holds the guest in its bound pose while letting the HOST (αCD) relax
    # freely. Previously host+guest were both restrained ("relax solvent
    # only"), which left the αCD rigid going into the attach phase and biased
    # the attach ΔG vs the validated paprika reference (which never
    # positionally restrains the host).
    return [
        i
        for i, a in enumerate(struct.atoms)
        if a.residue.name == cfg.guest_resname and a.atomic_number > 1
    ]


def _make_positional_restraint(
    positions_nm: np.ndarray, atom_idxs: list[int], k_kcal_per_mol_A2: float
) -> openmm.CustomExternalForce:
    f = openmm.CustomExternalForce("k_eq*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    f.addGlobalParameter(
        "k_eq", k_kcal_per_mol_A2 * unit.kilocalories_per_mole / unit.angstrom**2
    )
    f.addPerParticleParameter("x0")
    f.addPerParticleParameter("y0")
    f.addPerParticleParameter("z0")
    for i in atom_idxs:
        f.addParticle(
            int(i), [positions_nm[i, 0], positions_nm[i, 1], positions_nm[i, 2]]
        )
    return f


def _box_lengths_angles(box_vectors) -> list:
    """[a, b, c, alpha, beta, gamma] (Å, degrees) from OpenMM box vectors."""
    import math

    bv = np.array(
        [[v.value_in_unit(unit.angstrom) for v in row] for row in box_vectors]
    )
    a, b, c = (float(np.linalg.norm(bv[i])) for i in range(3))

    def ang(u, v, nu, nv):
        return math.degrees(math.acos(np.clip(np.dot(u, v) / (nu * nv), -1, 1)))

    return [
        a,
        b,
        c,
        ang(bv[1], bv[2], b, c),
        ang(bv[0], bv[2], a, c),
        ang(bv[0], bv[1], a, b),
    ]


def stage_equil(cfg: Config, tag: str, gpu_index: str = "0") -> None:
    P = paths(cfg)
    T = P.tag(tag)
    if T.equil_pdb.exists() and T.equil_rst7.exists():
        logger.info(f"[{tag}] equil exists, skipping")
        return
    if not T.solvated_top.exists():
        raise RuntimeError(f"[{tag}] solvated.prmtop missing; run solvate first")

    logger.info(f"[{tag}] equilibration on GPU {gpu_index}")

    prmtop = app.AmberPrmtopFile(str(T.solvated_top))
    inpcrd = app.AmberInpcrdFile(str(T.solvated_rst7))
    struct = pmd.load_file(str(T.solvated_top), str(T.solvated_rst7), structure=True)
    positions_nm = np.array([[a.xx, a.xy, a.xz] for a in struct.atoms]) * 0.1

    system = create_system(cfg, prmtop)

    # Dummy positional restraints (paprika default — strong, keeps lab frame).
    apply_positional_restraints(str(T.solvated_pdb), system, force_group=15)

    # Positional restraints on the GUEST heavy atoms only — host (αCD) and
    # solvent relax freely (see _heavy_guest_indices).
    heavy = _heavy_guest_indices(cfg, struct)
    pos_force = _make_positional_restraint(positions_nm, heavy, cfg.equil_restraint_k)
    pos_force.setForceGroup(14)
    system.addForce(pos_force)

    temp = float(cfg.temperature_K) * unit.kelvin
    dt_ps = cfg.timestep_ps()

    if cfg.engine == "openmm":
        integrator = openmm.LangevinMiddleIntegrator(
            temp, 1.0 / unit.picoseconds, dt_ps * unit.picoseconds
        )
    else:
        if inpcrd.boxVectors is not None:
            check_cupotential_box(
                inpcrd.boxVectors, 0.9, fresh=True, where=f"{tag} equilibration"
            )
        system = convert_system(system, cfg.engine)
        integrator = langevin_integrator(
            cfg.engine, temp, 1.0 / unit.picoseconds, dt_ps * unit.picoseconds
        )
    sim = make_simulation(
        prmtop.topology,
        system,
        integrator,
        platform=cfg.platform,
        device_index=gpu_index,
    )
    sim.context.setPositions(inpcrd.positions)
    if inpcrd.boxVectors is not None:
        sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)

    logger.info(f"[{tag}]   minimize ({cfg.equil_minimize_iter} iter)…")
    sim.minimizeEnergy(maxIterations=cfg.equil_minimize_iter)
    sim.context.setVelocitiesToTemperature(temp)

    nvt_steps = max(100, int(cfg.equil_nvt_ps / dt_ps))
    npt_steps = max(100, int(cfg.equil_npt_ps / dt_ps))

    sim.reporters.append(
        app.StateDataReporter(
            sys.stdout,
            max(500, nvt_steps // 20),
            step=True,
            potentialEnergy=True,
            temperature=True,
            volume=True,
            density=True,
            speed=True,
        )
    )

    logger.info(f"[{tag}]   NVT-restrained {cfg.equil_nvt_ps} ps ({nvt_steps} steps)")
    sim.step(nvt_steps)

    if cfg.implicit:
        logger.info(f"[{tag}]   implicit solvent: no NPT stage")
    else:
        if cfg.engine == "openmm":
            barostat = openmm.MonteCarloBarostat(1.0 * unit.atmosphere, temp, 25)
        else:
            barostat = monte_carlo_barostat(cfg.engine, 1.0 * unit.atmosphere, temp, 25)
        system.addForce(barostat)
        sim.context.reinitialize(preserveState=True)
        logger.info(
            f"[{tag}]   NPT-restrained {cfg.equil_npt_ps} ps ({npt_steps} steps)"
        )
        sim.step(npt_steps)

    state = sim.context.getState(
        getPositions=True, getVelocities=True, enforcePeriodicBox=False
    )
    positions = state.getPositions()
    out = pmd.load_file(str(T.solvated_top))
    for i, atom in enumerate(out.atoms):
        p = positions[i].value_in_unit(unit.angstrom)
        atom.xx, atom.xy, atom.xz = p
    if not cfg.implicit:
        out.box = _box_lengths_angles(state.getPeriodicBoxVectors())

    # temp + rename: equil.{pdb,rst7} existing means equilibration finished.
    tmp_pdb = T.equil_pdb.with_name("equil_tmp.pdb")
    tmp_rst = T.equil_rst7.with_name("equil_tmp.rst7")
    out.save(str(tmp_pdb), overwrite=True)
    out.save(str(tmp_rst), format="rst7", overwrite=True)
    os.replace(tmp_pdb, T.equil_pdb)
    os.replace(tmp_rst, T.equil_rst7)
    logger.info(f"[{tag}] equil → {T.equil_pdb}")

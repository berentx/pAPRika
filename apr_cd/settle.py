"""
Stage: free-axis settle to find the true bound-state depth.

Applies all static and conformational restraints EXCEPT the D1↔G1 distance
restraint (the pull CV), letting the guest find its equilibrium depth along
the pull axis. The resulting structure is used as the geometric input for
stage_reinit, which re-places the guest at configured r0 for APR.

Restraints applied (all at full fc, no λ-scaling):
  1. Static: D1-H1 distance + 5 angle/dihedral that anchor host in lab frame
  2. Host glycosidic harmonic (flat_bottom_width=0.0 — pure harmonic keeps
     host near targets during free-axis run)
  3. D2-D1-G1 = 180°  (pull-axis direction)
  4. D1-G1-G2 = 180°  (guest internal orientation)
  5. D1↔G1 axis walls: lower at settle_lower_wall (prevents collapse),
     upper at settle_upper_wall (prevents cavity exit)

The D1↔G1 distance is unconstrained — the guest slides freely along the
pull axis to its energy minimum.

Output:
  <tag>/settle.{pdb,rst7}  — solvated snapshot at equilibrium depth;
                             used by stage_reinit as the source conformation
  <tag>/settle_r0.json     — measured mean D1↔G1 distance (informational)
  <tag>/settle.dcd         — trajectory for diagnostics
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import parmed as pmd
from rdkit import Chem

from paprika.restraints.openmm import apply_positional_restraints, apply_dat_restraint

from _config import C, paths, timestep_ps
from build import get_tag_anchors
from restraints import (setup_static_restraints,
                        setup_host_conformational_restraints,
                        setup_guest_restraints,
                        setup_settle_axis_walls)


logger = logging.getLogger('settle')

GLUCOPYRANOSE = 'O1C(O)CCCC1'


def _resolve_atom_idx(struct: pmd.Structure, mask: str) -> int:
    from parmed.amber.mask import AmberMask
    selected = list(AmberMask(struct, mask).Selected())
    if len(selected) != 1:
        raise RuntimeError(f'mask {mask!r} matched {len(selected)} atoms (need 1)')
    return selected[0]


def stage_settle(tag: str, gpu_index: str = '0') -> None:
    """Run free-axis settle for `tag`. Idempotent."""
    P = paths()
    T = P.tag(tag)

    if T.settle_rst7.exists() and T.settle_r0_json.exists():
        logger.info(f'[{tag}] settle exists, skipping')
        return
    if not T.equil_rst7.exists():
        raise RuntimeError(f'[{tag}] equil missing; run equil first')

    logger.info(f'[{tag}] settle on GPU {gpu_index} '
                f'({C.settle_ns} ns, D1-G1 walls '
                f'[{C.settle_lower_wall:.1f}, {C.settle_upper_wall:.1f}] Å)')

    # ── Anchor masks ─────────────────────────────────────────────────────────
    g1, g2 = get_tag_anchors(tag)
    host_mask = f':{C.host_resname}'
    G1 = f':{C.guest_resname}&@{g1}'
    G2 = f':{C.guest_resname}&@{g2}'
    D1, D2, D3 = ':DM1', ':DM2', ':DM3'

    # ── Load vacuum structure for restraint mask resolution ───────────────────
    vac_struct = pmd.load_file(str(T.vac_top), str(T.vac_rst7), structure=True)

    host_pdb_tmp = T.complex_dir / 'apr_host.pdb'
    vac_struct[host_mask].save(str(host_pdb_tmp), overwrite=True)
    host_mol = Chem.MolFromPDBFile(str(host_pdb_tmp), removeHs=False)
    monomers = host_mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE))
    if not (6 <= len(monomers) <= 8):
        raise RuntimeError(f'[{tag}] expected 6–8 glucopyranose monomers, '
                           f'got {len(monomers)}')

    if C.h1 and C.h2 and C.h3:
        H1, H2, H3 = (f'{host_mask}&@{x}' for x in (C.h1, C.h2, C.h3))
    else:
        H1 = f'{host_mask}&@{monomers[0][1]+1}'
        H2 = f'{host_mask}&@{monomers[2][1]+1}'
        H3 = f'{host_mask}&@{monomers[-2][1]+1}'

    # Minimal 3-window schedule to satisfy DAT_restraint initialization.
    attach_fracs = [0.0, 0.5, 1.0]
    release_fracs = [1.0, 0.5, 0.0]
    windows = (len(attach_fracs), 2, len(release_fracs))
    last_attach = len(attach_fracs) - 1

    # ── Build restraints ──────────────────────────────────────────────────────
    static = setup_static_restraints(
        vac_struct, list(windows), H1, H2, H3, D1, D2, D3, G1, G2,
        k_host_dist=C.k_host_static)

    # Pure harmonic (width=0) keeps host near glycosidic targets during the
    # free-axis run. Flat-bottom is applied in production via system.xml.
    host_conf = (setup_host_conformational_restraints(
        vac_struct, host_mask, monomers, host_mol, list(windows),
        attach_fracs, release_fracs, fc=C.host_fc,
        flat_bottom_width=0.0)
        if C.host_fc > 0.0 else [])

    # Extract only the two angle terms (skip D1-G1 distance — free coordinate).
    guest_all = setup_guest_restraints(
        vac_struct, D1, D2, G1, G2,
        initial_distance=C.r0, final_distance=C.r0 + 1.0,
        windows=list(windows),
        attach_fractions=attach_fracs, release_fractions=release_fracs,
        k_dist=C.k_dist, k_angle=C.k_angle)
    guest_angles = guest_all[1:]   # [0]=D1-G1 distance; skip it

    wall = setup_settle_axis_walls(
        vac_struct, D1, G1,
        windows=list(windows),
        attach_fractions=attach_fracs,
        r_lower=C.settle_lower_wall,
        r_upper=C.settle_upper_wall,
        k_wall=C.settle_cavity_k)

    # ── Build OpenMM system ───────────────────────────────────────────────────
    prmtop = app.AmberPrmtopFile(str(T.solvated_top))
    inpcrd = app.AmberInpcrdFile(str(T.equil_rst7))

    system = prmtop.createSystem(
        nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds, rigidWater=True)

    apply_positional_restraints(str(T.solvated_pdb), system, force_group=15)

    for r in static:
        apply_dat_restraint(system, r, 'attach', last_attach, force_group=10)
    for r in host_conf:
        apply_dat_restraint(system, r, 'attach', last_attach, force_group=12)
    for r in guest_angles:
        apply_dat_restraint(system, r, 'attach', last_attach, force_group=11)
    for r in wall:
        apply_dat_restraint(system, r, 'attach', 0, force_group=13)

    temp = float(C.temperature_K) * unit.kelvin
    dt_ps = timestep_ps()
    integrator = openmm.LangevinMiddleIntegrator(
        temp, 1.0 / unit.picoseconds, dt_ps * unit.picoseconds)
    barostat = openmm.MonteCarloBarostat(1.0 * unit.atmosphere, temp, 25)
    system.addForce(barostat)

    platform = openmm.Platform.getPlatformByName('CUDA')
    sim = app.Simulation(prmtop.topology, system, integrator, platform,
                         {'CudaDeviceIndex': str(gpu_index),
                          'CudaPrecision': 'mixed'})
    sim.context.setPositions(inpcrd.positions)
    if inpcrd.boxVectors is not None:
        sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
    sim.context.setVelocitiesToTemperature(temp)

    total_steps = max(1000, int(C.settle_ns * 1000.0 / dt_ps))
    report_every = max(500, total_steps // 20)
    sim.reporters.append(app.StateDataReporter(
        sys.stdout, report_every,
        step=True, potentialEnergy=True, temperature=True,
        volume=True, speed=True))

    dcd_interval = max(100, int(10.0 / dt_ps))
    dcd_path = T.settle_dcd
    sim.reporters.append(app.DCDReporter(str(dcd_path), dcd_interval))

    logger.info(f'[{tag}] settle MD: {C.settle_ns:.1f} ns ({total_steps} steps)')
    sim.step(total_steps)

    # ── Save final structure ──────────────────────────────────────────────────
    state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
    positions = state.getPositions()
    bv = state.getPeriodicBoxVectors()
    bv_ang = np.array([[v.value_in_unit(unit.angstrom) for v in row] for row in bv])

    out = pmd.load_file(str(T.solvated_top))
    for i, atom in enumerate(out.atoms):
        p = positions[i].value_in_unit(unit.angstrom)
        atom.xx, atom.xy, atom.xz = p
    a, b, c = (np.linalg.norm(bv_ang[i]) for i in range(3))
    alpha = math.degrees(math.acos(np.clip(np.dot(bv_ang[1], bv_ang[2]) / (b*c), -1, 1)))
    beta  = math.degrees(math.acos(np.clip(np.dot(bv_ang[0], bv_ang[2]) / (a*c), -1, 1)))
    gamma = math.degrees(math.acos(np.clip(np.dot(bv_ang[0], bv_ang[1]) / (a*b), -1, 1)))
    out.box = [a, b, c, alpha, beta, gamma]
    out.save(str(T.settle_pdb), overwrite=True)
    out.save(str(T.settle_rst7), format='rst7', overwrite=True)

    # ── Measure D1↔G1 distance from latter half of DCD ───────────────────────
    import MDAnalysis as mda
    sol_struct = pmd.load_file(str(T.solvated_top), str(T.equil_rst7), structure=True)
    D1_idx = _resolve_atom_idx(sol_struct, D1)
    G1_idx = _resolve_atom_idx(sol_struct, G1)

    u = mda.Universe(str(T.solvated_top), str(dcd_path))
    n_frames = len(u.trajectory)
    distances = []
    for ts in u.trajectory[n_frames // 2:]:
        pos = u.atoms.positions
        distances.append(float(np.linalg.norm(pos[G1_idx] - pos[D1_idx])))

    r0_mean = float(np.mean(distances))
    r0_std  = float(np.std(distances))
    T.settle_r0_json.write_text(json.dumps(
        {'r0_measured': r0_mean, 'r0_std': r0_std,
         'n_samples': len(distances), 'tag': tag}, indent=2))

    logger.info(f'[{tag}] settle r0 = {r0_mean:.3f} ± {r0_std:.3f} Å '
                f'(n={len(distances)} frames)')
    logger.info(f'[{tag}] settle → {T.settle_pdb}')

"""
Stage: re-initialize geometry from settle output, placing G1 at configured r0.

Uses the same geometry pipeline as stage_build — z-align G1↔G2 axis, recenter
host to origin, optional guest flip, add dummy stack at d0 — applied to the
settled host+guest conformation. This guarantees D1-G1 = d0 = C.r0 exactly,
with no axis calculation.

Then re-solvates and runs a short NPT equilibration to relax solvent. Result:
  - Host in its equilibrated conformation (from settle)
  - Guest oriented identically to the original build
  - D1-G1 = C.r0 exactly
  - Fresh, properly relaxed solvent shell

Output:
  <tag>/reinit/equil.{pdb,rst7}  — used by SMD as start and by stage_build_systems
                                   for attach-window snapshots
  <tag>/reinit/complex/           — solvated.prmtop, solvated.rst7, solvated.pdb
"""
from __future__ import annotations

import logging
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import parmed as pmd
from parmed.amber.mask import AmberMask

from paprika.restraints.openmm import apply_positional_restraints

from _config import C, TAGS, paths, timestep_ps
from build import (get_tag_anchors, signed_d0,
                   _zalign, _recenter_host_to_origin,
                   _atom_pos, _guest_anchor_z,
                   _add_dummy_stack)


logger = logging.getLogger('reinit')


def _tleap_solvate(tag: str, pad: tuple, n_ions: int = 0,
                   with_save: bool = False) -> str:
    P = paths()
    T = P.tag(tag)
    orig_cd = T.complex_dir      # dummy mol2/frcmod live here (unchanged)
    reinit_cd = T.reinit_complex_dir
    pad_x, pad_y, pad_z = pad
    if with_save:
        save_block = ('savepdb model solvated.pdb\n'
                      'saveamberparm model solvated.prmtop solvated.rst7\n')
    else:
        save_block = 'saveamberparm model pass1.prmtop pass1.rst7\n'
    ion_block = (f'addionsrand model Na+ {n_ions}\n'
                 f'addionsrand model Cl- {n_ions}\n') if n_ions > 0 else ''
    return textwrap.dedent(f"""\
        source leaprc.{C.gaff}
        source leaprc.lipid21
        source leaprc.water.tip3p
        set default PBRadii mbondi2
        loadamberparams {(P.host_par_dir / 'host.frcmod').resolve()}
        {C.host_resname} = loadmol2 {(P.host_par_dir / 'host.mol2').resolve()}
        loadamberparams {(P.guest_par_dir / 'guest.frcmod').resolve()}
        {C.guest_resname} = loadmol2 {(P.guest_par_dir / 'guest.mol2').resolve()}
        loadamberparams {(orig_cd / 'dummy.frcmod').resolve()}
        DM1 = loadmol2 {(orig_cd / 'dm1.mol2').resolve()}
        DM2 = loadmol2 {(orig_cd / 'dm2.mol2').resolve()}
        DM3 = loadmol2 {(orig_cd / 'dm3.mol2').resolve()}
        model = loadpdb {(reinit_cd / 'apr.pdb').resolve()}
        solvateBox model TIP3PBOX {{ {pad_x:.3f} {pad_y:.3f} {pad_z:.3f} }}
        addionsrand model Na+ 0
        addionsrand model Cl- 0
        {ion_block}{save_block}quit
    """)


def stage_reinit(tag: str, gpu_index: str = '0') -> None:
    """Re-build APR geometry from settled conformation, re-solvate, equil."""
    P = paths()
    T = P.tag(tag)

    if T.reinit_equil_rst7.exists() and T.reinit_equil_pdb.exists():
        logger.info(f'[{tag}] reinit exists, skipping')
        return
    if not T.settle_rst7.exists():
        raise RuntimeError(f'[{tag}] settle missing; run settle first')

    T.reinit_complex_dir.mkdir(parents=True, exist_ok=True)

    g1, g2 = get_tag_anchors(tag)
    d0 = signed_d0(tag)
    flip = TAGS[tag]['flip_guest']
    logger.info(f'[{tag}] reinit: rebuilding geometry from settle '
                f'(flip={flip}, d0={d0:+.1f}, g1={g1})')

    # ── Extract host+guest from settle (strip water, ions, dummies) ───────────
    sol_struct = pmd.load_file(str(T.solvated_top), str(T.settle_rst7),
                               structure=True)
    hg_mask = f':{C.host_resname},{C.guest_resname}'
    hg_struct = sol_struct[hg_mask]

    # ── Apply same geometry transforms as stage_build ─────────────────────────
    # 1. z-align G1↔G2 axis.
    #
    # For flip tags (du, dd): the canonical build applies a 180° guest flip,
    # so the settled structure has C.g1 (tail, C4) *above* C.g2 (head, N1) in
    # z — opposite to the raw complex input. Calling _zalign(C.g1, C.g2) on
    # this inverted geometry requires a ~180° rotation that flips the host
    # (primary face ↔ +z becomes primary face ↔ −z), producing the wrong pull
    # direction. Detect the ordering and swap alignment atoms when needed so
    # the host always comes out in the canonical orientation (primary face at
    # +z for dd; secondary face at −z for du).
    g1_raw_z = _guest_anchor_z(hg_struct, C.g1)
    g2_raw_z = _guest_anchor_z(hg_struct, C.g2)
    if g1_raw_z > g2_raw_z:
        # Inverted settle geometry (flip-tag): align C.g2→C.g1 to +z
        hg_struct = _zalign(hg_struct, C.g2, C.g1)
        logger.info(f'[{tag}] reinit zalign swapped: '
                    f'{C.g1}_z={g1_raw_z:.2f} > {C.g2}_z={g2_raw_z:.2f}')
    else:
        hg_struct = _zalign(hg_struct, C.g1, C.g2)
    shift = _recenter_host_to_origin(hg_struct)
    logger.debug(f'[{tag}] host recentered (shift {shift})')

    # 3. Add dummy stack at d0 from G1; D1-G1 = |d0| = C.r0 exactly
    g1_pos = _atom_pos(hg_struct, g1)
    hg_struct = _add_dummy_stack(hg_struct, d0, g1_pos)

    # Verify placement
    from parmed.amber.mask import AmberMask
    G1_mask = f':{C.guest_resname}&@{g1}'
    sel = list(AmberMask(hg_struct, G1_mask).Selected())
    g1_a = hg_struct.atoms[sel[0]]
    sel_d1 = list(AmberMask(hg_struct, ':DM1').Selected())
    d1_a = hg_struct.atoms[sel_d1[0]]
    d1g1 = float(np.linalg.norm(
        np.array([g1_a.xx, g1_a.xy, g1_a.xz]) -
        np.array([d1_a.xx, d1_a.xy, d1_a.xz])))
    logger.info(f'[{tag}] reinit geometry: D1-G1 = {d1g1:.3f} Å '
                f'(target r0 = {C.r0:.3f} Å)')

    # ── Save as apr.pdb for tleap ─────────────────────────────────────────────
    apr_pdb = T.reinit_complex_dir / 'apr.pdb'
    hg_struct.save(str(apr_pdb), overwrite=True)

    # ── Re-solvate (same clearances as original solvate stage) ────────────────
    from solvate import _compute_clearances
    pad_x, pad_y, pad_z, _ = _compute_clearances()
    pad = (pad_x, pad_y, pad_z)

    reinit_cd = T.reinit_complex_dir

    # Pass 1 — count waters
    inp1 = reinit_cd / 'solvate1.tleap.in'
    inp1.write_text(_tleap_solvate(tag, pad, n_ions=0, with_save=False))
    res = subprocess.run(['tleap', '-f', inp1.name],
                         cwd=str(reinit_cd), capture_output=True, text=True, encoding='utf-8')
    if not (reinit_cd / 'pass1.prmtop').exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f'[{tag}] reinit tleap pass 1 failed')

    pre = pmd.load_file(str(reinit_cd / 'pass1.prmtop'))
    n_waters = sum(1 for r in pre.residues if r.name in ('WAT', 'HOH', 'TIP3'))
    n_ions = max(1, int(C.ion_conc_m / 55.5 * n_waters))
    logger.info(f'[{tag}] reinit solvate: {n_waters} waters, {n_ions} Na+/Cl-')

    # Pass 2 — solvate + ions + save
    inp2 = reinit_cd / 'solvate2.tleap.in'
    inp2.write_text(_tleap_solvate(tag, pad, n_ions=n_ions, with_save=True))
    res = subprocess.run(['tleap', '-f', inp2.name],
                         cwd=str(reinit_cd), capture_output=True, text=True, encoding='utf-8')
    if not T.reinit_solvated_top.exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f'[{tag}] reinit tleap pass 2 failed')

    for f in (reinit_cd / 'pass1.prmtop', reinit_cd / 'pass1.rst7'):
        f.unlink(missing_ok=True)

    # Regenerate solvated.pdb from rst7 for consistent dummy positions.
    p = pmd.load_file(str(T.reinit_solvated_top), str(T.reinit_solvated_rst7))
    p.save(str(T.reinit_solvated_pdb), overwrite=True)

    if C.use_hmr:
        from parmed.tools import HMassRepartition
        p = pmd.load_file(str(T.reinit_solvated_top))
        m_before = sum(a.mass for a in p.atoms)
        HMassRepartition(p, 3.024).execute()
        m_after = sum(a.mass for a in p.atoms)
        if abs(m_after - m_before) > 1e-3:
            raise RuntimeError(f'[{tag}] reinit HMR mass error: '
                               f'Δ={m_after - m_before:+.6f}')
        p.save(str(T.reinit_solvated_top), overwrite=True)

    # ── Short equil: relax solvent while holding solute fixed ─────────────────
    prmtop_omm = app.AmberPrmtopFile(str(T.reinit_solvated_top))
    inpcrd_omm = app.AmberInpcrdFile(str(T.reinit_solvated_rst7))
    struct_omm  = pmd.load_file(str(T.reinit_solvated_top),
                                 str(T.reinit_solvated_rst7), structure=True)
    positions_nm = np.array([[a.xx, a.xy, a.xz] for a in struct_omm.atoms]) * 0.1

    system = prmtop_omm.createSystem(
        nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds, rigidWater=True)

    apply_positional_restraints(str(T.reinit_solvated_pdb), system, force_group=15)

    heavy_idxs = [i for i, a in enumerate(struct_omm.atoms)
                  if a.residue.name in (C.host_resname, C.guest_resname)
                  and a.atomic_number > 1]
    pos_force = openmm.CustomExternalForce(
        "k_eq*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    pos_force.addGlobalParameter(
        'k_eq',
        C.equil_restraint_k * unit.kilocalories_per_mole / unit.angstrom**2)
    pos_force.addPerParticleParameter('x0')
    pos_force.addPerParticleParameter('y0')
    pos_force.addPerParticleParameter('z0')
    for i in heavy_idxs:
        pos_force.addParticle(int(i), [positions_nm[i, 0],
                                       positions_nm[i, 1],
                                       positions_nm[i, 2]])
    pos_force.setForceGroup(14)
    system.addForce(pos_force)

    temp = float(C.temperature_K) * unit.kelvin
    dt_ps = timestep_ps()
    integrator = openmm.LangevinMiddleIntegrator(
        temp, 1.0 / unit.picoseconds, dt_ps * unit.picoseconds)
    platform = openmm.Platform.getPlatformByName('CUDA')
    sim = app.Simulation(prmtop_omm.topology, system, integrator, platform,
                         {'CudaDeviceIndex': str(gpu_index),
                          'CudaPrecision': 'mixed'})
    sim.context.setPositions(inpcrd_omm.positions)
    if inpcrd_omm.boxVectors is not None:
        sim.context.setPeriodicBoxVectors(*inpcrd_omm.boxVectors)

    logger.info(f'[{tag}] reinit minimize ({C.equil_minimize_iter} iter)…')
    sim.minimizeEnergy(maxIterations=C.equil_minimize_iter)
    sim.context.setVelocitiesToTemperature(temp)

    nvt_steps = max(100, int(C.reinit_nvt_ps / dt_ps))
    npt_steps = max(100, int(C.reinit_npt_ps / dt_ps))
    report_every = max(500, (nvt_steps + npt_steps) // 20)
    sim.reporters.append(app.StateDataReporter(
        sys.stdout, report_every,
        step=True, potentialEnergy=True, temperature=True,
        volume=True, density=True, speed=True))

    logger.info(f'[{tag}] reinit NVT {C.reinit_nvt_ps} ps ({nvt_steps} steps)')
    sim.step(nvt_steps)

    barostat = openmm.MonteCarloBarostat(1.0 * unit.atmosphere, temp, 25)
    system.addForce(barostat)
    sim.context.reinitialize(preserveState=True)
    logger.info(f'[{tag}] reinit NPT {C.reinit_npt_ps} ps ({npt_steps} steps)')
    sim.step(npt_steps)

    state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
    positions = state.getPositions()
    bv = state.getPeriodicBoxVectors()
    bv_ang = np.array([[v.value_in_unit(unit.angstrom) for v in row] for row in bv])

    out = pmd.load_file(str(T.reinit_solvated_top))
    for i, atom in enumerate(out.atoms):
        p = positions[i].value_in_unit(unit.angstrom)
        atom.xx, atom.xy, atom.xz = p
    a, b, c = (np.linalg.norm(bv_ang[i]) for i in range(3))
    alpha = math.degrees(math.acos(np.clip(np.dot(bv_ang[1], bv_ang[2]) / (b*c), -1, 1)))
    beta  = math.degrees(math.acos(np.clip(np.dot(bv_ang[0], bv_ang[2]) / (a*c), -1, 1)))
    gamma = math.degrees(math.acos(np.clip(np.dot(bv_ang[0], bv_ang[1]) / (a*b), -1, 1)))
    out.box = [a, b, c, alpha, beta, gamma]

    out.save(str(T.reinit_equil_pdb), overwrite=True)
    out.save(str(T.reinit_equil_rst7), format='rst7', overwrite=True)
    logger.info(f'[{tag}] reinit → {T.reinit_equil_pdb}')

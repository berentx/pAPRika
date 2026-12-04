"""
Stage: build per-tag restraints, then seed per-pull-window starting
structures by TRANSLATING the guest along the D1↔G1 pull axis and solvating
each window independently.

This replaces the older steered-MD (SMD) seeding. The SMD ramp dragged the
guest out under the pull restraint and extracted snapshots from one
trajectory; for some orientations that path was strained (forced exit) and
produced pull free energies of the wrong sign. The translation scheme mirrors
the validated `paprika_apr.py` protocol: each pull window p### is the bound
vacuum complex with all guest atoms rigidly shifted along the D1→G1 axis to
that window's target distance, then solvated in its own box.

The pull CV still matches the APR pull restraint exactly: distance(D1, G1).
Attach windows reuse the equilibrated bound state (shared box); release
windows (only when host conformational restraints are active) reuse the last
pull window.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import parmed as pmd
from rdkit import Chem

from paprika.io import save_restraints

from _config import C, paths
from build import get_tag_anchors
from restraints import (setup_static_restraints,
                         setup_host_conformational_restraints,
                         setup_guest_restraints)
from solvate import solvate_model, target_box


logger = logging.getLogger('smd')

GLUCOPYRANOSE = 'O1C(O)CCCC1'


def _pull_distances_and_ks() -> tuple[np.ndarray, np.ndarray]:
    """Return (pull_distances, k_per_window) arrays.

    If C.pull_schedule is set, zones define non-uniform spacing and per-zone
    k_dist values. Otherwise falls back to uniform np.arange(r0, r1, offset)
    with uniform k_dist.
    """
    if C.pull_schedule:
        dists, ks = [], []
        for zone in C.pull_schedule:
            rs = np.round(
                np.arange(zone['r_start'], zone['r_end'], zone['delta']), 6)
            dists.extend(rs.tolist())
            ks.extend([float(zone['k_dist'])] * len(rs))
        return np.array(dists), np.array(ks)
    dists = np.arange(C.r0, C.r1 + C.pull_offset, C.pull_offset)
    return dists, np.full(len(dists), float(C.k_dist))


# ── Anchor + restraint setup ──────────────────────────────────────────────────

def _resolve_atom_idx(struct: pmd.Structure, mask: str) -> int:
    """Return the global atom index in `struct` matching `mask`.

    parmed slicing re-numbers atom.idx within the slice (starts at 0), so
    we can't naively use `struct[mask].atoms[0].idx`. Use AmberMask which
    walks the full structure."""
    from parmed.amber.mask import AmberMask
    selected = AmberMask(struct, mask).Selected()
    indices = list(selected)
    if len(indices) != 1:
        raise RuntimeError(f'mask {mask!r} matched {len(indices)} atoms (need 1)')
    return indices[0]


def _build_restraints_for_tag(tag: str):
    """Build static + host conformational + guest restraints for `tag`.

    Returns (static, host_conf, guest, masks, windows, attach_frac, release_frac).
    Side effect: saves restraint JSONs under <tag>/windows/.
    """
    P = paths()
    T = P.tag(tag)
    g1, g2 = get_tag_anchors(tag)

    # Use equil (idealized geometry, guest at r0) as restraint reference.
    structure = pmd.load_file(str(T.solvated_top),
                              str(T.equil_rst7), structure=True)
    logger.info(f'[{tag}] restraint reference: equil (idealized axis, guest at r0)')

    # Window schedule (mirrors apr/init.py)
    attach_fractions  = [float(x) / 100 for x in C.attach_fractions.split()]
    # Release phase only exists when host conformational restraints are active
    # (h1/h2/h3 explicitly set). Without host restraints, release = 0.
    has_host_conf = bool(C.h1 and C.h2 and C.h3 and C.host_fc > 0.0)
    release_fractions = (
        [float(x) / 100 for x in C.release_fractions.split()][::-1]
        if has_host_conf else []
    )
    pull_distances, k_per_win = _pull_distances_and_ks()
    windows = (len(attach_fractions), len(pull_distances), len(release_fractions))
    logger.info(f'[{tag}] windows attach/pull/release = {windows}')

    # Detect host monomers via SMARTS (for both H-anchor auto-pick and host
    # conformational restraints).
    host_mask = f':{C.host_resname}'
    host_pdb = T.complex_dir / 'apr_host.pdb'
    structure[host_mask].save(str(host_pdb), overwrite=True)
    host_mol = Chem.MolFromPDBFile(str(host_pdb), removeHs=False)
    monomers = host_mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE))
    if not (6 <= len(monomers) <= 8):
        raise RuntimeError(f'expected 6–8 glucopyranose monomers, got {len(monomers)}')

    # H anchors (user-specified or auto-pick from monomers)
    if C.h1 and C.h2 and C.h3:
        H1, H2, H3 = (f'{host_mask}&@{x}' for x in (C.h1, C.h2, C.h3))
    else:
        H1 = f'{host_mask}&@{monomers[0][1]+1}'
        H2 = f'{host_mask}&@{monomers[2][1]+1}'
        H3 = f'{host_mask}&@{monomers[-2][1]+1}'

    G1 = f':{C.guest_resname}&@{g1}'
    G2 = f':{C.guest_resname}&@{g2}'
    D1, D2, D3 = ':DM1', ':DM2', ':DM3'

    static = setup_static_restraints(structure, list(windows),
                                      H1, H2, H3, D1, D2, D3, G1, G2,
                                      k_host_dist=C.k_host_static)
    host_conf = (setup_host_conformational_restraints(
        structure, host_mask, monomers, host_mol, list(windows),
        attach_fractions, release_fractions, fc=C.host_fc,
        flat_bottom_width=C.host_fc_flat_width)
        if has_host_conf else [])
    r1_eff = float(pull_distances[-1]) if C.pull_schedule else C.r1
    target_list = pull_distances.tolist() if C.pull_schedule else None
    guest = setup_guest_restraints(
        structure, D1, D2, G1, G2,
        initial_distance=C.r0, final_distance=r1_eff,
        windows=list(windows),
        attach_fractions=attach_fractions, release_fractions=release_fractions,
        k_dist=C.k_dist, k_angle=C.k_angle, target_list=target_list)

    # Override per-window pull force constants when pull_schedule specifies
    # zone-specific k_dist values.
    if C.pull_schedule:
        from openff.units import unit as openff_unit
        k_units = openff_unit.kcal / openff_unit.mol / openff_unit.angstrom**2
        guest[0].phase['pull']['force_constants'] = (
            np.array([float(k) for k in k_per_win]) * k_units
        )
        logger.info(f'[{tag}] pull schedule: {len(pull_distances)} windows, '
                    f'k range [{k_per_win.min():.1f}, {k_per_win.max():.1f}] '
                    f'kcal/mol/Å²')

    # Persist
    T.windows_dir.mkdir(parents=True, exist_ok=True)
    save_restraints(static + host_conf + guest, filepath=str(T.restraints_json))
    save_restraints(host_conf,  filepath=str(T.host_restraints_json))
    save_restraints(guest, filepath=str(T.guest_restraints_json))
    logger.info(f'[{tag}] restraints persisted under {T.windows_dir}')

    masks = {'H1': H1, 'H2': H2, 'H3': H3, 'D1': D1, 'D2': D2, 'D3': D3,
             'G1': G1, 'G2': G2}
    return static, host_conf, guest, masks, windows, attach_fractions, release_fractions


# ── Translation-based pull-window seeding ──────────────────────────────────────

def _seed_pull_windows_by_translation(tag: str, masks: dict) -> None:
    """For each pull window, rigidly translate the guest along the D1→G1 axis
    to that window's target distance and solvate the window in its own box.

    Writes windows/p###/{solvated.{prmtop,rst7,pdb}, system.pdb, system.rst7}.
    """
    P = paths()
    T = P.tag(tag)

    # Bound vacuum complex (host + guest + dummies), D1↔G1 == C.r0 by build.
    struct = pmd.load_file(str(T.vac_top), str(T.vac_rst7), structure=True)
    D1_idx = _resolve_atom_idx(struct, masks['D1'])
    G1_idx = _resolve_atom_idx(struct, masks['G1'])

    coords0 = struct.coordinates.copy()
    d1 = coords0[D1_idx]
    g1 = coords0[G1_idx]
    axis = g1 - d1
    r_bound = float(np.linalg.norm(axis))
    axis_unit = axis / r_bound
    logger.info(f'[{tag}] translation seeding: D1 idx={D1_idx}, G1 idx={G1_idx}, '
                f'bound D1↔G1={r_bound:.2f} Å (config r0={C.r0})')

    guest_idx = [i for i, a in enumerate(struct.atoms)
                 if a.residue.name == C.guest_resname]

    # Constant box for ALL windows (charged-guest finite-size offsets must
    # cancel in the TI integral — see solvate_model docstring).
    box = target_box()
    logger.info(f'[{tag}] constant per-window box = '
                f'{box[0]:.1f} x {box[1]:.1f} x {box[2]:.1f} Å')

    pull_distances, _ = _pull_distances_and_ks()
    for alpha, r_target in enumerate(pull_distances):
        out_dir = T.windows_dir / f'p{alpha:03d}'
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / 'system.rst7').exists() and (out_dir / 'solvated.prmtop').exists():
            continue

        # Translate only the guest along the pull axis so D1↔G1 == r_target.
        delta = float(r_target) - r_bound
        new_coords = coords0.copy()
        new_coords[guest_idx] = coords0[guest_idx] + delta * axis_unit
        win = pmd.load_file(str(T.vac_top), structure=True)
        win.coordinates = new_coords
        model_pdb = out_dir / 'apr.pdb'
        win.save(str(model_pdb), overwrite=True)

        solvate_model(T.complex_dir, model_pdb, out_dir, box=box)
        shutil.copy(out_dir / 'solvated.pdb',  out_dir / 'system.pdb')
        shutil.copy(out_dir / 'solvated.rst7', out_dir / 'system.rst7')
        logger.info(f'[{tag}]   p{alpha:03d}: guest translated {delta:+.2f} Å '
                    f'→ D1↔G1={r_target:.2f} Å, solvated independently')


def _stage_snapshots_for_other_phases(tag: str) -> None:
    """Attach windows reuse equil.{pdb,rst7} (shared box); release windows reuse
    the last pull window."""
    P = paths()
    T = P.tag(tag)
    n_attach  = len(C.attach_fractions.split())
    n_release = len(C.release_fractions.split())
    n_pull = len(_pull_distances_and_ks()[0])

    last_pull_dir = T.windows_dir / f'p{n_pull-1:03d}'

    # Attach windows use the build-stage equil snapshot (same shared topology
    # as solvated.prmtop). Pull windows have their own per-window topology.
    attach_src_pdb  = T.equil_pdb
    attach_src_rst7 = T.equil_rst7
    logger.info(f'[{tag}] attach snapshots from: {attach_src_pdb}')
    for a in range(n_attach):
        d = T.windows_dir / f'a{a:03d}'
        d.mkdir(parents=True, exist_ok=True)
        if not (d / 'system.pdb').exists():
            shutil.copy(attach_src_pdb,  d / 'system.pdb')
            shutil.copy(attach_src_rst7, d / 'system.rst7')
    if C.h1 and C.h2 and C.h3:
        for r in range(n_release):
            d = T.windows_dir / f'r{r:03d}'
            d.mkdir(parents=True, exist_ok=True)
            if not (d / 'system.pdb').exists():
                shutil.copy(last_pull_dir / 'system.pdb',  d / 'system.pdb')
                shutil.copy(last_pull_dir / 'system.rst7', d / 'system.rst7')
                # Release windows share the last pull window's per-window box.
                if (last_pull_dir / 'solvated.prmtop').exists():
                    shutil.copy(last_pull_dir / 'solvated.prmtop',
                                d / 'solvated.prmtop')
    logger.info(f'[{tag}] copied attach + release window snapshots')


# ── Stage entrypoint ─────────────────────────────────────────────────────────

def stage_smd(tag: str, gpu_index: str = '0') -> None:
    """Build restraints, seed pull windows by translation + per-window
    solvation, stage attach/release snapshots. Idempotent.

    (Name retained for the dispatcher; the SMD ramp has been replaced by
    translation seeding. `gpu_index` is unused now — kept for signature
    compatibility with the init dispatcher.)"""
    P = paths()
    T = P.tag(tag)

    if T.pull_done.exists():
        logger.info(f'[{tag}] pull.done present — skipping pull-window seeding')
        return
    if not T.equil_rst7.exists():
        raise RuntimeError(f'[{tag}] equil missing; run equil first')

    # Always (re)build restraints — fast, idempotent JSON write.
    static, host_conf, guest, masks, windows, _, _ = _build_restraints_for_tag(tag)

    _seed_pull_windows_by_translation(tag, masks)
    _stage_snapshots_for_other_phases(tag)

    T.pull_done.write_text('done\n')
    logger.info(f'[{tag}] pull-window seeding complete; sentinel → {T.pull_done}')

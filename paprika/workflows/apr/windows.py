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

from ..common.param import GLUCOPYRANOSE
from .build import get_tag_anchors, solvate_window, target_box
from .config import Config
from .paths import paths
from .restraints import (
    setup_guest_restraints,
    setup_host_conformational_restraints,
    setup_static_restraints,
)

logger = logging.getLogger("windows")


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
        raise RuntimeError(f"mask {mask!r} matched {len(indices)} atoms (need 1)")
    return indices[0]


def host_anchor_mask(cfg: Config, structure: pmd.Structure, name: str) -> str:
    """AMBER mask for host anchor atom `name`; raises unless it selects
    exactly one atom of the host residue."""
    mask = f":{cfg.host_resname}&@{name}"
    _resolve_atom_idx(structure, mask)
    return mask


def window_schedule(cfg: Config):
    """(windows, attach_fractions, release_fractions) for the config.

    Release windows (and host conformational restraints) exist iff
    cfg.has_host_conformational()."""
    attach_fractions = [float(x) / 100 for x in cfg.attach_fractions.split()]
    release_fractions = (
        [float(x) / 100 for x in cfg.release_fractions.split()][::-1]
        if cfg.has_host_conformational()
        else []
    )
    windows = (
        len(attach_fractions),
        len(cfg.pull_distances()),
        len(release_fractions),
    )
    return windows, attach_fractions, release_fractions


def restraint_reference(cfg: Config, tag: str) -> pmd.Structure:
    """Reference structure for the static (host orientation) and guest
    restraints: the aligned build pose (solvated.{prmtop,rst7}), the same
    frame the pull windows are seeded from — not the equilibrated snapshot,
    whose random host tilt would otherwise be baked into the targets."""
    T = paths(cfg).tag(tag)
    return pmd.load_file(str(T.solvated_top), str(T.solvated_rst7), structure=True)


def anchor_masks(cfg: Config, tag: str, structure: pmd.Structure) -> dict:
    """AMBER masks for the host (H1-H3), dummy (D1-D3) and tag guest (G1, G2)
    anchors; host anchors are checked to select exactly one atom."""
    g1, g2 = get_tag_anchors(cfg, tag)
    H1, H2, H3 = (host_anchor_mask(cfg, structure, x) for x in (cfg.h1, cfg.h2, cfg.h3))
    return {
        "H1": H1,
        "H2": H2,
        "H3": H3,
        "D1": ":DM1",
        "D2": ":DM2",
        "D3": ":DM3",
        "G1": f":{cfg.guest_resname}&@{g1}",
        "G2": f":{cfg.guest_resname}&@{g2}",
    }


def build_static_restraints(
    cfg: Config, structure: pmd.Structure, masks: dict, windows
) -> list:
    """The 6 static host-orientation restraints (targets from `structure`).
    Shared by the shared equilibration (equil.py) and the windows so both
    hold the host in the same frame."""
    m = masks
    return setup_static_restraints(
        structure,
        list(windows),
        m["H1"],
        m["H2"],
        m["H3"],
        m["D1"],
        m["D2"],
        m["D3"],
        m["G1"],
        m["G2"],
        k_host_dist=cfg.k_host_static,
        k_host_angle=cfg.k_host_angle,
    )


def _build_restraints_for_tag(cfg: Config, tag: str):
    """Build static + host conformational + guest restraints for `tag`.

    Returns (static, host_conf, guest, masks, windows, attach_frac, release_frac).
    Side effect: saves restraint JSONs under <tag>/windows/.
    """
    P = paths(cfg)
    T = P.tag(tag)

    structure = restraint_reference(cfg, tag)
    logger.info(f"[{tag}] restraint reference: aligned build pose (solvated.rst7)")

    windows, attach_fractions, release_fractions = window_schedule(cfg)
    has_host_conf = cfg.has_host_conformational()
    pull_distances = cfg.pull_distances()
    logger.info(f"[{tag}] windows attach/pull/release = {windows}")

    host_mask = f":{cfg.host_resname}"
    masks = anchor_masks(cfg, tag, structure)
    D1, D2, G1, G2 = masks["D1"], masks["D2"], masks["G1"], masks["G2"]

    static = build_static_restraints(cfg, structure, masks, windows)
    host_conf = []
    if has_host_conf:
        # Detect host monomers via SMARTS on the host residue as built.
        host_pdb = T.complex_dir / "apr_host.pdb"
        structure[host_mask].save(str(host_pdb), overwrite=True)
        host_mol = Chem.MolFromPDBFile(str(host_pdb), removeHs=False)
        monomers = host_mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE))
        if not (6 <= len(monomers) <= 8):
            raise RuntimeError(
                f"expected 6–8 glucopyranose monomers, got {len(monomers)}"
            )
        host_conf = setup_host_conformational_restraints(
            structure,
            host_mask,
            monomers,
            host_mol,
            list(windows),
            attach_fractions,
            release_fractions,
            fc=cfg.host_fc,
        )
    target_list = pull_distances.tolist() if cfg.pull_schedule else None
    guest = setup_guest_restraints(
        structure,
        D1,
        D2,
        G1,
        G2,
        initial_distance=cfg.r0,
        final_distance=cfg.max_pull_distance(),
        windows=list(windows),
        attach_fractions=attach_fractions,
        release_fractions=release_fractions,
        k_dist=cfg.k_dist,
        k_angle=cfg.k_angle,
        target_list=target_list,
        k_beta=cfg.k_beta,
        beta_target=cfg.beta_target,
    )

    # Persist
    T.windows_dir.mkdir(parents=True, exist_ok=True)
    save_restraints(static + host_conf + guest, filepath=str(T.restraints_json))
    save_restraints(host_conf, filepath=str(T.host_restraints_json))
    save_restraints(guest, filepath=str(T.guest_restraints_json))
    logger.info(f"[{tag}] restraints persisted under {T.windows_dir}")
    return static, host_conf, guest, masks, windows, attach_fractions, release_fractions


# ── Translation-based pull-window seeding ──────────────────────────────────────


def _seed_pull_windows_by_translation(cfg: Config, tag: str, masks: dict) -> None:
    """For each pull window, rigidly translate the guest along the D1→G1 axis
    to that window's target distance and solvate the window in its own box.

    Writes windows/p###/{solvated.{prmtop,rst7,pdb}, system.pdb, system.rst7}.
    """
    P = paths(cfg)
    T = P.tag(tag)

    # Bound vacuum complex (host + guest + dummies), D1↔G1 == cfg.r0 by build.
    struct = pmd.load_file(str(T.vac_top), str(T.vac_rst7), structure=True)
    D1_idx = _resolve_atom_idx(struct, masks["D1"])
    G1_idx = _resolve_atom_idx(struct, masks["G1"])

    coords0 = struct.coordinates.copy()
    d1 = coords0[D1_idx]
    g1 = coords0[G1_idx]
    axis = g1 - d1
    r_bound = float(np.linalg.norm(axis))
    axis_unit = axis / r_bound
    logger.info(
        f"[{tag}] translation seeding: D1 idx={D1_idx}, G1 idx={G1_idx}, "
        f"bound D1↔G1={r_bound:.2f} Å (config r0={cfg.r0})"
    )

    guest_idx = [
        i for i, a in enumerate(struct.atoms) if a.residue.name == cfg.guest_resname
    ]

    # Constant box for ALL windows (charged-guest finite-size offsets must
    # cancel in the TI integral — see build.solvate_window docstring).
    box = None
    if not cfg.implicit:
        box = target_box(cfg)
        logger.info(
            f"[{tag}] constant per-window box = "
            f"{box[0]:.1f} x {box[1]:.1f} x {box[2]:.1f} Å"
        )

    pull_distances = cfg.pull_distances()
    for alpha, r_target in enumerate(pull_distances):
        out_dir = T.windows_dir / f"p{alpha:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "system.rst7").exists() and (
            cfg.implicit or (out_dir / "solvated.prmtop").exists()
        ):
            continue

        # Translate only the guest along the pull axis so D1↔G1 == r_target.
        delta = float(r_target) - r_bound
        new_coords = coords0.copy()
        new_coords[guest_idx] = coords0[guest_idx] + delta * axis_unit
        win = pmd.load_file(str(T.vac_top), structure=True)
        win.coordinates = new_coords
        model_pdb = out_dir / "apr.pdb"
        win.save(str(model_pdb), overwrite=True)

        if cfg.implicit:
            # Same topology for every window (complex/solvated.prmtop).
            win.save(str(out_dir / "system.pdb"), overwrite=True)
            win.save(str(out_dir / "system.rst7"), format="rst7", overwrite=True)
            logger.info(
                f"[{tag}]   p{alpha:03d}: guest translated {delta:+.2f} Å "
                f"→ D1↔G1={r_target:.2f} Å (implicit solvent)"
            )
            continue
        solvate_window(cfg, T.complex_dir, model_pdb, out_dir, box=box)
        shutil.copy(out_dir / "solvated.pdb", out_dir / "system.pdb")
        shutil.copy(out_dir / "solvated.rst7", out_dir / "system.rst7")
        logger.info(
            f"[{tag}]   p{alpha:03d}: guest translated {delta:+.2f} Å "
            f"→ D1↔G1={r_target:.2f} Å, solvated independently"
        )


def _stage_snapshots_for_other_phases(cfg: Config, tag: str) -> None:
    """Attach windows reuse equil.{pdb,rst7} (shared box); release windows reuse
    the last pull window."""
    P = paths(cfg)
    T = P.tag(tag)
    n_attach = len(cfg.attach_fractions.split())
    n_release = len(cfg.release_fractions.split())
    n_pull = len(cfg.pull_distances())

    last_pull_dir = T.windows_dir / f"p{n_pull-1:03d}"

    # Attach windows use the build-stage equil snapshot (same shared topology
    # as solvated.prmtop). Pull windows have their own per-window topology.
    attach_src_pdb = T.equil_pdb
    attach_src_rst7 = T.equil_rst7
    logger.info(f"[{tag}] attach snapshots from: {attach_src_pdb}")
    for a in range(n_attach):
        d = T.windows_dir / f"a{a:03d}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "system.pdb").exists():
            shutil.copy(attach_src_pdb, d / "system.pdb")
            shutil.copy(attach_src_rst7, d / "system.rst7")
    if cfg.has_host_conformational():
        for r in range(n_release):
            d = T.windows_dir / f"r{r:03d}"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "system.pdb").exists():
                shutil.copy(last_pull_dir / "system.pdb", d / "system.pdb")
                shutil.copy(last_pull_dir / "system.rst7", d / "system.rst7")
                # Release windows share the last pull window's per-window box.
                if (last_pull_dir / "solvated.prmtop").exists():
                    shutil.copy(
                        last_pull_dir / "solvated.prmtop", d / "solvated.prmtop"
                    )
    logger.info(f"[{tag}] copied attach + release window snapshots")


# ── Stage entrypoint ─────────────────────────────────────────────────────────


def stage_windows(cfg: Config, tag: str) -> None:
    """Build restraints, seed pull windows by translation + per-window
    solvation, stage attach/release snapshots. Idempotent."""
    P = paths(cfg)
    T = P.tag(tag)

    if T.pull_done.exists():
        logger.info(f"[{tag}] pull.done present — skipping pull-window seeding")
        return
    if not T.equil_rst7.exists():
        raise RuntimeError(f"[{tag}] equil missing; run equil first")

    # Always (re)build restraints — fast, idempotent JSON write.
    static, host_conf, guest, masks, windows, _, _ = _build_restraints_for_tag(cfg, tag)

    _seed_pull_windows_by_translation(cfg, tag, masks)
    _stage_snapshots_for_other_phases(cfg, tag)

    T.pull_done.write_text("done\n")
    logger.info(f"[{tag}] pull-window seeding complete; sentinel → {T.pull_done}")

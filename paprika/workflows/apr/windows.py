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

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import parmed as pmd
from rdkit import Chem

from paprika.io import save_restraints

from ..common.leap import WATER_RESNAMES
from ..common.param import GLUCOPYRANOSE
from .build import (
    check_pull_pbc_margin,
    get_tag_anchors,
    solute_resnames,
    solvate_window,
    target_box,
    wrap_residues,
)
from .config import Config
from .paths import paths
from .restraints import (
    setup_cosolute_wall_restraints,
    setup_guest_restraints,
    setup_host_conformational_restraints,
    setup_static_restraints,
)

logger = logging.getLogger("windows")


# ── Anchor + restraint setup ──────────────────────────────────────────────────


def _resolve_atom_indices(struct: pmd.Structure, mask: str) -> list[int]:
    """Return global atom indices in `struct` matching `mask` (>= 1 atom)."""
    from parmed.amber.mask import AmberMask

    indices = list(AmberMask(struct, mask).Selected())
    if len(indices) < 1:
        raise RuntimeError(f"mask {mask!r} matched 0 atoms (need >= 1)")
    return indices


def _resolve_atom_idx(struct: pmd.Structure, mask: str) -> int:
    """Return the global atom index in `struct` matching `mask`.

    parmed slicing re-numbers atom.idx within the slice (starts at 0), so
    we can't naively use `struct[mask].atoms[0].idx`. Use AmberMask which
    walks the full structure."""
    indices = _resolve_atom_indices(struct, mask)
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

    Release windows exist iff cfg.has_conformational()."""
    attach_fractions = [float(x) / 100 for x in cfg.attach_fractions.split()]
    release_fractions = (
        [float(x) / 100 for x in cfg.release_fractions.split()][::-1]
        if cfg.has_conformational()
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
    """The 6 static host-orientation restraints (targets from `structure`),
    plus the optional constant co-solute retention wall restraint. Shared by
    the shared equilibration (equil.py) and the windows so both hold the host
    (and any co-solute) in the same frame."""
    m = masks
    static = setup_static_restraints(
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
    if cfg.cosolute_wall_enabled and cfg.cosolute_resname:
        static += setup_cosolute_wall_restraints(
            structure,
            f":{cfg.host_resname}",
            f":{cfg.cosolute_resname}",
            list(windows),
            r_wall=cfg.cosolute_wall_distance_ang,
            k_wall=cfg.cosolute_wall_k,
        )
        logger.info(
            f"cosolute wall: :{cfg.host_resname}↔:{cfg.cosolute_resname} "
            f"upper_walls r={cfg.cosolute_wall_distance_ang:.1f} Å "
            f"k={cfg.cosolute_wall_k:.1f} kcal/mol/Å² (all phases, λ-independent)"
        )
    return static


def _macrocycle_conformational_restraints(
    structure,
    res_mask: str,
    pdb_out: Path,
    windows,
    attach_fractions,
    release_fractions,
    fc: float,
):
    """Detect 6–8 glucopyranose monomers on `res_mask` and return their
    glycosidic dihedral conformational restraints."""
    structure[res_mask].save(str(pdb_out), overwrite=True)
    mol = Chem.MolFromPDBFile(str(pdb_out), removeHs=False)
    monomers = mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE))
    if not (6 <= len(monomers) <= 8):
        raise RuntimeError(
            f"{res_mask}: expected 6–8 glucopyranose monomers, got {len(monomers)}"
        )
    return setup_host_conformational_restraints(
        structure,
        res_mask,
        monomers,
        mol,
        list(windows),
        attach_fractions,
        release_fractions,
        fc=fc,
    )


def _build_restraints_for_tag(cfg: Config, tag: str):
    """Build static + host/guest conformational + guest restraints for `tag`.

    Returns (static, host_conf, guest, masks, windows, attach_frac, release_frac).
    Side effect: saves restraint JSONs under <tag>/windows/.
    """
    P = paths(cfg)
    T = P.tag(tag)

    structure = restraint_reference(cfg, tag)
    logger.info(f"[{tag}] restraint reference: aligned build pose (solvated.rst7)")

    windows, attach_fractions, release_fractions = window_schedule(cfg)
    pull_distances = cfg.pull_distances()
    logger.info(f"[{tag}] windows attach/pull/release = {windows}")

    host_mask = f":{cfg.host_resname}"
    masks = anchor_masks(cfg, tag, structure)
    D1, D2, G1, G2 = masks["D1"], masks["D2"], masks["G1"], masks["G2"]

    static = build_static_restraints(cfg, structure, masks, windows)
    host_conf = []
    if cfg.has_host_conformational():
        host_conf += _macrocycle_conformational_restraints(
            structure,
            host_mask,
            T.complex_dir / "apr_host.pdb",
            windows,
            attach_fractions,
            release_fractions,
            fc=cfg.host_fc,
        )
    if cfg.guest_conformational:
        host_conf += _macrocycle_conformational_restraints(
            structure,
            f":{cfg.guest_resname}",
            T.complex_dir / "apr_guest.pdb",
            windows,
            attach_fractions,
            release_fractions,
            fc=cfg.guest_fc,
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
    G1_indices = _resolve_atom_indices(struct, masks["G1"])

    coords0 = struct.coordinates.copy()
    d1 = coords0[D1_idx]
    g1 = coords0[G1_indices].mean(0)
    axis = g1 - d1
    r_bound = float(np.linalg.norm(axis))
    axis_unit = axis / r_bound
    logger.info(
        f"[{tag}] translation seeding: D1 idx={D1_idx}, G1 idx={G1_indices}, "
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


# ── Shared-topology pull-window seeding ──────────────────────────────────────

# Box growth (Å per side) per retry when a per-window tleap box holds fewer
# waters than the reference.
SHARED_PAD_STEP_ANG = 0.5
SHARED_PAD_TRIES = 8


def _residue_signature(structure: pmd.Structure) -> list:
    return [(r.name, tuple(a.name for a in r.atoms)) for r in structure.residues]


def _ion_pairs(structure: pmd.Structure) -> int:
    names = [r.name for r in structure.residues]
    return min(names.count("Na+"), names.count("Cl-"))


def shared_reference(cfg: Config, tag: str) -> dict:
    """What every shared-topology window must reproduce: the reference
    structure (complex/solvated.*), its water count, ion pairs, non-water
    residue signature and dummy coordinates (Å)."""
    T = paths(cfg).tag(tag)
    ref = pmd.load_file(str(T.solvated_top), str(T.solvated_rst7), structure=True)
    return reference_info(ref)


def reference_info(ref: pmd.Structure) -> dict:
    """See shared_reference()."""
    is_wat = [r.name in WATER_RESNAMES for r in ref.residues]
    first_wat = is_wat.index(True) if any(is_wat) else len(is_wat)
    if any(not w for w in is_wat[first_wat:]):
        raise RuntimeError("shared reference: waters are not the last residues")
    dummies = [i for i, a in enumerate(ref.atoms) if a.residue.name.startswith("DM")]
    return {
        "structure": ref,
        "n_waters": sum(is_wat),
        "ion_pairs": _ion_pairs(ref),
        "head": _residue_signature(ref)[:first_wat],
        "n_head_atoms": sum(len(r.atoms) for r in ref.residues[:first_wat]),
        "water_sig": (_residue_signature(ref)[first_wat] if any(is_wat) else None),
        "dummy_idx": dummies,
        "dummy_xyz": ref.coordinates[dummies],
        "box": np.asarray(ref.box[:3], dtype=float),
    }


def _farthest_waters(cfg: Config, win: pmd.Structure, box, n_strip: int) -> set:
    """Indices (into win.residues) of the `n_strip` waters whose oxygen is
    farthest (minimum image) from the host + guest heavy atoms."""
    from scipy.spatial import cKDTree

    if n_strip <= 0:
        return set()
    L = np.asarray(box[:3], dtype=float)
    xyz = np.mod(win.coordinates, L)
    solute_names = (cfg.host_resname,) + cfg.cosolute_resnames() + (cfg.guest_resname,)
    solute = [
        a.idx
        for a in win.atoms
        if a.residue.name in solute_names and a.atomic_number > 1
    ]
    waters = [r for r in win.residues if r.name in WATER_RESNAMES]
    oxy = [r.atoms[0].idx for r in waters]
    d, _ = cKDTree(xyz[solute], boxsize=L).query(xyz[oxy], k=1)
    far = np.argsort(-d, kind="stable")[:n_strip]
    return {waters[i].idx for i in far}


def shared_window_coords(cfg: Config, tag: str, ref: dict, win: pmd.Structure):
    """Coordinates (Å, reference atom order), box and water count of a
    per-window tleap box `win` after aligning its dummies to the reference,
    re-imaging the solvent and trimming the farthest waters to the reference
    count; None if it holds fewer waters than the reference."""
    is_wat = [r.name in WATER_RESNAMES for r in win.residues]
    first_wat = is_wat.index(True) if any(is_wat) else len(is_wat)
    head = _residue_signature(win)[:first_wat]
    if head != ref["head"]:
        raise RuntimeError(
            f"[{tag}] shared topology: a window's solute/ion residues differ "
            f"from the reference complex/solvated.prmtop"
        )
    n_wat = sum(is_wat)
    if n_wat < ref["n_waters"]:
        return None
    sig = _residue_signature(win)
    if any(sig[i] != ref["water_sig"] for i in range(first_wat, len(sig))):
        raise RuntimeError(f"[{tag}] shared topology: unexpected water layout")

    dummies = [i for i, a in enumerate(win.atoms) if a.residue.name.startswith("DM")]
    if dummies != ref["dummy_idx"]:
        raise RuntimeError(f"[{tag}] shared topology: dummy atoms out of order")
    xyz = win.coordinates
    shift = ref["dummy_xyz"][0] - xyz[dummies[0]]
    dev = np.abs(xyz[dummies] + shift - ref["dummy_xyz"]).max()
    if dev > 0.01:
        raise RuntimeError(
            f"[{tag}] shared topology: window dummies are not a rigid "
            f"translation of the reference dummies (max dev {dev:.3f} Å)"
        )
    win.coordinates = xyz + shift
    box = np.asarray(win.box[:3], dtype=float)
    wrap_residues(win, box, solute_resnames(cfg))
    strip = _farthest_waters(cfg, win, box, n_wat - ref["n_waters"])
    keep = [
        a.idx
        for a in win.atoms
        if a.residue.idx < first_wat or a.residue.idx not in strip
    ]
    out = win.coordinates[keep]
    out[ref["dummy_idx"]] = ref["dummy_xyz"]  # bit-identical dummy frame
    return out, box, n_wat


def _seed_pull_windows_shared(cfg: Config, tag: str, masks: dict) -> None:
    """Shared-topology pull seeding: per window, translate the guest along
    D1→G1 (as the independent scheme), solvate in the reference box size
    (target_box) with the reference ion pairs (growing the box by SHARED_PAD_STEP_ANG
    until it holds >= N_ref waters), rigidly align the dummies to the
    reference dummies, re-image the solvent, strip the farthest excess
    waters, and write system.{pdb,rst7} on complex/solvated.prmtop's atom
    order. No per-window prmtop is left behind."""
    T = paths(cfg).tag(tag)
    ref = shared_reference(cfg, tag)
    equil = pmd.load_file(str(T.solvated_top), str(T.equil_rst7), structure=True)
    box_min = np.minimum(ref["box"], np.asarray(equil.box[:3], dtype=float))
    margin = check_pull_pbc_margin(cfg, tag, ref["structure"], box_min)
    logger.info(
        f"[{tag}] shared topology: N_ref = {ref['n_waters']} waters, "
        f"{ref['ion_pairs']} ion pairs; reference box "
        f"{ref['box'][0]:.1f} x {ref['box'][1]:.1f} x {ref['box'][2]:.1f} Å; "
        f"guest PBC margin >= {margin:.1f} Å"
    )

    struct = pmd.load_file(str(T.vac_top), str(T.vac_rst7), structure=True)
    D1_idx = _resolve_atom_idx(struct, masks["D1"])
    G1_indices = _resolve_atom_indices(struct, masks["G1"])
    coords0 = struct.coordinates.copy()
    axis = coords0[G1_indices].mean(0) - coords0[D1_idx]
    r_bound = float(np.linalg.norm(axis))
    axis_unit = axis / r_bound
    guest_idx = [
        i for i, a in enumerate(struct.atoms) if a.residue.name == cfg.guest_resname
    ]

    for alpha, r_target in enumerate(cfg.pull_distances()):
        out_dir = T.windows_dir / f"p{alpha:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "solvated.prmtop").exists():
            raise RuntimeError(
                f"[{tag}/{out_dir.name}] has a per-window solvated.prmtop "
                f"(independent seeding) — cannot mix with shared topology"
            )
        if (out_dir / "system.rst7").exists():
            continue
        delta = float(r_target) - r_bound
        new_coords = coords0.copy()
        new_coords[guest_idx] = coords0[guest_idx] + delta * axis_unit
        win = pmd.load_file(str(T.vac_top), structure=True)
        win.coordinates = new_coords
        work = out_dir / "shared_seed"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        model_pdb = work / "apr.pdb"
        win.save(str(model_pdb), overwrite=True)

        # Request the reference's box (tleap's result exceeds the request by
        # its own solute-extent buffer, exactly as for the reference).
        box = tuple(float(x) for x in target_box(cfg))
        got = None
        for _ in range(SHARED_PAD_TRIES):
            for f in work.glob("solvated.*"):
                f.unlink()
            solvate_window(
                cfg,
                T.complex_dir,
                model_pdb,
                work,
                box=box,
                n_ion_pairs=ref["ion_pairs"],
            )
            win_s = pmd.load_file(
                str(work / "solvated.prmtop"),
                str(work / "solvated.rst7"),
                structure=True,
            )
            got = shared_window_coords(cfg, tag, ref, win_s)
            if got is not None:
                break
            box = tuple(b + SHARED_PAD_STEP_ANG for b in box)
        if got is None:
            raise RuntimeError(
                f"[{tag}/{out_dir.name}] could not reach {ref['n_waters']} "
                f"waters after {SHARED_PAD_TRIES} box enlargements"
            )
        xyz, wbox, n_wat = got
        out = pmd.load_file(str(T.solvated_top), structure=True)
        out.coordinates = xyz
        out.box = [wbox[0], wbox[1], wbox[2], 90.0, 90.0, 90.0]
        tmp_pdb, tmp_rst = out_dir / "system_tmp.pdb", out_dir / "system_tmp.rst7"
        out.save(str(tmp_pdb), overwrite=True)
        out.save(str(tmp_rst), format="rst7", overwrite=True)
        tmp_pdb.replace(out_dir / "system.pdb")
        tmp_rst.replace(out_dir / "system.rst7")
        shutil.rmtree(work, ignore_errors=True)
        logger.info(
            f"[{tag}]   p{alpha:03d}: guest translated {delta:+.2f} Å → "
            f"D1↔G1={r_target:.2f} Å; {n_wat} → {ref['n_waters']} waters, "
            f"box {wbox[0]:.1f} x {wbox[1]:.1f} x {wbox[2]:.1f} Å (shared topology)"
        )


def _stage_snapshots_for_other_phases(cfg: Config, tag: str) -> None:
    """Attach windows reuse equil.{pdb,rst7} (shared box); release windows reuse
    the last pull window."""
    P = paths(cfg)
    T = P.tag(tag)
    n_attach = len(cfg.attach_fractions.split())
    n_release = len(cfg.release_fractions.split())
    n_pull = len(cfg.pull_distances())

    last_pull_dir = T.windows_dir / f"p{n_pull - 1:03d}"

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
    if cfg.has_conformational():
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
    mode = seeding_mode(cfg)

    if T.pull_done.exists():
        done_mode = read_seeding_mode(T)
        if done_mode != mode:
            raise RuntimeError(
                f"[{tag}] pull windows were seeded with {done_mode!r} topology "
                f"but the config asks for {mode!r} (shared_topology / remd). "
                f"Re-seeding replaces the pull windows' coordinates and atoms: "
                f"delete {T.pull_done}, the pull (p*) and release (r*) window "
                f"directories and every system.xml under {T.windows_dir}, then "
                f"rerun init — or restore the config"
            )
        logger.info(f"[{tag}] pull.done present — skipping pull-window seeding")
        return
    if not T.equil_rst7.exists():
        raise RuntimeError(f"[{tag}] equil missing; run equil first")

    # Always (re)build restraints — fast, idempotent JSON write.
    static, host_conf, guest, masks, windows, _, _ = _build_restraints_for_tag(cfg, tag)

    if mode == "shared":
        _seed_pull_windows_shared(cfg, tag, masks)
    else:
        _seed_pull_windows_by_translation(cfg, tag, masks)
    _stage_snapshots_for_other_phases(cfg, tag)

    T.pull_done.write_text(json.dumps({"seeding": mode}) + "\n")
    logger.info(f"[{tag}] pull-window seeding complete; sentinel → {T.pull_done}")


def seeding_mode(cfg: Config) -> str:
    """'shared' (shared-topology pull windows) or 'independent'."""
    return "shared" if cfg.uses_shared_topology() else "independent"


def read_seeding_mode(T) -> str:
    """Seeding mode recorded in <tag>/pull.done; the legacy plain-text
    sentinel means 'independent'."""
    text = T.pull_done.read_text().strip()
    try:
        return str(json.loads(text)["seeding"])
    except (ValueError, KeyError, TypeError):
        return "independent"

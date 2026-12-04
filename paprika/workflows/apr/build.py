"""
Stage: per-tag vacuum complex with z-aligned guest, optional guest flip,
and a 3-dummy stack pointing away from the host.

Flow:
  1. tleap-build raw vacuum complex (no dummies)            → vac.{prmtop,rst7,pdb}
  2. parmed: z-align G1↔G2 axis along Z (G1 below G2)
  3. optional flip_guest: rotate ONLY guest 180° about x-axis at G1↔G2 midpoint
  4. parmed: add D1, D2, D3 dummies at z = d0 + sign(d0)·{0, 3, 5.2}
  5. tleap-rebuild with dummies                             → apr.{prmtop,rst7,pdb}

`d0` magnitude comes from cfg.d0_ang; sign from TAGS[tag]['d0_sign'].
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import parmed as pmd

from paprika.build import align, dummy

from ..common.leap import LeapInputs, build_vacuum, solvate
from .config import TAGS, Config
from .paths import paths

logger = logging.getLogger("build")


def get_tag_anchors(cfg: Config, tag: str) -> tuple[str, str]:
    """Return (g1_atomname, g2_atomname) for this tag.

    The 4 tags sample 2 guest poses × 2 pull directions:

      pose P  (uu, ud):  cfg.g1 at host-relative −z, cfg.g2 at +z. Used when
                         flip_guest=False.
      pose Q  (du, dd):  midpoint-flipped P (cfg.g1 at +z, cfg.g2 at −z).
                         uu↔du and ud↔dd have the same guest envelope with
                         head/tail atom labels swapped — i.e. they are
                         mirror-label images of each other.

      d0<0  (uu, du):    DM1 stack at −z (below host).
      d0>0  (ud, dd):    DM1 stack at +z (above host).

    G1 (the anchor — held 6 Å from D1 with angle D2-D1-G1 = 180°) is
    whichever of (cfg.g1, cfg.g2) sits on the dummy side of the pose. That's
    a swap iff exactly one of {pose-flipped, d0-positive} is true:

      tag | flip | d0>0 | swap? | (G1,           G2)
      ----|------|------|-------|---------------------------
      uu  | F    | F    | F     | (cfg.g1=tail,    cfg.g2=head)
      ud  | F    | T    | T     | (cfg.g2=head,    cfg.g1=tail)
      du  | T    | F    | T     | (cfg.g2=head,    cfg.g1=tail)
      dd  | T    | T    | F     | (cfg.g1=tail,    cfg.g2=head)

    Within each pose pair {uu,ud} or {du,dd}, the guest position is
    identical — only DM1's side flips. The angle restraint D1-G1-G2 = 180°
    holds in every tag because G1 is always the atom adjacent to D1.
    """
    flip = TAGS[tag]["flip_guest"]
    d0_pos = TAGS[tag]["d0_sign"] > 0
    if flip ^ d0_pos:
        return cfg.g2, cfg.g1
    return cfg.g1, cfg.g2


def signed_d0(cfg: Config, tag: str) -> float:
    return TAGS[tag]["d0_sign"] * abs(cfg.d0_ang)


# ── tleap builds ─────────────────────────────────────────────────────────────


def leap_inputs(cfg: Config, P, dummy_dir: Path | None = None) -> LeapInputs:
    """tleap inputs for this project's host/guest templates (+ dummies)."""
    return LeapInputs(
        gaff=cfg.gaff,
        templates=[
            (
                cfg.host_resname,
                P.host_par_dir / "host.mol2",
                P.host_par_dir / "host.frcmod",
            ),
            (
                cfg.guest_resname,
                P.guest_par_dir / "guest.mol2",
                P.guest_par_dir / "guest.frcmod",
            ),
        ],
        dummy_dir=dummy_dir,
        extra_lines=list(cfg.extra_leap_lines or []),
    )


# ── Geometry transforms ──────────────────────────────────────────────────────


def _zalign(
    cfg: Config, structure: pmd.Structure, g1_name: str, g2_name: str
) -> pmd.Structure:
    G1 = f":{cfg.guest_resname}&@{g1_name}"
    G2 = f":{cfg.guest_resname}&@{g2_name}"
    return align.zalign(structure, G1, G2)


def _recenter_host_to_origin(
    cfg: Config, structure: pmd.Structure
) -> tuple[float, float, float]:
    """Translate the entire structure so the host's geometric center is at
    the origin.

    Run once, right after `_zalign`, before any guest flips or dummy
    placement. With the host pre-centered, the d0>0 guest flip
    (`_flip_guest_180_about_x_at_origin`) becomes a proper 180° rotation
    about the host's equatorial plane — producing u-pair / d-pair builds
    that are exact mirror images of each other (modulo the host's
    intrinsic chirality).

    Returns the (Δx, Δy, Δz) translation that was applied (= minus the
    original host center).
    """
    host_atoms = [a for a in structure.atoms if a.residue.name == cfg.host_resname]
    n = len(host_atoms)
    if n == 0:
        raise RuntimeError(f"no host atoms found for resname {cfg.host_resname!r}")
    hx = sum(a.xx for a in host_atoms) / n
    hy = sum(a.xy for a in host_atoms) / n
    hz = sum(a.xz for a in host_atoms) / n
    for a in structure.atoms:
        a.xx -= hx
        a.xy -= hy
        a.xz -= hz
    return (-hx, -hy, -hz)


def _atom_pos(
    cfg: Config, structure: pmd.Structure, atom_name: str, residue_name: str = ""
) -> tuple[float, float, float]:
    """Return (xx, xy, xz) of the first atom matching name (and optional
    residue name; defaults to cfg.guest_resname) in the structure."""
    rn = residue_name or cfg.guest_resname
    for a in structure.atoms:
        if a.residue.name == rn and a.name == atom_name:
            return (float(a.xx), float(a.xy), float(a.xz))
    raise RuntimeError(f"atom {atom_name!r} not found in residue {rn!r}")


def _flip_guest_180_about_x_at_origin(cfg: Config, structure: pmd.Structure) -> None:
    """Rotate ONLY the guest 180° about the x-axis through the origin.
    Map: (x, y, z) → (x, -y, -z) for guest atoms; host untouched.

    Used for d0>0 tags (`ud`, `dd`). With the host pre-centered to the
    origin by `_recenter_host_to_origin`, this rotation maps the guest to
    its mirror image through the host's equatorial plane — producing a
    u-pair / d-pair build pair that is geometrically symmetric (modulo the
    host's intrinsic chirality). Host position is identical across all 4
    tags; only the guest moves."""
    for atom in structure.atoms:
        if atom.residue.name == cfg.guest_resname:
            atom.xy = -atom.xy
            atom.xz = -atom.xz


def _guest_anchor_z(cfg: Config, structure: pmd.Structure, atom_name: str) -> float:
    for a in structure.atoms:
        if a.residue.name == cfg.guest_resname and a.name == atom_name:
            return float(a.xz)
    raise RuntimeError(
        f"guest anchor {atom_name!r} not found in " f":{cfg.guest_resname}"
    )


def _add_dummy_stack(
    structure: pmd.Structure, d0: float, g1_pos: tuple[float, float, float]
) -> pmd.Structure:
    """Add D1, D2, D3 with D1 placed at distance |d0| from G1 along z,
    pointing AWAY from the host.

    With the host pre-centered at the origin and G1 located at `g1_pos`
    (after zalign + any guest flips), the stack is placed at:

        D1 = (gx, gy,                 gz + d0)
        D2 = (gx, gy,                 gz + d0 + sign·3.0)
        D3 = (gx, gy − sign·2.2,      gz + d0 + sign·5.2)

    where sign = sign(d0). The D3 y-offset is flipped between u-pair and
    d-pair so the full dummy stack is the mirror image (under 180° rotation
    about x through the host's equator) of its counterpart — making the
    geometric reference values that paprika auto-derives from the structure
    symmetric across u-pair and d-pair.

    The D2-D1-G1 angle restraint is 180° at this geometry (D2 opposite the
    host from D1, G1 on the host side of D1), regardless of d0 sign.
    """
    sign = 1.0 if d0 > 0 else -1.0
    gx, gy, gz = g1_pos
    structure = dummy.add_dummy(structure, residue_name="DM1", x=gx, y=gy, z=gz + d0)
    structure = dummy.add_dummy(
        structure, residue_name="DM2", x=gx, y=gy, z=gz + d0 + sign * 3.0
    )
    structure = dummy.add_dummy(
        structure, residue_name="DM3", x=gx, y=gy - sign * 2.2, z=gz + d0 + sign * 5.2
    )
    return structure


# ── Stage entrypoint ─────────────────────────────────────────────────────────


def stage_build(cfg: Config, tag: str, params: dict) -> None:
    """
    Build the per-tag vacuum complex with dummies.

    Inputs (`params` dict from stage_param):
        host_mol2, host_frcmod, guest_mol2, guest_frcmod, complex_matched

    Outputs (under <tag>/complex/):
        apr.prmtop, apr.rst7, apr.pdb
    """
    P = paths(cfg)
    T = P.tag(tag)
    if T.vac_top.exists() and T.vac_rst7.exists():
        logger.info(f"[{tag}] vac complex exists, skipping build")
        return

    T.complex_dir.mkdir(parents=True, exist_ok=True)
    g1, g2 = get_tag_anchors(cfg, tag)
    d0 = signed_d0(cfg, tag)
    flip = TAGS[tag]["flip_guest"]
    logger.info(
        f"[{tag}] build: flip_guest={flip}, d0={d0:+.1f}, " f"(g1,g2)=({g1},{g2})"
    )

    # 1) raw vacuum complex
    vac_top = T.complex_dir / "vac.prmtop"
    if not vac_top.exists():
        build_vacuum(
            leap_inputs(cfg, P),
            params["complex_matched"],
            T.complex_dir,
            prefix="vac",
        )

    # 2) z-align in canonical orientation (g1→origin, g2 along +z) then
    # recenter host to origin. Identical for all 4 tags — host orientation
    # is the same across uu/ud/du/dd.
    structure = pmd.load_file(
        str(T.complex_dir / "vac.prmtop"),
        str(T.complex_dir / "vac.rst7"),
        structure=True,
    )
    structure = _zalign(cfg, structure, cfg.g1, cfg.g2)
    shift = _recenter_host_to_origin(cfg, structure)
    logger.info(
        f"[{tag}] host recentered to origin (shift Δ="
        f"{shift[0]:+.3f}, {shift[1]:+.3f}, {shift[2]:+.3f})"
    )

    # 3) For flipped poses, rotate ONLY the guest 180° about the x-axis
    # through the HOST CENTER (origin). The host was recentered to the
    # origin in step 2, so this maps the guest to its mirror image through
    # the host's equatorial plane — relocating the polar head from one rim
    # to the OPPOSITE rim (primary→secondary). This is the correct
    # secondary-face pose. (An earlier midpoint-pivot flip conserved the
    # guest's own midpoint and left the head parked mid-cavity — wrong.)
    if flip:
        z1 = _guest_anchor_z(cfg, structure, cfg.g1)
        z2 = _guest_anchor_z(cfg, structure, cfg.g2)
        logger.info(
            f"[{tag}] guest flip about host center "
            f"(origin); pre-flip G1@{z1:.3f}, G2@{z2:.3f}"
        )
        _flip_guest_180_about_x_at_origin(cfg, structure)

    # 4) add dummy stack pointing away from host, anchored to G1's final
    # position. `g1` was resolved by get_tag_anchors above and is the atom on
    # the dummy side of the guest (cfg.g1 for d0<0 in pose P / d0>0 in pose Q;
    # cfg.g2 for d0>0 in pose P / d0<0 in pose Q).
    g1_pos = _atom_pos(cfg, structure, g1)
    logger.info(
        f"[{tag}] effective G1 ({g1}) at "
        f"({g1_pos[0]:+.3f}, {g1_pos[1]:+.3f}, {g1_pos[2]:+.3f})"
    )
    structure = _add_dummy_stack(structure, d0, g1_pos)

    aligned_pdb = T.complex_dir / "aligned_with_dummy.pdb"
    structure.save(str(aligned_pdb), overwrite=True)
    structure.save(str(T.complex_dir / "aligned_with_dummy.prmtop"), overwrite=True)
    structure.save(str(T.complex_dir / "aligned_with_dummy.rst7"), overwrite=True)

    # 5) write dummy parameter files
    dummy.write_dummy_frcmod(filepath=str(T.complex_dir / "dummy.frcmod"))
    dummy.write_dummy_mol2(residue_name="DM1", filepath=str(T.complex_dir / "dm1.mol2"))
    dummy.write_dummy_mol2(residue_name="DM2", filepath=str(T.complex_dir / "dm2.mol2"))
    dummy.write_dummy_mol2(residue_name="DM3", filepath=str(T.complex_dir / "dm3.mol2"))

    # 6) rebuild via tleap (so the prmtop has dummies registered)
    build_vacuum(
        leap_inputs(cfg, P, dummy_dir=T.complex_dir),
        aligned_pdb,
        T.complex_dir,
        prefix="apr",
    )
    logger.info(f"[{tag}] vac complex with dummies built: {T.vac_top}")


# ── Solvation ────────────────────────────────────────────────────────────────
#
# Box-sizing formula (host & guest extents from the bound state, dummies
# non-interacting and ignored; max_R = cfg.r1):
#
#     box_z  = host_z_extent + guest_z_extent + max_R + margin
#     box_xy = max(host_xy_extent, guest_xy_extent) + margin
#
# tleap clearance per axis = (box_dim - bound_state_solute_dim) / 2.


def _heavy_extent(
    structure: pmd.Structure, resnames: tuple[str, ...]
) -> tuple[float, float, float]:
    """Return the (x, y, z) extent of heavy atoms whose residue is in
    `resnames`. Used for sizing — dummies excluded."""
    coords = []
    for atom in structure.atoms:
        if atom.residue.name in resnames and atom.atomic_number > 1:
            coords.append([atom.xx, atom.xy, atom.xz])
    if not coords:
        return 0.0, 0.0, 0.0
    arr = np.asarray(coords)
    span = arr.max(0) - arr.min(0)
    return float(span[0]), float(span[1]), float(span[2])


def _compute_clearances(cfg: Config) -> tuple[float, float, float, dict]:
    """Compute per-axis tleap clearances. Returns (pad_x, pad_y, pad_z, info)."""
    P = paths(cfg)
    # Geometric reference: the first built vacuum complex (preferring uu, as
    # before). Extents are invariant under flip_guest + d0 sign, so any tag
    # works.
    for tag in ["uu"] + [t for t in list(cfg.tags) + list(TAGS) if t != "uu"]:
        ref_top, ref_rst = P.tag(tag).vac_top, P.tag(tag).vac_rst7
        if ref_top.exists() and ref_rst.exists():
            break
    else:
        raise RuntimeError("no vacuum complex found; run build first")

    s = pmd.load_file(str(ref_top), str(ref_rst), structure=True)
    host_x, host_y, host_z = _heavy_extent(s, (cfg.host_resname,))
    guest_x, guest_y, guest_z = _heavy_extent(s, (cfg.guest_resname,))
    bound_x, bound_y, bound_z = _heavy_extent(s, (cfg.host_resname, cfg.guest_resname))

    max_R = float(cfg.r1)
    margin = float(cfg.margin_ang)
    target_xy = max(host_x, host_y, guest_x, guest_y) + margin
    target_z = host_z + guest_z + max_R + margin

    pad_x = max(0.5, (target_xy - bound_x) / 2.0)
    pad_y = max(0.5, (target_xy - bound_y) / 2.0)
    pad_z = max(0.5, (target_z - bound_z) / 2.0)

    info = {
        "host_extent": (host_x, host_y, host_z),
        "guest_extent": (guest_x, guest_y, guest_z),
        "bound_extent": (bound_x, bound_y, bound_z),
        "target_box": (target_xy, target_xy, target_z),
        "max_R": max_R,
        "margin": margin,
    }
    return pad_x, pad_y, pad_z, info


def target_box(cfg: Config) -> tuple[float, float, float]:
    """The (x, y, z) box dimensions used for ALL windows — sized once for the
    bound solute + full pull span (max_R) + margin, exactly as the shared
    stage_solvate box. Reused per-window so every window has an IDENTICAL box."""
    return _compute_clearances(cfg)[3]["target_box"]


def solvate_window(
    cfg: Config,
    complex_dir: Path,
    model_pdb: Path,
    out_dir: Path,
    box: tuple[float, float, float] | None = None,
) -> Path:
    """Solvate a single (already-positioned) host+guest+dummy `model_pdb` into
    a box of fixed dimensions `box` under `out_dir`. Produces
    out_dir/solvated.{prmtop,rst7,pdb}. Returns the prmtop.

    CONSTANT-BOX requirement: every pull window (and the shared attach box)
    must use the SAME box dimensions. The guest is a charged solute (e.g.
    butyrate carboxylate, −1), so the periodic-box finite-size correction to
    the electrostatic free energy is box-size dependent; if the box varied
    window-to-window that offset would NOT cancel in the TI integral and would
    bias ΔG (this caused the a-but ud overbind vs the reference). We therefore
    size every window to `box` (default: target_box()) by computing the
    per-window solvateBox clearance so the final box == box for each window's
    (translated) solute. Mirrors the validated paprika_apr protocol, which
    reuses one box for all windows."""
    sol_top = out_dir / "solvated.prmtop"
    sol_rst = out_dir / "solvated.rst7"
    if sol_top.exists() and sol_rst.exists():
        return sol_top

    if box is None:
        box = target_box(cfg)
    # Per-window clearance so box_dim == solute_extent + 2*clearance == box.
    s = pmd.load_file(str(model_pdb), structure=True)
    ex, ey, ez = _heavy_extent(s, (cfg.host_resname, cfg.guest_resname))
    pad = (
        max(0.5, (box[0] - ex) / 2.0),
        max(0.5, (box[1] - ey) / 2.0),
        max(0.5, (box[2] - ez) / 2.0),
    )
    return solvate(
        leap_inputs(cfg, paths(cfg), dummy_dir=complex_dir),
        model_pdb,
        out_dir,
        pad,
        ion_conc_m=cfg.ion_conc_m,
        use_hmr=cfg.use_hmr,
        script_prefix="win_solvate",
        label=f"[{out_dir.name}] ",
    )


def stage_solvate(cfg: Config, tag: str) -> None:
    """Solvate the per-tag bound complex (shared box used by attach windows)."""
    P = paths(cfg)
    T = P.tag(tag)
    if T.solvated_top.exists():
        logger.info(f"[{tag}] solvated.prmtop exists, skipping")
        return
    if not T.vac_top.exists():
        raise RuntimeError(f"[{tag}] vacuum complex missing; run build first")
    if cfg.implicit:
        _prepare_implicit(cfg, tag)
        return

    pad_x, pad_y, pad_z, info = _compute_clearances(cfg)
    pad = (pad_x, pad_y, pad_z)
    logger.info(
        f"[{tag}] solvate: host={info['host_extent']}, "
        f"guest={info['guest_extent']}, max_R={info['max_R']}, "
        f"margin={info['margin']}"
    )
    logger.info(
        f"[{tag}] target box ≈ {info['target_box']}; "
        f"clearance = ({pad[0]:.2f}, {pad[1]:.2f}, {pad[2]:.2f}) Å"
    )
    solvate(
        leap_inputs(cfg, P, dummy_dir=T.complex_dir),
        T.complex_dir / "apr.pdb",
        T.complex_dir,
        pad,
        ion_conc_m=cfg.ion_conc_m,
        use_hmr=cfg.use_hmr,
        script_prefix="solvate",
        label=f"[{tag}] ",
    )
    logger.info(f"[{tag}] solvated (use_hmr={cfg.use_hmr}) → {T.solvated_top}")


def _prepare_implicit(cfg: Config, tag: str) -> None:
    """Implicit-solvent mode: the 'solvated' files are the vacuum complex
    with dummies (HMR applied if use_hmr), renamed into place prmtop last."""
    import os
    import shutil

    from ..common.leap import repartition_hydrogen_mass

    T = paths(cfg).tag(tag)
    cd = T.complex_dir
    tmp_top, tmp_rst, tmp_pdb = (
        cd / f"implicit_tmp.{e}" for e in ("prmtop", "rst7", "pdb")
    )
    shutil.copy(T.vac_top, tmp_top)
    shutil.copy(T.vac_rst7, tmp_rst)
    pmd.load_file(str(tmp_top), str(tmp_rst)).save(str(tmp_pdb), overwrite=True)
    if cfg.use_hmr:
        repartition_hydrogen_mass(tmp_top)
    os.replace(tmp_rst, T.solvated_rst7)
    os.replace(tmp_pdb, T.solvated_pdb)
    os.replace(tmp_top, T.solvated_top)
    logger.info(
        f"[{tag}] implicit solvent: no water box; system topology = vacuum "
        f"complex (use_hmr={cfg.use_hmr}) → {T.solvated_top}"
    )

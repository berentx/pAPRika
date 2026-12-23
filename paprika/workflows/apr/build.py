"""
Stage: per-tag vacuum complex oriented along Z, optional guest flip,
and a 3-dummy stack pointing away from the host.

Flow:
  1. tleap-build raw vacuum complex (no dummies)            → vac.{prmtop,rst7,pdb}
  2. parmed: orient along Z — host principal (ring) axis along +Z with
     cfg.g1 → cfg.g2 pointing +Z (host_axis: principal), or the g1→g2 vector
     itself along +Z (host_axis: guest / fallback) — and recenter the host
  3. optional flip_guest: rotate ONLY guest 180° about x-axis at the host center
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
from ..common.param import route_leap_lines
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
    identical — only DM1's side flips. G1 is always the guest anchor adjacent
    to D1, so D1-G1-G2 is near 180° when the guest axis is along Z (exactly
    180° with host_axis: guest). With host_axis: principal the guest axis
    may be tilted from the host axis, so the measured β (D1-G1-G2) can differ
    from 180° and between tags; beta_target: auto measures it per tag.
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
    """tleap inputs for this project's host/guest (+ optional co-solute +
    dummies) templates."""
    templates = [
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
    ]
    if cfg.cosolute_resname:
        cos_dir = getattr(P, "cosolute_par_dir", None) or (P.root / "cosolute")
        templates.append(
            (
                cfg.cosolute_resname,
                cos_dir / "cosolute.mol2",
                cos_dir / "cosolute.frcmod",
            )
        )
    return LeapInputs(
        gaff=cfg.gaff,
        templates=templates,
        dummy_dir=dummy_dir,
        extra_lines=route_leap_lines(cfg, P) + list(cfg.extra_leap_lines or []),
        water_model=cfg.water_model,
    )


# ── Geometry transforms ──────────────────────────────────────────────────────

# s[2]/s[1] above this → the host has no well-separated least-variance axis.
PRINCIPAL_AXIS_MAX_RATIO = 0.75
# |cos(host axis, g1→g2)| below this → the sign choice is nearly arbitrary.
GUEST_AXIS_MIN_COS = 0.3
# G1 farther than this (Å) from the host axis → warn (off-axis pull).
G1_MAX_RADIAL_OFFSET = 1.5


def _anchor_names(spec: str) -> list[str]:
    """Parse a single atom name or comma-separated centroid atom names."""
    return [n.strip() for n in str(spec).split(",") if n.strip()]


def _zalign(
    cfg: Config, structure: pmd.Structure, g1_name: str, g2_name: str
) -> pmd.Structure:
    if len(_anchor_names(g1_name)) == 1 and len(_anchor_names(g2_name)) == 1:
        G1 = f":{cfg.guest_resname}&@{g1_name}"
        G2 = f":{cfg.guest_resname}&@{g2_name}"
        return align.zalign(structure, G1, G2)
    p1 = np.asarray(_atom_pos(cfg, structure, g1_name), dtype=float)
    p2 = np.asarray(_atom_pos(cfg, structure, g2_name), dtype=float)
    R = _rotation_to_z(p2 - p1)
    structure.coordinates = (structure.coordinates - p1) @ R.T
    return structure


def _recenter_host_to_origin(
    cfg: Config, structure: pmd.Structure
) -> tuple[float, float, float]:
    """Translate the entire structure so the host's geometric center is at
    the origin.

    Run once, right after the orientation step, before any guest flips or dummy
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


def _rotation_to_z(v: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector `v` onto +Z (handles v ∥ ±Z)."""
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(v, z))
    k = np.cross(v, z)
    sn = float(np.linalg.norm(k))
    if sn < 1e-12:
        if c > 0:
            return np.identity(3)
        return np.diag([1.0, -1.0, -1.0])  # 180° about x
    k = k / sn
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.identity(3) + sn * K + (1.0 - c) * (K @ K)


def host_principal_axis(cfg: Config, structure: pmd.Structure):
    """(axis, singular_values, center) of the host: the least-variance SVD
    principal axis of the host heavy atoms (all host atoms if it has none
    with atomic number > 1) about their geometric center. `axis` is None if
    there are fewer than 3 atoms."""
    host = [a for a in structure.atoms if a.residue.name == cfg.host_resname]
    if not host:
        raise RuntimeError(f"no host atoms found for resname {cfg.host_resname!r}")
    heavy = [a for a in host if a.atomic_number > 1] or host
    xyz = np.array([[a.xx, a.xy, a.xz] for a in heavy], dtype=float)
    center = np.array([[a.xx, a.xy, a.xz] for a in host], dtype=float).mean(0)
    if len(xyz) < 3:
        return None, np.zeros(3), center
    _, sv, vt = np.linalg.svd(xyz - xyz.mean(0), full_matrices=False)
    return vt[2], sv, center


def _principal_align(cfg: Config, structure: pmd.Structure) -> bool:
    """Rotate the whole complex about the host geometric center so the host
    least-variance principal axis lies along +Z, signed so cfg.g1 → cfg.g2
    points +Z (cfg.g1 on −z, cfg.g2 on +z, preserving the tag semantics).
    Returns False (structure untouched) when the host has no well-separated
    ring axis; the caller then falls back to the legacy guest-axis align."""
    axis, sv, center = host_principal_axis(cfg, structure)
    if axis is None or sv[1] <= 0 or sv[2] / sv[1] > PRINCIPAL_AXIS_MAX_RATIO:
        ratio = sv[2] / sv[1] if sv[1] > 0 else float("nan")
        logger.warning(
            f"host {cfg.host_resname!r} has no well-separated principal axis "
            f"(s3/s2 = {ratio:.2f} > {PRINCIPAL_AXIS_MAX_RATIO}, globular or "
            f"non-ring host): falling back to host_axis: guest (g1→g2 along Z)"
        )
        return False
    g_vec = np.subtract(
        _atom_pos(cfg, structure, cfg.g2), _atom_pos(cfg, structure, cfg.g1)
    )
    norm = float(np.linalg.norm(g_vec))
    cos = float(np.dot(axis, g_vec) / norm) if norm > 0 else 0.0
    if cos < 0:
        axis = -axis
    if abs(cos) < GUEST_AXIS_MIN_COS:
        logger.warning(
            f"guest axis {cfg.g1}→{cfg.g2} is nearly perpendicular to the host "
            f"axis (|cos| = {abs(cos):.2f} < {GUEST_AXIS_MIN_COS}); which host "
            f"rim counts as −z is poorly defined — check g1/g2"
        )
    R = _rotation_to_z(axis)
    xyz = structure.coordinates
    structure.coordinates = (xyz - center) @ R.T + center
    tilt = float(np.degrees(np.arccos(np.clip(abs(cos), -1.0, 1.0))))
    logger.info(
        f"host principal axis → +Z (s = {sv[0]:.1f}, {sv[1]:.1f}, {sv[2]:.1f}; "
        f"guest axis {tilt:.1f}° off the host axis)"
    )
    return True


def orient_complex(cfg: Config, structure: pmd.Structure) -> pmd.Structure:
    """Canonical (tag-independent) orientation: host principal axis along +Z
    (host_axis: principal; falls back to the guest axis), or cfg.g1 → cfg.g2
    along +Z (host_axis: guest); then the host center to the origin."""
    aligned = cfg.host_axis == "principal" and _principal_align(cfg, structure)
    if not aligned:
        structure = _zalign(cfg, structure, cfg.g1, cfg.g2)
    _recenter_host_to_origin(cfg, structure)
    return structure


def check_g1_radial_offset(g1_pos, tag: str = "") -> float:
    """Distance (Å) of G1 from the Z axis (the host axis after orient); warn
    above G1_MAX_RADIAL_OFFSET — the pull then starts off the host axis."""
    off = float(np.hypot(g1_pos[0], g1_pos[1]))
    prefix = f"[{tag}] " if tag else ""
    if off > G1_MAX_RADIAL_OFFSET:
        logger.warning(
            f"{prefix}G1 is {off:.2f} Å from the host axis (> "
            f"{G1_MAX_RADIAL_OFFSET} Å): the pull starts off-axis"
        )
    else:
        logger.info(f"{prefix}G1 radial offset from the host axis: {off:.2f} Å")
    return off


def _atom_pos(
    cfg: Config, structure: pmd.Structure, atom_name: str, residue_name: str = ""
) -> tuple[float, float, float]:
    """Return (xx, xy, xz) of the atom (or geometric centroid of comma-separated
    atom names) in `residue_name` (defaults to cfg.guest_resname)."""
    rn = residue_name or cfg.guest_resname
    names = _anchor_names(atom_name)
    if len(names) == 1:
        for a in structure.atoms:
            if a.residue.name == rn and a.name == names[0]:
                return (float(a.xx), float(a.xy), float(a.xz))
        raise RuntimeError(f"atom {atom_name!r} not found in residue {rn!r}")
    want = set(names)
    coords = [
        [a.xx, a.xy, a.xz]
        for a in structure.atoms
        if a.residue.name == rn and a.name in want
    ]
    if len(coords) != len(names):
        raise RuntimeError(
            f"centroid anchor {atom_name!r} matched {len(coords)}/{len(names)} "
            f"atoms in residue {rn!r}"
        )
    c = np.mean(coords, axis=0)
    return (float(c[0]), float(c[1]), float(c[2]))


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
    return _atom_pos(cfg, structure, atom_name)[2]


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

    # 2) canonical orientation (host principal axis or g1→g2 along +Z, with
    # cfg.g1 on −z) then recenter host to origin. Identical for all 4 tags —
    # host orientation is the same across uu/ud/du/dd.
    structure = pmd.load_file(
        str(T.complex_dir / "vac.prmtop"),
        str(T.complex_dir / "vac.rst7"),
        structure=True,
    )
    logger.info(f"[{tag}] orient: host_axis={cfg.host_axis}")
    structure = orient_complex(cfg, structure)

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
    check_g1_radial_offset(g1_pos, tag)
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
    stationary = (cfg.host_resname,) + cfg.cosolute_resnames()
    host_x, host_y, host_z = _heavy_extent(s, stationary)
    guest_x, guest_y, guest_z = _heavy_extent(s, (cfg.guest_resname,))
    bound_x, bound_y, bound_z = _heavy_extent(s, stationary + (cfg.guest_resname,))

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
    n_ion_pairs: int | None = None,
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
    ex, ey, ez = _heavy_extent(
        s, (cfg.host_resname,) + cfg.cosolute_resnames() + (cfg.guest_resname,)
    )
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
        n_ion_pairs=n_ion_pairs,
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
    shared = cfg.uses_shared_topology()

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
    out_dir = T.complex_dir / "shared_tmp" if shared else T.complex_dir
    solvate(
        leap_inputs(cfg, P, dummy_dir=T.complex_dir),
        T.complex_dir / "apr.pdb",
        out_dir,
        pad,
        ion_conc_m=cfg.ion_conc_m,
        use_hmr=cfg.use_hmr,
        script_prefix="solvate",
        label=f"[{tag}] ",
    )
    if shared:
        _center_on_pull_span(cfg, tag, out_dir)
    logger.info(f"[{tag}] solvated (use_hmr={cfg.use_hmr}) → {T.solvated_top}")


# ── Shared-topology frame: pull-span centring + PBC margin ───────────────────

# Minimum distance (Å) between the guest centroid and any face of the
# (NPT-equilibrated) primary cell at every pull target. Wrapped trajectory
# frames place each molecule's centre in the primary cell, so a guest centroid
# that crosses a face would be written on the far side of the box while the
# (non-periodic) dummies stay put.
PBC_MARGIN_ANG = 3.0
SHARED_FRAME_JSON = "shared_frame.json"


def solute_resnames(cfg: Config) -> tuple[str, ...]:
    return (
        (cfg.host_resname,)
        + cfg.cosolute_resnames()
        + (cfg.guest_resname, "DM1", "DM2", "DM3")
    )


def guest_pull_centroids(cfg: Config, tag: str, structure: pmd.Structure):
    """Guest centroid (Å) in `structure`'s frame for the bound pose followed
    by every pull target: the guest is rigidly translated along D1→G1 so
    D1↔G1 equals the target, exactly as the pull windows are seeded."""
    g1_name, _ = get_tag_anchors(cfg, tag)
    g1_names = set(_anchor_names(g1_name))
    xyz = structure.coordinates
    d1 = [i for i, a in enumerate(structure.atoms) if a.residue.name == "DM1"]
    g1 = [
        i
        for i, a in enumerate(structure.atoms)
        if a.residue.name == cfg.guest_resname and a.name in g1_names
    ]
    guest = [
        i for i, a in enumerate(structure.atoms) if a.residue.name == cfg.guest_resname
    ]
    if len(d1) != 1 or len(g1) != len(g1_names) or not guest:
        raise RuntimeError(f"[{tag}] cannot locate DM1 / G1 ({g1_name}) / guest")
    axis = xyz[g1].mean(0) - xyz[d1[0]]
    r_bound = float(np.linalg.norm(axis))
    unit_axis = axis / r_bound
    c0 = xyz[guest].mean(0)
    out = [c0] + [c0 + (float(r) - r_bound) * unit_axis for r in cfg.pull_distances()]
    return np.array(out)


def wrap_residues(structure: pmd.Structure, box, skip: tuple[str, ...]) -> None:
    """Translate every residue not in `skip` by whole box vectors so its
    centroid lies in [0, box) (rectangular box, Å). In place."""
    L = np.asarray(box[:3], dtype=float)
    xyz = structure.coordinates
    for res in structure.residues:
        if res.name in skip:
            continue
        idx = [a.idx for a in res.atoms]
        c = xyz[idx].mean(0)
        xyz[idx] -= np.floor(c / L) * L
    structure.coordinates = xyz


def _center_on_pull_span(cfg: Config, tag: str, tmp_dir: Path) -> None:
    """Shift the freshly solvated shared box (tmp_dir/solvated.*) so the
    midpoint of the guest's whole path (bound pose through the last pull
    target) sits at the box centre, re-image the solvent into the primary
    cell, and move the result into complex/ (prmtop last)."""
    import json
    import os
    import shutil

    T = paths(cfg).tag(tag)
    s = pmd.load_file(
        str(tmp_dir / "solvated.prmtop"), str(tmp_dir / "solvated.rst7"), structure=True
    )
    L = np.asarray(s.box[:3], dtype=float)
    cents = guest_pull_centroids(cfg, tag, s)
    mid = (cents.min(0) + cents.max(0)) / 2.0
    shift = L / 2.0 - mid
    s.coordinates = s.coordinates + shift
    wrap_residues(s, s.box, solute_resnames(cfg))
    s.save(str(T.solvated_rst7), format="rst7", overwrite=True)
    s.save(str(T.solvated_pdb), overwrite=True)
    (T.complex_dir / SHARED_FRAME_JSON).write_text(
        json.dumps(
            {"centered_on": "pull_span_midpoint", "shift_ang": shift.tolist()},
            indent=1,
        )
        + "\n"
    )
    os.replace(tmp_dir / "solvated.prmtop", T.solvated_top)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info(
        f"[{tag}] shared box centred on the pull-span midpoint "
        f"(shift {shift[0]:+.2f}, {shift[1]:+.2f}, {shift[2]:+.2f} Å)"
    )


def check_pull_pbc_margin(
    cfg: Config, tag: str, structure: pmd.Structure, box
) -> float:
    """Raise unless the guest centroid stays >= PBC_MARGIN_ANG inside the
    primary cell [0, box) for the bound pose and every pull target (frame of
    `structure`, box in Å — pass the smallest box the windows will see, e.g.
    the NPT-equilibrated one). Returns the smallest margin (Å)."""
    L = np.asarray(box[:3], dtype=float)
    cents = guest_pull_centroids(cfg, tag, structure)
    margin = float(np.min(np.concatenate([cents, L - cents], axis=1)))
    if margin < PBC_MARGIN_ANG:
        worst = int(np.argmin(np.min(np.concatenate([cents, L - cents], axis=1), 1)))
        what = "bound pose" if worst == 0 else f"pull window p{worst - 1:03d}"
        raise RuntimeError(
            f"[{tag}] shared topology: the guest centroid of the {what} is "
            f"{margin:.2f} Å from a face of the {L[0]:.1f} x {L[1]:.1f} x "
            f"{L[2]:.1f} Å cell (< {PBC_MARGIN_ANG} Å); wrapped trajectory "
            f"frames would split it from the dummies. Increase margin_ang, or "
            f"re-initialise the tag with shared_topology/remd on from the start "
            f"(the shared box is then centred on the pull span)"
        )
    return margin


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

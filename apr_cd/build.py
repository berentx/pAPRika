"""
Stage: per-tag vacuum complex with z-aligned guest, optional guest flip,
and a 3-dummy stack pointing away from the host.

Flow:
  1. tleap-build raw vacuum complex (no dummies)            → vac.{prmtop,rst7,pdb}
  2. parmed: z-align G1↔G2 axis along Z (G1 below G2)
  3. optional flip_guest: rotate ONLY guest 180° about x-axis at G1↔G2 midpoint
  4. parmed: add D1, D2, D3 dummies at z = d0 + sign(d0)·{0, 3, 5.2}
  5. tleap-rebuild with dummies                             → apr.{prmtop,rst7,pdb}

`d0` magnitude comes from C.d0_ang; sign from TAGS[tag]['d0_sign'].
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import textwrap
from pathlib import Path

import parmed as pmd

from paprika.build import align, dummy

from _config import C, TAGS, paths


logger = logging.getLogger('build')


def get_tag_anchors(tag: str) -> tuple[str, str]:
    """Return (g1_atomname, g2_atomname) for this tag.

    The 4 tags sample 2 guest poses × 2 pull directions:

      pose P  (uu, ud):  C.g1 at host-relative −z, C.g2 at +z. Used when
                         flip_guest=False.
      pose Q  (du, dd):  midpoint-flipped P (C.g1 at +z, C.g2 at −z).
                         uu↔du and ud↔dd have the same guest envelope with
                         head/tail atom labels swapped — i.e. they are
                         mirror-label images of each other.

      d0<0  (uu, du):    DM1 stack at −z (below host).
      d0>0  (ud, dd):    DM1 stack at +z (above host).

    G1 (the anchor — held 6 Å from D1 with angle D2-D1-G1 = 180°) is
    whichever of (C.g1, C.g2) sits on the dummy side of the pose. That's
    a swap iff exactly one of {pose-flipped, d0-positive} is true:

      tag | flip | d0>0 | swap? | (G1,           G2)
      ----|------|------|-------|---------------------------
      uu  | F    | F    | F     | (C.g1=tail,    C.g2=head)
      ud  | F    | T    | T     | (C.g2=head,    C.g1=tail)
      du  | T    | F    | T     | (C.g2=head,    C.g1=tail)
      dd  | T    | T    | F     | (C.g1=tail,    C.g2=head)

    Within each pose pair {uu,ud} or {du,dd}, the guest position is
    identical — only DM1's side flips. The angle restraint D1-G1-G2 = 180°
    holds in every tag because G1 is always the atom adjacent to D1.
    """
    flip = TAGS[tag]['flip_guest']
    d0_pos = TAGS[tag]['d0_sign'] > 0
    if flip ^ d0_pos:
        return C.g2, C.g1
    return C.g1, C.g2


def signed_d0(tag: str) -> float:
    return TAGS[tag]['d0_sign'] * abs(C.d0_ang)


# ── tleap builds ─────────────────────────────────────────────────────────────

_TLEAP_HEADER = """\
source leaprc.{gaff}
source leaprc.lipid21
set default PBRadii mbondi2
"""


def _tleap_build_vac(matched_pdb: Path, host_mol2: Path, host_frcmod: Path,
                     guest_mol2: Path, guest_frcmod: Path, out_dir: Path,
                     with_dummy: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = 'apr' if with_dummy else 'vac'
    lines = [_TLEAP_HEADER.format(gaff=C.gaff)]
    # Custom atom types / extra parameter sets must load before the templates.
    lines += list(getattr(C, 'extra_leap_lines', None) or [])
    lines += [
        f'loadamberparams {host_frcmod.resolve()}',
        f'{C.host_resname} = loadmol2 {host_mol2.resolve()}',
        f'loadamberparams {guest_frcmod.resolve()}',
        f'{C.guest_resname} = loadmol2 {guest_mol2.resolve()}',
    ]
    if with_dummy:
        lines += [
            f'loadamberparams {(out_dir / "dummy.frcmod").resolve()}',
            f'DM1 = loadmol2 {(out_dir / "dm1.mol2").resolve()}',
            f'DM2 = loadmol2 {(out_dir / "dm2.mol2").resolve()}',
            f'DM3 = loadmol2 {(out_dir / "dm3.mol2").resolve()}',
        ]
    lines += [
        f'model = loadpdb {matched_pdb.resolve()}',
        'check model',
        f'savepdb model {prefix}.pdb',
        f'saveamberparm model {prefix}.prmtop {prefix}.rst7',
        'quit',
    ]
    inp = out_dir / f'{prefix}.tleap.in'
    inp.write_text('\n'.join(lines) + '\n')
    res = subprocess.run(['tleap', '-f', inp.name],
                         cwd=str(out_dir), capture_output=True, text=True, encoding='utf-8')
    if not (out_dir / f'{prefix}.prmtop').exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f'tleap failed to build {prefix}.prmtop in {out_dir}')


# ── Geometry transforms ──────────────────────────────────────────────────────

def _zalign(structure: pmd.Structure, g1_name: str, g2_name: str) -> pmd.Structure:
    G1 = f':{C.guest_resname}&@{g1_name}'
    G2 = f':{C.guest_resname}&@{g2_name}'
    return align.zalign(structure, G1, G2)


def _recenter_host_to_origin(structure: pmd.Structure) -> tuple[float, float, float]:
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
    host_atoms = [a for a in structure.atoms
                  if a.residue.name == C.host_resname]
    n = len(host_atoms)
    if n == 0:
        raise RuntimeError(
            f'no host atoms found for resname {C.host_resname!r}')
    hx = sum(a.xx for a in host_atoms) / n
    hy = sum(a.xy for a in host_atoms) / n
    hz = sum(a.xz for a in host_atoms) / n
    for a in structure.atoms:
        a.xx -= hx
        a.xy -= hy
        a.xz -= hz
    return (-hx, -hy, -hz)


def _atom_pos(structure: pmd.Structure, atom_name: str,
              residue_name: str = '') -> tuple[float, float, float]:
    """Return (xx, xy, xz) of the first atom matching name (and optional
    residue name; defaults to C.guest_resname) in the structure."""
    rn = residue_name or C.guest_resname
    for a in structure.atoms:
        if a.residue.name == rn and a.name == atom_name:
            return (float(a.xx), float(a.xy), float(a.xz))
    raise RuntimeError(f'atom {atom_name!r} not found in residue {rn!r}')


def _flip_guest_180_about_x(structure: pmd.Structure, pivot_z: float) -> None:
    """Rotate the guest 180° about the x-axis through (·, 0, pivot_z).

    Map: (x, y, z) → (x, -y, 2·pivot_z - z). Host atoms are untouched.

    With pivot_z = midpoint of G1-G2 in z, this swaps G1↔G2 along z while
    leaving the host (and chirality — this is a rotation, not a reflection)
    intact. After the swap, the atom that was 'config.g2' sits where
    'config.g1' was; the swapped-anchor convention (g1=config.g2, g2=config.g1)
    used by flipped tags then puts the new G1 at the same z as uu's G1.
    Used for `du` and `dd` (flip_guest=True)."""
    for atom in structure.atoms:
        if atom.residue.name == C.guest_resname:
            atom.xy = -atom.xy
            atom.xz = 2.0 * pivot_z - atom.xz


def _flip_guest_180_about_x_at_origin(structure: pmd.Structure) -> None:
    """Rotate ONLY the guest 180° about the x-axis through the origin.
    Map: (x, y, z) → (x, -y, -z) for guest atoms; host untouched.

    Used for d0>0 tags (`ud`, `dd`). With the host pre-centered to the
    origin by `_recenter_host_to_origin`, this rotation maps the guest to
    its mirror image through the host's equatorial plane — producing a
    u-pair / d-pair build pair that is geometrically symmetric (modulo the
    host's intrinsic chirality). Host position is identical across all 4
    tags; only the guest moves."""
    for atom in structure.atoms:
        if atom.residue.name == C.guest_resname:
            atom.xy = -atom.xy
            atom.xz = -atom.xz


def _guest_anchor_z(structure: pmd.Structure, atom_name: str) -> float:
    for a in structure.atoms:
        if a.residue.name == C.guest_resname and a.name == atom_name:
            return float(a.xz)
    raise RuntimeError(f'guest anchor {atom_name!r} not found in '
                       f':{C.guest_resname}')


def _add_dummy_stack(structure: pmd.Structure, d0: float,
                     g1_pos: tuple[float, float, float]) -> pmd.Structure:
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
    structure = dummy.add_dummy(structure, residue_name='DM1',
                                x=gx, y=gy, z=gz + d0)
    structure = dummy.add_dummy(structure, residue_name='DM2',
                                x=gx, y=gy, z=gz + d0 + sign * 3.0)
    structure = dummy.add_dummy(structure, residue_name='DM3',
                                x=gx, y=gy - sign * 2.2,
                                z=gz + d0 + sign * 5.2)
    return structure


# ── Stage entrypoint ─────────────────────────────────────────────────────────

def stage_build(tag: str, params: dict) -> None:
    """
    Build the per-tag vacuum complex with dummies.

    Inputs (`params` dict from stage_param):
        host_mol2, host_frcmod, guest_mol2, guest_frcmod, complex_matched

    Outputs (under <tag>/complex/):
        apr.prmtop, apr.rst7, apr.pdb
    """
    P = paths()
    T = P.tag(tag)
    if T.vac_top.exists() and T.vac_rst7.exists():
        logger.info(f'[{tag}] vac complex exists, skipping build')
        _write_bound_state(tag)
        return

    T.complex_dir.mkdir(parents=True, exist_ok=True)
    g1, g2 = get_tag_anchors(tag)
    d0 = signed_d0(tag)
    flip = TAGS[tag]['flip_guest']
    logger.info(f'[{tag}] build: flip_guest={flip}, d0={d0:+.1f}, '
                f'(g1,g2)=({g1},{g2})')

    # 1) raw vacuum complex
    vac_top = T.complex_dir / 'vac.prmtop'
    if not vac_top.exists():
        _tleap_build_vac(params['complex_matched'],
                         params['host_mol2'], params['host_frcmod'],
                         params['guest_mol2'], params['guest_frcmod'],
                         T.complex_dir, with_dummy=False)

    # 2) z-align in canonical orientation (g1→origin, g2 along +z) then
    # recenter host to origin. Identical for all 4 tags — host orientation
    # is the same across uu/ud/du/dd.
    structure = pmd.load_file(str(T.complex_dir / 'vac.prmtop'),
                              str(T.complex_dir / 'vac.rst7'),
                              structure=True)
    structure = _zalign(structure, C.g1, C.g2)
    shift = _recenter_host_to_origin(structure)
    logger.info(f'[{tag}] host recentered to origin (shift Δ='
                f'{shift[0]:+.3f}, {shift[1]:+.3f}, {shift[2]:+.3f})')

    # 3) For flipped poses, rotate ONLY the guest 180° about the x-axis
    # through the HOST CENTER (origin). The host was recentered to the
    # origin in step 2, so this maps the guest to its mirror image through
    # the host's equatorial plane — relocating the polar head from one rim
    # to the OPPOSITE rim (primary→secondary). This is the correct
    # secondary-face pose. (The earlier midpoint-pivot flip,
    # `_flip_guest_180_about_x`, conserved the guest's own midpoint and
    # left the head parked mid-cavity — wrong; see git history / plan.)
    if flip:
        z1 = _guest_anchor_z(structure, C.g1)
        z2 = _guest_anchor_z(structure, C.g2)
        logger.info(f'[{tag}] guest flip about host center '
                    f'(origin); pre-flip G1@{z1:.3f}, G2@{z2:.3f}')
        _flip_guest_180_about_x_at_origin(structure)

    # 4) add dummy stack pointing away from host, anchored to G1's final
    # position. `g1` was resolved by get_tag_anchors above and is the atom on
    # the dummy side of the guest (C.g1 for d0<0 in pose P / d0>0 in pose Q;
    # C.g2 for d0>0 in pose P / d0<0 in pose Q).
    g1_pos = _atom_pos(structure, g1)
    logger.info(f'[{tag}] effective G1 ({g1}) at '
                f'({g1_pos[0]:+.3f}, {g1_pos[1]:+.3f}, {g1_pos[2]:+.3f})')
    structure = _add_dummy_stack(structure, d0, g1_pos)

    aligned_pdb = T.complex_dir / 'aligned_with_dummy.pdb'
    structure.save(str(aligned_pdb), overwrite=True)
    structure.save(str(T.complex_dir / 'aligned_with_dummy.prmtop'), overwrite=True)
    structure.save(str(T.complex_dir / 'aligned_with_dummy.rst7'),   overwrite=True)

    # 5) write dummy parameter files
    dummy.write_dummy_frcmod(filepath=str(T.complex_dir / 'dummy.frcmod'))
    dummy.write_dummy_mol2(residue_name='DM1',
                           filepath=str(T.complex_dir / 'dm1.mol2'))
    dummy.write_dummy_mol2(residue_name='DM2',
                           filepath=str(T.complex_dir / 'dm2.mol2'))
    dummy.write_dummy_mol2(residue_name='DM3',
                           filepath=str(T.complex_dir / 'dm3.mol2'))

    # 6) rebuild via tleap (so the prmtop has dummies registered)
    _tleap_build_vac(aligned_pdb,
                     params['host_mol2'], params['host_frcmod'],
                     params['guest_mol2'], params['guest_frcmod'],
                     T.complex_dir, with_dummy=True)
    logger.info(f'[{tag}] vac complex with dummies built: {T.vac_top}')

    # 7) Measure the bound-state D1-G1 distance from the just-built complex
    # and write it to bound_state.json. smd.py reads this to auto-set r0.
    _write_bound_state(tag)


def _write_bound_state(tag: str) -> None:
    """Measure D1↔G1 distance + dummy/guest z-coords in the post-build vac
    complex and write to <tag>/complex/bound_state.json. Idempotent."""
    import json
    import numpy as np
    from parmed.amber.mask import AmberMask

    P = paths()
    T = P.tag(tag)
    out = T.complex_dir / 'bound_state.json'
    if out.exists():
        return
    g1, _ = get_tag_anchors(tag)
    s = pmd.load_file(str(T.vac_top), str(T.vac_rst7), structure=True)

    g1_idx = list(AmberMask(s, f':{C.guest_resname}&@{g1}').Selected())
    d1_idx = list(AmberMask(s, ':DM1').Selected())
    if len(g1_idx) != 1 or len(d1_idx) != 1:
        raise RuntimeError(f'[{tag}] failed to resolve D1 / G1 in vac '
                           f'(D1={d1_idx}, G1={g1_idx})')
    d1 = s.atoms[d1_idx[0]]
    g1a = s.atoms[g1_idx[0]]
    r0 = float(np.sqrt((d1.xx - g1a.xx) ** 2 +
                        (d1.xy - g1a.xy) ** 2 +
                        (d1.xz - g1a.xz) ** 2))

    out.write_text(json.dumps({
        'r0_measured': r0,
        'd1': {'xx': d1.xx, 'xy': d1.xy, 'xz': d1.xz},
        'g1': {'name': g1a.name, 'xx': g1a.xx, 'xy': g1a.xy, 'xz': g1a.xz},
    }, indent=2))
    logger.info(f'[{tag}] bound-state D1↔G1 = {r0:.3f} Å → {out}')

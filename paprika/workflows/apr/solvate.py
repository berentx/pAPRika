"""
Stage: solvate the per-tag vacuum complex into a rectangular box sized to
accommodate the post-pull configuration.

Box-sizing formula (host & guest extents from the bound state, dummies
non-interacting and ignored; max_R = cfg.r1):

    box_z  = host_z_extent + guest_z_extent + max_R + margin
    box_xy = max(host_xy_extent, guest_xy_extent) + margin

tleap clearance per axis = (box_dim - bound_state_solute_dim) / 2.

Two-pass tleap: pass 1 counts waters → ion count; pass 2 re-solvates with
neutralizing + concentration ions in a single tleap invocation (so box
metadata is preserved).
"""

from __future__ import annotations

import logging
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import parmed as pmd

from .config import Config
from .paths import paths

logger = logging.getLogger("solvate")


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
    # Use the uu/up vacuum complex as the geometric reference: extents are
    # invariant under flip_guest + d0 sign, so any tag works.
    ref_top = P.tag("uu").vac_top
    ref_rst = P.tag("uu").vac_rst7
    if not (ref_top.exists() and ref_rst.exists()):
        # Fall back to whatever tag exists.
        for tag in ("ud", "du", "dd"):
            if P.tag(tag).vac_top.exists():
                ref_top = P.tag(tag).vac_top
                ref_rst = P.tag(tag).vac_rst7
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


def _extra_leap_block(cfg: Config) -> str:
    """cfg.extra_leap_lines rendered for interpolation into the dedent'd tleap
    templates below: each line indented to match the literal's 8-space body,
    terminated so the placeholder is followed directly by the next command.
    Empty config → '' (scripts are byte-identical to the pre-patch output)."""
    lines = list(getattr(cfg, "extra_leap_lines", None) or [])
    if not lines:
        return ""
    return "\n        ".join(lines) + "\n        "


def _tleap_solvate_script(
    cfg: Config,
    tag: str,
    pad: tuple[float, float, float],
    n_ions: int = 0,
    with_save: bool = False,
) -> str:
    P = paths(cfg)
    T = P.tag(tag)
    cd = T.complex_dir
    pad_x, pad_y, pad_z = pad
    save_block = (
        "savepdb model solvated.pdb\n"
        "saveamberparm model solvated.prmtop solvated.rst7\n"
        if with_save
        else "saveamberparm model pass1.prmtop pass1.rst7\n"
    )
    ion_block = (
        (f"addionsrand model Na+ {n_ions}\n" f"addionsrand model Cl- {n_ions}\n")
        if n_ions > 0
        else ""
    )
    extra_block = _extra_leap_block(cfg)
    return textwrap.dedent(
        f"""\
        source leaprc.{cfg.gaff}
        source leaprc.lipid21
        source leaprc.water.tip3p
        set default PBRadii mbondi2
        {extra_block}loadamberparams {(P.host_par_dir / 'host.frcmod').resolve()}
        {cfg.host_resname} = loadmol2 {(P.host_par_dir / 'host.mol2').resolve()}
        loadamberparams {(P.guest_par_dir / 'guest.frcmod').resolve()}
        {cfg.guest_resname} = loadmol2 {(P.guest_par_dir / 'guest.mol2').resolve()}
        loadamberparams {(cd / 'dummy.frcmod').resolve()}
        DM1 = loadmol2 {(cd / 'dm1.mol2').resolve()}
        DM2 = loadmol2 {(cd / 'dm2.mol2').resolve()}
        DM3 = loadmol2 {(cd / 'dm3.mol2').resolve()}
        model = loadpdb {(cd / 'apr.pdb').resolve()}
        solvateBox model TIP3PBOX {{ {pad_x:.3f} {pad_y:.3f} {pad_z:.3f} }}
        addionsrand model Na+ 0
        addionsrand model Cl- 0
        {ion_block}{save_block}
        quit
    """
    )


def _tleap_solvate_script_generic(
    cfg: Config,
    complex_dir: Path,
    model_pdb: Path,
    pad: tuple[float, float, float],
    n_ions: int,
    save_prefix: str,
) -> str:
    """tleap script that loads an arbitrary `model_pdb` (host+guest+dummies),
    solvates it, adds ions, and saves to `save_prefix.{pdb,prmtop,rst7}`.

    Dummy mol2/frcmod are read from `complex_dir` (built once at build time);
    host/guest params from the shared top-level par dirs. Run with cwd set to
    the desired output directory."""
    P = paths(cfg)
    pad_x, pad_y, pad_z = pad
    ion_block = (
        (f"addionsrand model Na+ {n_ions}\n" f"addionsrand model Cl- {n_ions}\n")
        if n_ions > 0
        else ""
    )
    extra_block = _extra_leap_block(cfg)
    return textwrap.dedent(
        f"""\
        source leaprc.{cfg.gaff}
        source leaprc.lipid21
        source leaprc.water.tip3p
        set default PBRadii mbondi2
        {extra_block}loadamberparams {(P.host_par_dir / 'host.frcmod').resolve()}
        {cfg.host_resname} = loadmol2 {(P.host_par_dir / 'host.mol2').resolve()}
        loadamberparams {(P.guest_par_dir / 'guest.frcmod').resolve()}
        {cfg.guest_resname} = loadmol2 {(P.guest_par_dir / 'guest.mol2').resolve()}
        loadamberparams {(complex_dir / 'dummy.frcmod').resolve()}
        DM1 = loadmol2 {(complex_dir / 'dm1.mol2').resolve()}
        DM2 = loadmol2 {(complex_dir / 'dm2.mol2').resolve()}
        DM3 = loadmol2 {(complex_dir / 'dm3.mol2').resolve()}
        model = loadpdb {model_pdb.resolve()}
        solvateBox model TIP3PBOX {{ {pad_x:.3f} {pad_y:.3f} {pad_z:.3f} }}
        addionsrand model Na+ 0
        addionsrand model Cl- 0
        {ion_block}savepdb model {save_prefix}.pdb
        saveamberparm model {save_prefix}.prmtop {save_prefix}.rst7
        quit
    """
    )


def target_box(cfg: Config) -> tuple[float, float, float]:
    """The (x, y, z) box dimensions used for ALL windows — sized once for the
    bound solute + full pull span (max_R) + margin, exactly as the shared
    stage_solvate box. Reused per-window so every window has an IDENTICAL box."""
    return _compute_clearances(cfg)[3]["target_box"]


def solvate_model(
    cfg: Config,
    complex_dir: Path,
    model_pdb: Path,
    out_dir: Path,
    box: tuple[float, float, float] | None = None,
) -> Path:
    """Solvate a single (already-positioned) host+guest+dummy `model_pdb` into
    a box of fixed dimensions `box` under `out_dir`. Two-pass tleap (count
    waters → ion count), then HMR. Produces out_dir/solvated.{prmtop,rst7,pdb}.
    Returns the prmtop.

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
    out_dir.mkdir(parents=True, exist_ok=True)
    sol_top = out_dir / "solvated.prmtop"
    sol_rst = out_dir / "solvated.rst7"
    sol_pdb = out_dir / "solvated.pdb"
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

    # Pass 1 — count waters.
    inp1 = out_dir / "win_solvate1.tleap.in"
    inp1.write_text(
        _tleap_solvate_script_generic(
            cfg, complex_dir, model_pdb, pad, n_ions=0, save_prefix="pass1"
        )
    )
    subprocess.run(
        ["tleap", "-f", inp1.name],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    pre_top = out_dir / "pass1.prmtop"
    if not pre_top.exists():
        raise RuntimeError(f"tleap pass 1 failed in {out_dir}")
    pre = pmd.load_file(str(pre_top))
    n_waters = sum(1 for r in pre.residues if r.name in ("WAT", "HOH", "TIP3"))
    n_ions = max(1, int(cfg.ion_conc_m / 55.5 * n_waters))

    # Pass 2 — solvate + ions + save.
    inp2 = out_dir / "win_solvate2.tleap.in"
    inp2.write_text(
        _tleap_solvate_script_generic(
            cfg, complex_dir, model_pdb, pad, n_ions=n_ions, save_prefix="solvated"
        )
    )
    subprocess.run(
        ["tleap", "-f", inp2.name],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not sol_top.exists():
        raise RuntimeError(f"tleap pass 2 failed in {out_dir}")
    for f in (out_dir / "pass1.prmtop", out_dir / "pass1.rst7"):
        f.unlink(missing_ok=True)

    # Regenerate solvated.pdb from rst7 so dummy positions are box-consistent
    # (same fix as stage_solvate).
    p = pmd.load_file(str(sol_top), str(sol_rst))
    p.save(str(sol_pdb), overwrite=True)

    if cfg.use_hmr:
        from parmed.tools import HMassRepartition

        p = pmd.load_file(str(sol_top))
        HMassRepartition(p, 3.024).execute()
        p.save(str(sol_top), overwrite=True)
    return sol_top


def stage_solvate(cfg: Config, tag: str) -> None:
    P = paths(cfg)
    T = P.tag(tag)
    if T.solvated_top.exists():
        logger.info(f"[{tag}] solvated.prmtop exists, skipping")
        return
    if not T.vac_top.exists():
        raise RuntimeError(f"[{tag}] vacuum complex missing; run build first")

    pad_x, pad_y, pad_z, info = _compute_clearances(cfg)
    pad = (pad_x, pad_y, pad_z)
    logger.info(
        f'[{tag}] solvate: host={info["host_extent"]}, '
        f'guest={info["guest_extent"]}, max_R={info["max_R"]}, '
        f'margin={info["margin"]}'
    )
    logger.info(
        f'[{tag}] target box ≈ {info["target_box"]}; '
        f"clearance = ({pad[0]:.2f}, {pad[1]:.2f}, {pad[2]:.2f}) Å"
    )

    cd = T.complex_dir

    # Pass 1 — count waters to compute n_ions.
    inp1 = cd / "solvate1.tleap.in"
    inp1.write_text(_tleap_solvate_script(cfg, tag, pad, n_ions=0, with_save=False))
    res = subprocess.run(
        ["tleap", "-f", inp1.name],
        cwd=str(cd),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    pre_top = cd / "pass1.prmtop"
    if not pre_top.exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f"[{tag}] tleap pass 1 failed")

    pre = pmd.load_file(str(pre_top))
    n_waters = sum(1 for r in pre.residues if r.name in ("WAT", "HOH", "TIP3"))
    n_ions = max(1, int(cfg.ion_conc_m / 55.5 * n_waters))
    logger.info(
        f"[{tag}] pass1 waters={n_waters}; adding {n_ions} Na+/Cl- "
        f"(target {cfg.ion_conc_m} M)"
    )

    # Pass 2 — single tleap shot: solvate + ions + save (preserves CRYST1).
    inp2 = cd / "solvate2.tleap.in"
    inp2.write_text(_tleap_solvate_script(cfg, tag, pad, n_ions=n_ions, with_save=True))
    res = subprocess.run(
        ["tleap", "-f", inp2.name],
        cwd=str(cd),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not T.solvated_top.exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f"[{tag}] tleap pass 2 failed")

    for f in (cd / "pass1.prmtop", cd / "pass1.rst7"):
        f.unlink(missing_ok=True)

    # tleap's savepdb writes the *pre-translation* coordinates while
    # saveamberparm writes the box-centered ones — they disagree when
    # solvateBox shifts the system. paprika's apply_positional_restraints
    # reads positions from the PDB, so we must regenerate solvated.pdb
    # from the rst7 to keep dummy positions consistent.
    p = pmd.load_file(str(T.solvated_top), str(T.solvated_rst7))
    p.save(str(T.solvated_pdb), overwrite=True)
    logger.info(f"[{tag}] regenerated solvated.pdb from rst7 (consistent coords)")

    # HMR (hydrogen mass repartitioning) — enables a 4 fs production
    # timestep. Skipped when `use_hmr=False`, in which case the timestep
    # falls back to 2 fs (see Config.timestep_ps).
    if cfg.use_hmr:
        from parmed.tools import HMassRepartition

        p = pmd.load_file(str(T.solvated_top))
        m_before = sum(a.mass for a in p.atoms)
        HMassRepartition(p, 3.024).execute()
        m_after = sum(a.mass for a in p.atoms)
        if abs(m_after - m_before) > 1e-3:
            raise RuntimeError(
                f"[{tag}] HMR did not conserve mass: " f"Δ={m_after - m_before:+.6f}"
            )
        p.save(str(T.solvated_top), overwrite=True)
        logger.info(f"[{tag}] solvated + HMR → {T.solvated_top}")
    else:
        logger.info(
            f"[{tag}] solvated (use_hmr=false, 2 fs timestep) → " f"{T.solvated_top}"
        )

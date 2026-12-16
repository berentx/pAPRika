"""
tleap helpers shared by the workflows: one vacuum-build template and one
solvation template (two-pass: count waters → ion count → solvate + ions),
plus optional hydrogen mass repartitioning of the solvated topology.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import parmed as pmd

logger = logging.getLogger("leap")

WATER_RESNAMES = ("WAT", "HOH", "TIP3")
WATER_MODELS = {
    "tip3p": ("leaprc.water.tip3p", "TIP3PBOX"),
    "opc": ("leaprc.water.opc", "OPCBOX"),
    "opc3": ("leaprc.water.opc3", "OPC3BOX"),
    "tip4pew": ("leaprc.water.tip4pew", "TIP4PEWBOX"),
}
HMR_HYDROGEN_MASS = 3.024


@dataclass
class LeapInputs:
    """Everything tleap needs to load a host-guest(-dummy) model.

    templates: (resname, mol2, frcmod) per residue template, loaded in order.
    dummy_dir: directory holding dummy.frcmod + dm{1,2,3}.mol2, or None.
    extra_lines: raw tleap lines inserted right after the `source` block and
        before any template is loaded (e.g. `addAtomTypes` for q4md hosts).
    water_model: Amber water model key in WATER_MODELS ('tip3p', 'opc', etc.).
    protect_water: re-source the water model's leaprc after every other
        parameter set in solvated builds, so a parameter file loaded by
        `extra_lines` cannot silently replace the water/ion parameters (e.g.
        glycam04.dat redefines OW/HW with TIP3P values, which turns OPC water
        into a 0.9572 Å O-H TIP3P/OPC hybrid). None (default) → automatic: on
        whenever `extra_lines` loads parameters (see `loads_parameters`).
    """

    gaff: str
    templates: List[Tuple[str, Path, Path]]
    dummy_dir: Optional[Path] = None
    extra_lines: List[str] = field(default_factory=list)
    water_model: str = "tip3p"
    protect_water: Optional[bool] = None


def _water_spec(water_model: str) -> Tuple[str, str]:
    key = (water_model or "tip3p").lower()
    if key not in WATER_MODELS:
        raise ValueError(
            f"unknown water_model {water_model!r}; valid: {sorted(WATER_MODELS)}"
        )
    return WATER_MODELS[key]


_PARAM_LOAD_RE = re.compile(r"^\s*(loadamberparams|source)\b", re.IGNORECASE)


def loads_parameters(lines: Sequence[str]) -> bool:
    """True if any tleap line loads a parameter set (`loadAmberParams` or
    `source`), i.e. could overwrite parameters defined earlier."""
    return any(_PARAM_LOAD_RE.match(str(line)) for line in lines or [])


def water_protection_lines(water_model: str) -> List[str]:
    """tleap lines that (re-)establish `water_model`'s water and ion
    parameters. Re-sourcing the leaprc (rather than listing its frcmods)
    stays correct across AmberTools versions whose ion frcmod sets differ."""
    leaprc, _ = _water_spec(water_model)
    return [f"source {leaprc}"]


def _protect_water(inp: LeapInputs) -> bool:
    if inp.protect_water is None:
        return loads_parameters(inp.extra_lines)
    return bool(inp.protect_water)


def _header(inp: LeapInputs, water: bool) -> List[str]:
    lines = [f"source leaprc.{inp.gaff}", "source leaprc.lipid21"]
    if water:
        leaprc, _ = _water_spec(inp.water_model)
        lines.append(f"source {leaprc}")
    lines.append("set default PBRadii mbondi2")
    # Custom atom types / extra parameter sets must load before the templates.
    lines += list(inp.extra_lines or [])
    for resname, mol2, frcmod in inp.templates:
        lines += [
            f"loadamberparams {Path(frcmod).resolve()}",
            f"{resname} = loadmol2 {Path(mol2).resolve()}",
        ]
    if inp.dummy_dir is not None:
        d = Path(inp.dummy_dir)
        lines += [
            f'loadamberparams {(d / "dummy.frcmod").resolve()}',
            f'DM1 = loadmol2 {(d / "dm1.mol2").resolve()}',
            f'DM2 = loadmol2 {(d / "dm2.mol2").resolve()}',
            f'DM3 = loadmol2 {(d / "dm3.mol2").resolve()}',
        ]
    if water and _protect_water(inp):
        # Last parameter load of the script: nothing after it can clobber the
        # selected water model's OW/HW/EP and ion parameters.
        lines += water_protection_lines(inp.water_model)
    return lines


def run_tleap(lines: Sequence[str], cwd: Path, script_name: str, expect: Path):
    """Write `lines` to cwd/script_name, run tleap, and raise if `expect`
    was not produced (printing the tail of tleap's output)."""
    inp = Path(cwd) / script_name
    inp.write_text("\n".join(lines) + "\n")
    res = subprocess.run(
        ["tleap", "-f", inp.name],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not Path(expect).exists():
        print(res.stdout[-3000:])
        raise RuntimeError(f"tleap failed to produce {expect} (script {inp})")
    return res


def build_vacuum(inp: LeapInputs, model_pdb: Path, out_dir: Path, prefix: str):
    """Build <prefix>.{pdb,prmtop,rst7} in out_dir from model_pdb (no water)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = _header(inp, water=False) + [
        f"model = loadpdb {Path(model_pdb).resolve()}",
        "check model",
        f"savepdb model {prefix}.pdb",
        f"saveamberparm model {prefix}.prmtop {prefix}.rst7",
        "quit",
    ]
    run_tleap(lines, out_dir, f"{prefix}.tleap.in", out_dir / f"{prefix}.prmtop")


def _solvate_lines(inp, model_pdb, pad, n_ions, save_prefix, save_pdb):
    pad_x, pad_y, pad_z = pad
    _, box_name = _water_spec(inp.water_model)
    lines = _header(inp, water=True) + [
        f"model = loadpdb {Path(model_pdb).resolve()}",
        f"solvateBox model {box_name} {{ {pad_x:.3f} {pad_y:.3f} {pad_z:.3f} }}",
        "addionsrand model Na+ 0",
        "addionsrand model Cl- 0",
    ]
    if n_ions > 0:
        lines += [f"addionsrand model Na+ {n_ions}", f"addionsrand model Cl- {n_ions}"]
    if save_pdb:
        lines.append(f"savepdb model {save_prefix}.pdb")
    lines += [f"saveamberparm model {save_prefix}.prmtop {save_prefix}.rst7", "quit"]
    return lines


def ion_pairs_for(n_waters: int, ion_conc_m: float) -> int:
    """Number of Na+/Cl- pairs for `ion_conc_m` molar salt in `n_waters` waters
    (55.5 M water), rounded to nearest, at least 1."""
    return max(1, int(round(ion_conc_m / 55.5 * n_waters)))


def solvate(
    inp: LeapInputs,
    model_pdb: Path,
    out_dir: Path,
    pad: Tuple[float, float, float],
    ion_conc_m: float,
    use_hmr: bool,
    script_prefix: str = "solvate",
    label: str = "",
    n_ion_pairs: Optional[int] = None,
) -> Path:
    """Solvate `model_pdb` in a TIP3P box with per-axis clearance `pad` (Å) and
    add Na+/Cl- at `ion_conc_m`. Produces out_dir/solvated.{prmtop,rst7,pdb}.

    Two tleap passes: pass 1 counts waters to size the ion count; pass 2
    solvates + adds ions + saves in a single invocation (so the box metadata
    is preserved). solvated.pdb is regenerated from the rst7 because tleap's
    savepdb writes pre-translation coordinates while saveamberparm writes the
    box-centred ones. With `use_hmr`, hydrogen masses are repartitioned to
    3.024 amu (4 fs timestep).

    Outputs are written under temporary names and renamed into place only
    after HMR, prmtop last, so an existing solvated.prmtop always means
    "solvated and (if requested) repartitioned".

    `n_ion_pairs` fixes the number of Na+/Cl- pairs (on top of the
    neutralizing ions) and skips pass 1 — used to reproduce another box's
    exact ion content.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sol_top = out_dir / "solvated.prmtop"
    sol_rst = out_dir / "solvated.rst7"
    sol_pdb = out_dir / "solvated.pdb"

    if n_ion_pairs is None:
        # Pass 1 — count waters to compute n_ions.
        pre_top = out_dir / "pass1.prmtop"
        run_tleap(
            _solvate_lines(inp, model_pdb, pad, 0, "pass1", save_pdb=False),
            out_dir,
            f"{script_prefix}1.tleap.in",
            pre_top,
        )
        pre = pmd.load_file(str(pre_top))
        n_waters = sum(1 for r in pre.residues if r.name in WATER_RESNAMES)
        n_ions = ion_pairs_for(n_waters, ion_conc_m)
        logger.info(
            f"{label}pass1 waters={n_waters}; adding {n_ions} Na+/Cl- "
            f"(target {ion_conc_m} M)"
        )
    else:
        n_ions = int(n_ion_pairs)

    # Pass 2 — single tleap shot: solvate + ions + save (preserves CRYST1).
    tmp = "solvated_tmp"
    tmp_top, tmp_rst, tmp_pdb = (
        out_dir / f"{tmp}.{e}" for e in ("prmtop", "rst7", "pdb")
    )
    run_tleap(
        _solvate_lines(inp, model_pdb, pad, n_ions, tmp, save_pdb=True),
        out_dir,
        f"{script_prefix}2.tleap.in",
        tmp_top,
    )
    for f in ("pass1.prmtop", "pass1.rst7", "pass1.pdb"):
        (out_dir / f).unlink(missing_ok=True)

    p = pmd.load_file(str(tmp_top), str(tmp_rst))
    p.save(str(tmp_pdb), overwrite=True)

    if use_hmr:
        repartition_hydrogen_mass(tmp_top)
    os.replace(tmp_rst, sol_rst)
    os.replace(tmp_pdb, sol_pdb)
    os.replace(tmp_top, sol_top)
    return sol_top


def repartition_hydrogen_mass(prmtop: Path) -> None:
    """Apply HMR (H mass 3.024 amu) to `prmtop` in place; checks total mass."""
    from parmed.tools import HMassRepartition

    p = pmd.load_file(str(prmtop))
    m_before = sum(a.mass for a in p.atoms)
    HMassRepartition(p, HMR_HYDROGEN_MASS).execute()
    m_after = sum(a.mass for a in p.atoms)
    if abs(m_after - m_before) > 1e-3:
        raise RuntimeError(
            f"HMR did not conserve mass in {prmtop}: Δ={m_after - m_before:+.6f}"
        )
    p.save(str(prmtop), overwrite=True)

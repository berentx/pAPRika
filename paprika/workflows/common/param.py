"""
Stage: host + guest parametrization with FF auto-detection.

  Host: BCD (6-8 glucopyranose monomers) → bundled q4md (GAFF2 types +
        q4md-CD RESP charges). Else → antechamber/GAFF2.
  Guest: resname == 'CHL' → bundled Lipid21. Else → antechamber/GAFF2.

After parametrization, atom names in complex.pdb are matched to the
parametrized mol2s via RDKit MCS (so that tleap can map types/charges
by atom name).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from rdkit import Chem

from .atom_names import match_atom_names

logger = logging.getLogger("param")

# Glucopyranose ring SMARTS used for BCD detection (matches α/β/γ-CD).
GLUCOPYRANOSE = "O1C(O)CCCC1"


# ── FF detection ─────────────────────────────────────────────────────────────


def _load_mol_any(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".sdf":
        return Chem.MolFromMolFile(str(path), removeHs=False)
    if suffix == ".mol2":
        return Chem.MolFromMol2File(str(path), removeHs=False)
    raise ValueError(f"unsupported molecule format: {suffix}")


def detect_host_ff(host_path: Path) -> str:
    """
    Returns one of:
      'q4md'        — BCD (exactly 7 glucopyranose monomers); the bundled
                      q4md mol2 is BCD-specific.
      'fragmenter'  — α/γ-CD (6 or 8 monomers); use CyclodextrinFragmenter
                      for fast per-fragment GAFF2 antechamber.
      'antechamber' — anything else; whole-molecule antechamber.
    """
    mol = _load_mol_any(host_path)
    if mol is None:
        return "antechamber"
    patt = Chem.MolFromSmarts(GLUCOPYRANOSE)
    monomers = mol.GetSubstructMatches(patt)
    n = len(monomers)
    if n == 7:
        logger.info(f"detected β-cyclodextrin (7 monomers) → bundled q4md charges")
        return "q4md"
    if n in (6, 8):
        kind = "α" if n == 6 else "γ"
        logger.info(f"detected {kind}-cyclodextrin ({n} monomers) → fragmenter")
        return "fragmenter"
    return "antechamber"


def detect_guest_ff(guest_resname: str) -> str:
    if guest_resname.upper() == "CHL":
        logger.info("guest resname=CHL → using bundled Lipid21 parameters")
        return "lipid21"
    return "antechamber"


# ── Antechamber wrapper ──────────────────────────────────────────────────────


def _antechamber(
    input_path: Path,
    fmt: str,
    output_dir: Path,
    prefix: str,
    resname: str,
    gaff: str = "gaff2",
    pl: int = -1,
) -> tuple[Path, Path]:
    """Run antechamber + parmchk2; outputs <prefix>.mol2 and <prefix>.frcmod
    in `output_dir`. Returns (mol2, frcmod) paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = output_dir / f"{prefix}.mol2"
    out_frcmod = output_dir / f"{prefix}.frcmod"

    if not out_mol2.exists():
        m = _load_mol_any(input_path)
        charge = Chem.GetFormalCharge(m) if m else 0
        cmd = [
            "antechamber",
            "-fi",
            fmt,
            "-fo",
            "mol2",
            "-i",
            str(input_path.resolve()),
            "-o",
            out_mol2.name,
            "-c",
            "bcc",
            "-s",
            "2",
            "-at",
            gaff,
            "-rn",
            resname,
        ]
        if pl > 0:
            cmd += ["-pl", str(pl)]
        if charge != 0:
            cmd += ["-nc", str(charge)]
        logger.info(f"antechamber: {input_path} → {out_mol2}")
        subprocess.run(cmd, cwd=str(output_dir), check=True)

    if not out_frcmod.exists():
        cmd = [
            "parmchk2",
            "-i",
            out_mol2.name,
            "-f",
            "mol2",
            "-o",
            out_frcmod.name,
            "-s",
            gaff,
        ]
        subprocess.run(cmd, cwd=str(output_dir), check=True)

    return out_mol2, out_frcmod


# ── Parametrize host ─────────────────────────────────────────────────────────


def parametrize_host(cfg, P, host_path: Path, par_dir: Path) -> tuple[Path, Path]:
    """Returns (mol2, frcmod) for the host."""
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "host.mol2"
    out_frcmod = par_dir / "host.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"host params exist: {out_mol2}")
        return out_mol2, out_frcmod

    # Explicit overrides win over auto-detection.
    if cfg.host_mol2 and cfg.host_frcmod:
        logger.info(f"host params: copying override {cfg.host_mol2}")
        shutil.copy(P.root / cfg.host_mol2, out_mol2)
        shutil.copy(P.root / cfg.host_frcmod, out_frcmod)
        return out_mol2, out_frcmod

    ff = detect_host_ff(host_path)
    if ff == "q4md":
        shutil.copy(P.data_dir / "q4md" / "host.q4md_charges.mol2", out_mol2)
        shutil.copy(P.data_dir / "q4md" / "host.frcmod", out_frcmod)
    elif ff == "fragmenter":
        from rdkit.Chem import AllChem as _Chem

        from paprika.build.system.fragmenter import CyclodextrinFragmenter

        mol = _load_mol_any(host_path)
        frag = CyclodextrinFragmenter(mol)
        frag.parametrize(
            output_mol2=str(out_mol2),
            output_frcmod=str(out_frcmod),
            residue_name=cfg.host_resname,
            atom_type=cfg.gaff,
            charge_method="bcc",
            work_dir=str(par_dir),
        )
    else:
        _antechamber(
            host_path,
            host_path.suffix[1:],
            par_dir,
            prefix="host",
            resname=cfg.host_resname,
            gaff=cfg.gaff,
            pl=10,
        )
    logger.info(f"host params written: {out_mol2}")
    return out_mol2, out_frcmod


# ── Parametrize guest ────────────────────────────────────────────────────────


def parametrize_guest(cfg, P, guest_path: Path, par_dir: Path) -> tuple[Path, Path]:
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "guest.mol2"
    out_frcmod = par_dir / "guest.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"guest params exist: {out_mol2}")
        return out_mol2, out_frcmod

    # Explicit overrides win over auto-detection.
    if cfg.guest_mol2 and cfg.guest_frcmod:
        logger.info(f"guest params: copying override {cfg.guest_mol2}")
        shutil.copy(P.root / cfg.guest_mol2, out_mol2)
        shutil.copy(P.root / cfg.guest_frcmod, out_frcmod)
        return out_mol2, out_frcmod

    ff = detect_guest_ff(cfg.guest_resname)
    if ff == "lipid21":
        shutil.copy(P.data_dir / "lipid21" / "chl.lipid21.mol2", out_mol2)
        shutil.copy(P.data_dir / "lipid21" / "chl.frcmod", out_frcmod)
    else:
        _antechamber(
            guest_path,
            guest_path.suffix[1:],
            par_dir,
            prefix="guest",
            resname=cfg.guest_resname,
            gaff=cfg.gaff,
        )
    logger.info(f"guest params written: {out_mol2}")
    return out_mol2, out_frcmod


# ── Top-level orchestrator ───────────────────────────────────────────────────


def stage_param(cfg, P) -> dict:
    """
    Run shared host + guest parametrization (idempotent), then atom-name
    match the complex PDB. Returns {host_mol2, host_frcmod, guest_mol2,
    guest_frcmod, complex_matched_pdb}.

    `cfg` supplies input file names, residue names, the GAFF flavour and the
    optional parameter overrides; `P` supplies the project directories
    (root, data_dir, host/guest par dirs, complex_pdb).
    """
    host_path = (P.root / cfg.host).resolve()
    guest_path = (P.root / cfg.guest).resolve()
    if not host_path.exists():
        raise SystemExit(f"host file not found: {host_path}")
    if not guest_path.exists():
        raise SystemExit(f"guest file not found: {guest_path}")
    if not P.complex_pdb.exists():
        raise SystemExit(f"complex.pdb not found: {P.complex_pdb}")

    host_mol2, host_frcmod = parametrize_host(cfg, P, host_path, P.host_par_dir)
    guest_mol2, guest_frcmod = parametrize_guest(cfg, P, guest_path, P.guest_par_dir)

    matched = P.root / "complex_matched.pdb"
    if not matched.exists():
        match_atom_names(host_mol2, guest_mol2, P.complex_pdb, matched)
    else:
        logger.info(f"using existing matched complex: {matched}")

    return {
        "host_mol2": host_mol2,
        "host_frcmod": host_frcmod,
        "guest_mol2": guest_mol2,
        "guest_frcmod": guest_frcmod,
        "complex_matched": matched,
    }

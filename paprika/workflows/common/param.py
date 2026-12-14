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

from .atom_names import load_molecule, match_atom_names, mol2_net_charge

logger = logging.getLogger("param")

# Glucopyranose ring SMARTS used for BCD detection (matches α/β/γ-CD).
GLUCOPYRANOSE = "O1C(O)CCCC1"


# ── FF detection ─────────────────────────────────────────────────────────────


BUNDLED_Q4MD_MOL2 = (
    Path(__file__).resolve().parents[1]
    / "apr"
    / "data"
    / "q4md"
    / ("host.q4md_charges.mol2")
)


def _heavy_atom_count(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def count_glucopyranose(mol) -> int:
    return len(mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE)))


def detect_host_ff(host_path: Path) -> str:
    """
    Returns one of:
      'q4md'        — β-CD: exactly 7 glucopyranose monomers AND the same
                      heavy-atom count as the bundled q4md mol2 (so e.g. a
                      substituted 7-ring host is not given native β-CD
                      charges).
      'fragmenter'  — any other 6/7/8-monomer cyclodextrin; use
                      CyclodextrinFragmenter for per-fragment antechamber.
      'antechamber' — anything else; whole-molecule antechamber.

    mol2 inputs are read with elements derived from atom names when RDKit
    cannot parse their atom types (GAFF/Amber-typed mol2), so a GAFF-typed
    cyclodextrin is still recognised as one.
    """
    mol = load_molecule(Path(host_path))
    n = count_glucopyranose(mol)
    if n == 7:
        ref = load_molecule(BUNDLED_Q4MD_MOL2)
        n_heavy, n_ref = _heavy_atom_count(mol), _heavy_atom_count(ref)
        if n_heavy == n_ref:
            logger.info("detected β-cyclodextrin (7 monomers) → bundled q4md charges")
            return "q4md"
        logger.info(
            f"7-monomer host with {n_heavy} heavy atoms (bundled β-CD has "
            f"{n_ref}) → fragmenter"
        )
        return "fragmenter"
    if n in (6, 8):
        kind = "α" if n == 6 else "γ"
        logger.info(f"detected {kind}-cyclodextrin ({n} monomers) → fragmenter")
        return "fragmenter"
    return "antechamber"


def net_charge(path: Path) -> int:
    """Net charge of an input molecule: summed partial charges for mol2,
    RDKit formal charge otherwise."""
    path = Path(path)
    if path.suffix.lower() == ".mol2":
        return mol2_net_charge(path)
    return Chem.GetFormalCharge(load_molecule(path))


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
        charge = net_charge(input_path)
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
        shutil.copy(cfg.input_path(cfg.host_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.host_frcmod), out_frcmod)
        return out_mol2, out_frcmod

    ff = detect_host_ff(host_path)
    if ff == "q4md":
        shutil.copy(P.data_dir / "q4md" / "host.q4md_charges.mol2", out_mol2)
        shutil.copy(P.data_dir / "q4md" / "host.frcmod", out_frcmod)
    elif ff == "fragmenter":
        from paprika.build.system.fragmenter import CyclodextrinFragmenter

        mol = load_molecule(host_path)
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
        shutil.copy(cfg.input_path(cfg.guest_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.guest_frcmod), out_frcmod)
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


# ── Parametrize co-solute (optional, e.g. pre-bound guest in 2:1 APR) ────────


def parametrize_cosolute(
    cfg, P, cosolute_path: Path, par_dir: Path
) -> tuple[Path, Path]:
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "cosolute.mol2"
    out_frcmod = par_dir / "cosolute.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"cosolute params exist: {out_mol2}")
        return out_mol2, out_frcmod

    if cfg.cosolute_mol2 and cfg.cosolute_frcmod:
        logger.info(f"cosolute params: copying override {cfg.cosolute_mol2}")
        shutil.copy(cfg.input_path(cfg.cosolute_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.cosolute_frcmod), out_frcmod)
        return out_mol2, out_frcmod

    ff = detect_guest_ff(cfg.cosolute_resname)
    if ff == "lipid21":
        shutil.copy(P.data_dir / "lipid21" / "chl.lipid21.mol2", out_mol2)
        shutil.copy(P.data_dir / "lipid21" / "chl.frcmod", out_frcmod)
    else:
        _antechamber(
            cosolute_path,
            cosolute_path.suffix[1:],
            par_dir,
            prefix="cosolute",
            resname=cfg.cosolute_resname,
            gaff=cfg.gaff,
        )
    logger.info(f"cosolute params written: {out_mol2}")
    return out_mol2, out_frcmod


# ── Top-level orchestrator ───────────────────────────────────────────────────


def stage_param(cfg, P) -> dict:
    """
    Run shared host + guest (+ optional co-solute) parametrization (idempotent),
    then atom-name match the complex PDB. Returns {host_mol2, host_frcmod,
    guest_mol2, guest_frcmod, complex_matched[, cosolute_mol2, cosolute_frcmod]}.

    `cfg` supplies input file names, residue names, the GAFF flavour and the
    optional parameter overrides; `P` supplies the project directories
    (root, data_dir, host/guest/cosolute par dirs, complex_pdb).
    """
    host_path = cfg.input_path(cfg.host)
    guest_path = cfg.input_path(cfg.guest)
    if not host_path.exists():
        raise SystemExit(f"host file not found: {host_path}")
    if not guest_path.exists():
        raise SystemExit(f"guest file not found: {guest_path}")
    if not P.complex_pdb.exists():
        raise SystemExit(f"complex.pdb not found: {P.complex_pdb}")

    host_mol2, host_frcmod = parametrize_host(cfg, P, host_path, P.host_par_dir)
    guest_mol2, guest_frcmod = parametrize_guest(cfg, P, guest_path, P.guest_par_dir)

    extra_templates = {}
    cosolute_out = {}
    if getattr(cfg, "cosolute", None) and getattr(cfg, "cosolute_resname", None):
        cosolute_path = cfg.input_path(cfg.cosolute)
        if not cosolute_path.exists():
            raise SystemExit(f"cosolute file not found: {cosolute_path}")
        cos_dir = getattr(P, "cosolute_par_dir", None) or (P.root / "cosolute")
        cos_mol2, cos_frcmod = parametrize_cosolute(cfg, P, cosolute_path, cos_dir)
        extra_templates[cfg.cosolute_resname] = cos_mol2
        cosolute_out = {"cosolute_mol2": cos_mol2, "cosolute_frcmod": cos_frcmod}

    matched = P.root / "complex_matched.pdb"
    if not matched.exists():
        match_atom_names(
            host_mol2,
            guest_mol2,
            P.complex_pdb,
            matched,
            host_resname=cfg.host_resname,
            guest_resname=cfg.guest_resname,
            extra_templates=extra_templates or None,
        )
    else:
        logger.info(f"using existing matched complex: {matched}")

    return {
        "host_mol2": host_mol2,
        "host_frcmod": host_frcmod,
        "guest_mol2": guest_mol2,
        "guest_frcmod": guest_frcmod,
        **cosolute_out,
        "complex_matched": matched,
    }

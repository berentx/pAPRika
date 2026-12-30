"""`config` subcommand: write a commented config.yml, either the full template
with defaults or one composed from the input molecules.

Host anchors h1/h2/h3 are chosen exactly as the old runtime auto-pick did
(atom index 1 of the glucopyranose SMARTS match in monomers 0, 2 and -2) but
written as atom NAMES. The names must be the ones the pipeline will have after
parametrization, because `param` renames the complex atoms to the names in
the parametrized host mol2 and tleap orders host atoms like that mol2. So the
SMARTS match runs on (a mol2 equivalent to) the mol2 the pipeline will load:

  q4md        → the bundled q4md mol2
  override    → the --host-mol2 file
  fragmenter  → the fragmenter's naming: RDKit order written to SDF, named by
                antechamber (element + counter)
  antechamber → antechamber's naming of the input file (names kept for mol2
                input, element + counter for SDF)

The last two run antechamber with no charge model (seconds), which assigns
the same names as the AM1-BCC run that `init` performs later.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from rdkit import Chem

from ..common.atom_names import load_molecule, mol2_atom_names
from ..common.param import (
    BUNDLED_Q4MD_MOL2,
    GLUCOPYRANOSE,
    net_charge,
    resolve_guest_route,
    resolve_host_route,
)
from .anchors import detect_guest_anchors
from .config import FF_DEFAULTS, Config
from .paths import DATA_DIR

logger = logging.getLogger("config")

TEMPLATE = DATA_DIR / "config_template.yml"
BUNDLED_LIPID21_MOL2 = DATA_DIR / "lipid21" / "chl.lipid21.mol2"
WATER_ION_RESNAMES = {"WAT", "HOH", "TIP3", "Na+", "Cl-", "NA", "CL", "K+"}


def write_template(out: Path, force: bool = False) -> Path:
    _check_overwrite(out, force)
    shutil.copy(TEMPLATE, out)
    return out


def _check_overwrite(out: Path, force: bool) -> None:
    if Path(out).exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to overwrite")


def _antechamber_names_mol2(input_path: Path, work_dir: Path, tag: str) -> Path:
    """mol2 with antechamber's atom names for `input_path` (no charges)."""
    fmt = {"sdf": "sdf", "mol": "mdl", "mol2": "mol2"}[input_path.suffix[1:].lower()]
    out = work_dir / f"{tag}_names.mol2"
    subprocess.run(
        [
            "antechamber",
            "-fi",
            fmt,
            "-i",
            str(input_path.resolve()),
            "-fo",
            "mol2",
            "-o",
            out.name,
            "-at",
            "sybyl",
            "-pf",
            "y",
            "-dr",
            "no",
        ],
        cwd=str(work_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    return out


def pipeline_names_mol2(input_path: Path, route: str, work_dir: Path, tag: str) -> Path:
    """A mol2 whose atom order and names equal those of the parametrized
    mol2 that `init` will produce for this input and FF route."""
    if route == "q4md":
        return BUNDLED_Q4MD_MOL2
    if route == "lipid21":
        return BUNDLED_LIPID21_MOL2
    if route == "fragmenter":
        # CyclodextrinFragmenter writes the RDKit molecule to SDF and names
        # atoms with antechamber (paprika/build/system/fragmenter.py).
        sdf = work_dir / f"{tag}_rdkit.sdf"
        w = Chem.SDWriter(str(sdf))
        w.write(load_molecule(input_path))
        w.close()
        return _antechamber_names_mol2(sdf, work_dir, tag)
    if route == "antechamber":
        return _antechamber_names_mol2(input_path, work_dir, tag)
    if route == "override":
        return input_path
    raise ValueError(route)


def detect_host_anchors(names_mol2: Path) -> tuple[list[str], int]:
    """(h1, h2, h3) atom names and monomer count, from the mol2 the pipeline
    will use: atom index 1 (C1) of the SMARTS match in monomers 0, 2, -2."""
    mol = load_molecule(names_mol2)
    names = mol2_atom_names(names_mol2)
    monomers = mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE))
    if not (6 <= len(monomers) <= 8):
        raise RuntimeError(
            f"{names_mol2}: expected 6–8 glucopyranose monomers, got {len(monomers)}"
        )
    picks = [names[monomers[k][1]] for k in (0, 2, -2)]
    return picks, len(monomers)


def residue_names_from_complex(pdb: Path) -> tuple[str, str]:
    """(host_resname, guest_resname): the two non-water residue names of the
    complex, host = the one with more atoms."""
    counts: dict[str, int] = {}
    for line in Path(pdb).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            rn = line[17:20].strip()
            if rn not in WATER_ION_RESNAMES:
                counts[rn] = counts.get(rn, 0) + 1
    if len(counts) != 2:
        raise RuntimeError(
            f"{pdb}: expected exactly 2 non-water residue names, got {sorted(counts)}"
        )
    host, guest = sorted(counts, key=counts.get, reverse=True)
    return host, guest


def _rel(path: Path, base: Path) -> str:
    return os.path.relpath(Path(path).resolve(), base.resolve())


def _set_key(text: str, key: str, value: str) -> str:
    pat = re.compile(rf"^{re.escape(key)}:[^\n#]*?(\s*#.*)?$", re.M)
    if not pat.search(text):
        raise KeyError(key)
    return pat.sub(lambda m: f"{key}: {value}" + (m.group(1) or ""), text, count=1)


def compose(
    host: Path,
    guest: Path,
    out: Path,
    complex_pdb: Path | None = None,
    host_resname: str | None = None,
    guest_resname: str | None = None,
    host_mol2: Path | None = None,
    host_frcmod: Path | None = None,
    guest_mol2: Path | None = None,
    guest_frcmod: Path | None = None,
    host_ff: str | None = None,
    host_charge: str | None = None,
    guest_ff: str | None = None,
    guest_charge: str | None = None,
    force: bool = False,
) -> dict:
    """Detect settings from the molecules and write `out`. Returns the
    detected values."""
    out = Path(out)
    _check_overwrite(out, force)
    base = out.resolve().parent
    host, guest = Path(host), Path(guest)
    for p in (host, guest, complex_pdb, host_mol2, guest_mol2):
        if p is not None and not Path(p).exists():
            raise FileNotFoundError(p)
    if (host_mol2 is None) != (host_frcmod is None) or (guest_mol2 is None) != (
        guest_frcmod is None
    ):
        raise ValueError("--*-mol2 and --*-frcmod overrides must be given together")

    if complex_pdb is not None and not (host_resname and guest_resname):
        h_rn, g_rn = residue_names_from_complex(complex_pdb)
        host_resname = host_resname or h_rn
        guest_resname = guest_resname or g_rn
    host_resname = host_resname or "MOL"
    guest_resname = guest_resname or "LIG"

    ff = Config(
        host_ff=host_ff or FF_DEFAULTS["host_ff"],
        host_charge=host_charge or FF_DEFAULTS["host_charge"],
        guest_ff=guest_ff or FF_DEFAULTS["guest_ff"],
        guest_charge=guest_charge or FF_DEFAULTS["guest_charge"],
        guest_resname=guest_resname,
        host_mol2=str(host_mol2) if host_mol2 else None,
        host_frcmod=str(host_frcmod) if host_frcmod else None,
        guest_mol2=str(guest_mol2) if guest_mol2 else None,
        guest_frcmod=str(guest_frcmod) if guest_frcmod else None,
    )
    errs = ff._ff_errors()
    if errs:
        raise ValueError("; ".join(errs))
    host_route, host_q = resolve_host_route(ff, host)
    guest_route, guest_q = resolve_guest_route(ff)
    # OpenFF hosts/guests keep the fragmenter / antechamber atom names
    if host_route == "openff":
        from ..common.atom_names import load_molecule
        from ..common.param import count_glucopyranose

        h_names_route = (
            "fragmenter"
            if count_glucopyranose(load_molecule(host)) in (6, 7, 8)
            else "antechamber"
        )
    else:
        h_names_route = host_route
    names_route = "antechamber" if guest_route == "openff" else guest_route

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        h_names = pipeline_names_mol2(host_mol2 or host, h_names_route, tmp, "host")
        (h1, h2, h3), n_mono = detect_host_anchors(h_names)
        g_names = pipeline_names_mol2(guest_mol2 or guest, names_route, tmp, "guest")
        g1, g2 = detect_guest_anchors(g_names)

    det = {
        "host_route": host_route,
        "guest_route": guest_route,
        "n_monomers": n_mono,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "g1": g1,
        "g2": g2,
        "host_resname": host_resname,
        "guest_resname": guest_resname,
        "host_charge": net_charge(host_mol2 or host),
        "guest_charge": net_charge(guest_mol2 or guest),
    }

    text = TEMPLATE.read_text()
    values = {
        "host": _rel(host, base),
        "guest": _rel(guest, base),
        "host_resname": host_resname,
        "guest_resname": guest_resname,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "g1": g1,
        "g2": g2,
    }
    for k, v in (
        ("host_ff", host_ff),
        ("host_charge", host_charge),
        ("guest_ff", guest_ff),
        ("guest_charge", guest_charge),
    ):
        if v is not None:
            values[k] = v
    if complex_pdb is not None:
        values["complex"] = _rel(complex_pdb, base)
    for k, p in (
        ("host_mol2", host_mol2),
        ("host_frcmod", host_frcmod),
        ("guest_mol2", guest_mol2),
        ("guest_frcmod", guest_frcmod),
    ):
        if p is not None:
            values[k] = _rel(p, base)
    for k, v in values.items():
        text = _set_key(text, k, v)
    header = (
        "# Composed by `config --host ... --guest ...`. Detected:\n"
        f"#   host FF route: {host_route} [{host_q or 'from files'}] "
        f"({n_mono} glucopyranose monomers), net charge {det['host_charge']:+d}\n"
        f"#   guest FF route: {guest_route} [{guest_q or 'from files'}], "
        f"net charge {det['guest_charge']:+d}\n"
        f"#   host anchors h1/h2/h3 = {h1}/{h2}/{h3} (C1 of monomers 0, 2, -2)\n"
        f"#   guest anchors g1/g2 = {g1}/{g2}\n#\n"
    )
    out.write_text(header + text)
    return det

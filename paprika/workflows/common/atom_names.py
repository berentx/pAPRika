"""
Atom-name utilities shared by the workflows: mol2 parsing and MCS-based
renaming of complex PDB atoms to match parametrized mol2 templates.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdFMCS import BondCompare, FindMCS

logger = logging.getLogger("atom_names")


# ── mol2 parsing ─────────────────────────────────────────────────────────────


def element_from_name(name: str) -> str:
    """Element symbol guessed from a mol2 atom name (e.g. 'C12' → 'C')."""
    return re.sub(r"\d+", "", name) or "X"


def mol2_atoms(mol2_path: Path) -> list[tuple[str, float, float, float]]:
    """(name, x, y, z) for every record of the @<TRIPOS>ATOM section."""
    atoms, in_atom = [], False
    for line in Path(mol2_path).read_text().splitlines():
        if line.startswith("@"):
            in_atom = line.startswith("@<TRIPOS>ATOM")
            continue
        if in_atom:
            parts = line.split()
            if len(parts) >= 6:
                atoms.append(
                    (parts[1], float(parts[2]), float(parts[3]), float(parts[4]))
                )
    return atoms


def mol2_atom_names(mol2_path: Path) -> list[str]:
    return [a[0] for a in mol2_atoms(mol2_path)]


def mol2_block_with_elements(mol2_path: Path) -> str:
    """Read a mol2 file, replacing the GAFF/Lipid21 atom-type column with a
    bare element symbol so RDKit can parse it. Field-based (whitespace) parse
    + re-format — column-based slicing breaks on parmed's variable-width
    output."""
    out, in_atom = [], False
    for line in Path(mol2_path).read_text().splitlines(keepends=True):
        if in_atom and line.startswith("@"):
            in_atom = False
        if in_atom:
            parts = line.rstrip().split()
            if len(parts) >= 6:
                aid, name, x, y, z = parts[:5]
                # field 5 (idx) = atom type; everything after stays as-is.
                tail = parts[6:]
                element = element_from_name(name)
                line = (
                    f"{int(aid):>7} {name:<8} "
                    f"{float(x):>10.4f} {float(y):>10.4f} {float(z):>10.4f} "
                    f"{element:<10}" + (" " + " ".join(tail) if tail else "") + "\n"
                )
        out.append(line)
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom = True
    return "".join(out)


def mol_from_mol2(mol2_path: Path, sanitize: bool = True) -> Chem.Mol:
    """RDKit molecule from a (GAFF/Lipid21/q4md-typed) mol2 file; raises if
    RDKit cannot parse it."""
    mol = Chem.MolFromMol2Block(
        mol2_block_with_elements(mol2_path), removeHs=False, sanitize=sanitize
    )
    if mol is None:
        raise RuntimeError(f"rdkit failed to parse {mol2_path}")
    return mol


# ── Atom-name matching (MCS-based) ───────────────────────────────────────────


def match_atom_names(
    host_mol2: Path, guest_mol2: Path, complex_pdb: Path, out_pdb: Path
) -> None:
    """Rename atoms in complex_pdb so host atoms match host_mol2's names and
    guest atoms match guest_mol2's names. Uses RDKit MCS — works regardless
    of input atom-name conventions."""
    host_m = Chem.MolFromMol2Block(mol2_block_with_elements(host_mol2), removeHs=False)
    guest_m = Chem.MolFromMol2Block(
        mol2_block_with_elements(guest_mol2), removeHs=False
    )
    complex_m = Chem.MolFromPDBFile(str(complex_pdb), removeHs=False)
    if any(m is None for m in (host_m, guest_m, complex_m)):
        raise RuntimeError("RDKit failed to parse one of host/guest/complex")

    frags = Chem.GetMolFrags(complex_m, asMols=True)
    host_names_ref = mol2_atom_names(host_mol2)
    guest_names_ref = mol2_atom_names(guest_mol2)

    for frag in frags:
        host_mcs = FindMCS(
            [host_m, frag],
            completeRingsOnly=True,
            bondCompare=BondCompare.CompareAny,
            timeout=2,
        )
        guest_mcs = FindMCS([guest_m, frag], timeout=2)

        host_match = host_m.GetSubstructMatch(host_mcs.queryMol)
        guest_match = guest_m.GetSubstructMatch(guest_mcs.queryMol)

        is_host = len(host_match) > len(guest_match)
        ref_m, ref_names, mcs = (
            (host_m, host_names_ref, host_mcs)
            if is_host
            else (guest_m, guest_names_ref, guest_mcs)
        )
        ref_match = host_match if is_host else guest_match
        frag_match = frag.GetSubstructMatch(mcs.queryMol)

        if len(frag_match) < frag.GetNumAtoms():
            logger.warning(
                f"fragment partially matched ({len(frag_match)}/"
                f"{frag.GetNumAtoms()}); expanding MCS w/ any-bond"
            )
            mcs2 = FindMCS([ref_m, frag], bondCompare=BondCompare.CompareAny, timeout=2)
            ref_match = ref_m.GetSubstructMatch(mcs2.queryMol)
            frag_match = frag.GetSubstructMatch(mcs2.queryMol)

        for ref_idx, frag_idx in zip(ref_match, frag_match):
            name = ref_names[ref_idx]
            atom = frag.GetAtomWithIdx(frag_idx)
            atom.GetPDBResidueInfo().SetName("{:>4}".format("{:<3}".format(name)))

    merged = frags[0]
    for f in frags[1:]:
        merged = Chem.CombineMols(merged, f)
    Chem.MolToPDBFile(merged, str(out_pdb), flavor=4)
    logger.info(f"atom-name-matched complex → {out_pdb}")

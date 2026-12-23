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


_TWO_LETTER = ("Cl", "Br")


def element_from_name(name: str, atom_type: str | None = None) -> str:
    """Element symbol guessed from a mol2 atom name (e.g. 'C12' → 'C').

    Only the leading letters are used: the element is the first letter,
    except chlorine/bromine, recognised when the name starts with Cl/Br and
    the atom type (if given) agrees (GAFF 'cl'/'br', Amber 'Cl'/'Br'). This
    keeps names like 'HO' (hydroxyl H in Lipid21) or 'CL1' typed 'c3' from
    being read as holmium / chlorine.
    """
    letters = re.match(r"[A-Za-z]*", name).group(0)
    if not letters:
        return "X"
    for two in _TWO_LETTER:
        if letters[:2].lower() == two.lower():
            if atom_type is None or atom_type.lower().startswith(two.lower()):
                return two
    return letters[0].upper()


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
                element = element_from_name(name, parts[5])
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


_TRIPOS_TYPE = re.compile(r"^[A-Z][a-z]?(\.[A-Za-z0-9]+)?$")


def _mol2_types(mol2_path: Path) -> list[str]:
    types, in_atom = [], False
    for line in Path(mol2_path).read_text().splitlines():
        if line.startswith("@"):
            in_atom = line.startswith("@<TRIPOS>ATOM")
            continue
        parts = line.split()
        if in_atom and len(parts) >= 6:
            types.append(parts[5])
    return types


def _has_tripos_types(mol2_path: Path) -> bool:
    """True if every atom type looks like a Tripos/SYBYL type (C.3, O.co2,
    H, Cl...) that RDKit's mol2 reader understands; False for GAFF/Amber
    types (c3, hc, CT, Cg, ...)."""
    types = _mol2_types(mol2_path)
    return (
        bool(types)
        and all(_TRIPOS_TYPE.match(t) for t in types)
        and any("." in t for t in types)
    )


def mol2_net_charge(mol2_path: Path) -> int:
    """Net charge of a mol2 file: the rounded sum of its partial charges."""
    total, in_atom = 0.0, False
    for line in Path(mol2_path).read_text().splitlines():
        if line.startswith("@"):
            in_atom = line.startswith("@<TRIPOS>ATOM")
            continue
        parts = line.split()
        if in_atom and len(parts) >= 9:
            total += float(parts[8])
    return int(round(total))


def load_molecule(path: Path) -> Chem.Mol:
    """RDKit molecule (with Hs) from .sdf/.mol or .mol2. A mol2 that RDKit
    cannot read natively (GAFF / Amber atom types) is parsed with elements
    derived from atom names. Raises if the file cannot be parsed."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".sdf", ".mol"):
        mol = Chem.MolFromMolFile(str(path), removeHs=False)
    elif suffix == ".mol2":
        mol = None
        if _has_tripos_types(path):
            mol = Chem.MolFromMol2File(str(path), removeHs=False)
        if mol is None:
            try:
                mol = mol_from_mol2(path, sanitize=True)
            except RuntimeError:
                mol = None
        if mol is None:
            mol = mol_from_mol2(path, sanitize=False)
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
    else:
        raise ValueError(f"unsupported molecule format: {suffix}")
    if mol is None:
        raise RuntimeError(f"rdkit failed to parse {path}")
    return mol


# ── Atom-name matching (MCS-based) ───────────────────────────────────────────


def match_atom_names(
    host_mol2: Path,
    guest_mol2: Path,
    complex_pdb: Path,
    out_pdb: Path,
    *,
    host_resname: str | None = None,
    guest_resname: str | None = None,
    extra_templates: dict[str, Path] | None = None,
) -> None:
    """Rename atoms in complex_pdb so each molecule's atoms match its
    parametrized mol2 template's names. Uses RDKit MCS — works regardless
    of input atom-name conventions.

    When `host_resname` / `guest_resname` / `extra_templates` are supplied and
    a fragment's PDB residue name matches one of them, that exact template is
    used directly (required for 3-molecule complexes or identical host/guest
    molecules such as 2:1 cyclodextrin systems)."""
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

    by_resname: dict[str, tuple[Chem.Mol, list[str], bool]] = {}
    if host_resname:
        by_resname[host_resname] = (host_m, host_names_ref, True)
    if guest_resname:
        by_resname[guest_resname] = (guest_m, guest_names_ref, False)
    for rn, m2 in (extra_templates or {}).items():
        em = Chem.MolFromMol2Block(mol2_block_with_elements(m2), removeHs=False)
        if em is None:
            raise RuntimeError(f"RDKit failed to parse template {m2} for {rn!r}")
        by_resname[rn] = (em, mol2_atom_names(m2), False)

    for frag in frags:
        info0 = frag.GetAtomWithIdx(0).GetPDBResidueInfo()
        frag_rn = info0.GetResidueName().strip() if info0 is not None else ""
        if frag_rn and frag_rn in by_resname:
            ref_m, ref_names, use_ring_mcs = by_resname[frag_rn]
            if use_ring_mcs or frag.GetNumAtoms() >= 100:
                mcs = FindMCS(
                    [ref_m, frag],
                    completeRingsOnly=True,
                    bondCompare=BondCompare.CompareAny,
                    timeout=2,
                )
            else:
                mcs = FindMCS([ref_m, frag], timeout=2)
            ref_match = ref_m.GetSubstructMatch(mcs.queryMol)
            frag_match = frag.GetSubstructMatch(mcs.queryMol)
        else:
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

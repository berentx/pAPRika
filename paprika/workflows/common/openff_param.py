"""
OpenFF (SMIRNOFF) small-molecule parameters as a self-contained tleap template.

The guest is parametrized with an OpenFF force field (default Sage
``openff-2.2.1.offxml``) through openff-interchange, exported to an Amber
prmtop, and then rewritten as

  guest.mol2        new 2-character atom types shared by atoms only where
                    every bond, angle, torsion, improper and LJ term keyed by
                    them still maps exactly to the OpenFF parameters (no
                    wildcard or GAFF/Lipid21 lookup),
  guest.frcmod      MASS / BOND / ANGLE / DIHE (+ SCEE/SCNB) / IMPROPER /
                    NONBON for those types,
  leap_lines.json   the `addAtomTypes` lines tleap needs before loading them,

so the guest drops into the usual tleap build (solvation, dummies, per-window
boxes) next to a GAFF2 / q4md-CD host and any water model. Charges are the
NAGL GNN AM1-BCC-ELF10 model (``elf10``) or caller-supplied (e.g. RESP).

Each type starts with its element's letter (tleap derives the element, and
so BONDS_INC_HYDROGEN and GB radii, from it) and differs, ignoring case,
from every type of GAFF/GAFF2, Lipid21, parm99/parm10, glycam04 and the
water/ion frcmods. SMIRNOFF "trefoil" impropers (three permutations around
a centre) become one Amber improper with the summed force constant — exact
for a planar centre; a non-planar centre (e.g. a pyramidal sulfonamide NH2)
is only approximated and reported in the returned ``warnings``.

openff-toolkit / openff-interchange / openff-nagl are imported lazily. When
they are not importable in this interpreter, the Interchange step runs this
file as a script under ``$PAPRIKA_OPENFF_PYTHON`` (an interpreter of an
environment that has them); the script part needs only the standard library
plus OpenFF, never paprika.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_FORCEFIELD = "openff-2.2.1.offxml"
NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
OPENFF_PYTHON_ENV = "PAPRIKA_OPENFF_PYTHON"

logger = logging.getLogger("openff_param")


class OpenFFError(RuntimeError):
    """OpenFF parametrization is unavailable or failed."""


# ── Interchange step (stdlib + OpenFF only; runnable as a script) ────────────


def run_interchange(sdf, out_dir, forcefield=DEFAULT_FORCEFIELD, charges=None):
    """Parametrize the single molecule in `sdf` (atom order kept) with
    `forcefield`; write interchange.{prmtop,inpcrd} and interchange.json
    (charges, vacuum single-point energy in kcal/mol) into `out_dir`.

    `charges`: None → use the force field's native NAGLCharges handler when
    present (Sage 2.3+ / Rosemary 3.0+), else NAGL GNN AM1-BCC-ELF10
    (``NAGL_MODEL``, Sage 2.2.1); else a list of partial charges (e) in the
    SDF's atom order."""
    import numpy as np
    import openmm
    import openmm.unit as omm_unit
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule
    from openff.units import unit

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mol = Molecule.from_file(str(sdf), allow_undefined_stereo=True)
    ff = ForceField(forcefield)
    if charges is not None:
        q = np.asarray(charges, dtype=float)
        if q.shape != (mol.n_atoms,):
            raise ValueError(f"{len(q)} charges for {mol.n_atoms} atoms")
        mol.partial_charges = q * unit.elementary_charge
        ic = Interchange.from_smirnoff(ff, [mol], charge_from_molecules=[mol])
        charge_model = "user"
    elif "NAGLCharges" in ff.registered_parameter_handlers:
        ic = Interchange.from_smirnoff(ff, [mol])
        nh = ff.get_parameter_handler("NAGLCharges")
        charge_model = str(getattr(nh, "model_file", "NAGLCharges"))
    else:
        mol.assign_partial_charges(NAGL_MODEL)
        ic = Interchange.from_smirnoff(ff, [mol], charge_from_molecules=[mol])
        charge_model = NAGL_MODEL
    ic.to_prmtop(str(out_dir / "interchange.prmtop"))
    ic.to_inpcrd(str(out_dir / "interchange.inpcrd"))
    system = ic.to_openmm(combine_nonbonded_forces=True)
    ctx = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(ic.positions.to_openmm())
    energy = ctx.getState(getEnergy=True).getPotentialEnergy()
    nb = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    out_charges = [
        float(nb.getParticleParameters(i)[0].value_in_unit(omm_unit.elementary_charge))
        for i in range(mol.n_atoms)
    ]
    meta = {
        "forcefield": forcefield,
        "charge_model": charge_model,
        "charges": out_charges,
        "energy_kcal": energy.value_in_unit(omm_unit.kilocalories_per_mole),
    }
    (out_dir / "interchange.json").write_text(json.dumps(meta, indent=2))
    return meta


def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="OpenFF Interchange → Amber prmtop")
    p.add_argument("sdf")
    p.add_argument("out_dir")
    p.add_argument("--forcefield", default=DEFAULT_FORCEFIELD)
    p.add_argument("--charges-json", help="JSON list of partial charges (e)")
    a = p.parse_args(argv)
    charges = json.loads(Path(a.charges_json).read_text()) if a.charges_json else None
    run_interchange(a.sdf, a.out_dir, a.forcefield, charges)


# ── In-process / subprocess dispatch ─────────────────────────────────────────


def _openff_importable() -> bool:
    try:
        import openff.interchange  # noqa: F401
        import openff.nagl  # noqa: F401
        import openff.toolkit  # noqa: F401
    except ImportError:
        return False
    return True


def openff_backend_error(forcefield: str | None = None) -> str | None:
    """None if OpenFF parametrization (and optional `forcefield` .offxml) can
    run here, else the reason."""
    if _openff_importable():
        if forcefield:
            try:
                from openff.toolkit import ForceField

                ForceField(forcefield)
            except Exception as e:
                return f"force field {forcefield!r} could not be loaded: {e}"
        return None
    py = os.environ.get(OPENFF_PYTHON_ENV)
    if not py:
        return (
            "openff-toolkit, openff-interchange and openff-nagl are not "
            "importable; install them (conda install -c conda-forge "
            "openff-toolkit openff-interchange openff-nagl) or set "
            f"${OPENFF_PYTHON_ENV} to the python of an environment that has them"
        )
    snippet = "import openff.interchange, openff.nagl, openff.toolkit"
    if forcefield:
        snippet += f"; openff.toolkit.ForceField({forcefield!r})"
    probe = subprocess.run([py, "-I", "-c", snippet], capture_output=True, text=True)
    if probe.returncode != 0:
        what = f"load {forcefield!r}" if forcefield else "import OpenFF"
        return f"${OPENFF_PYTHON_ENV}={py} cannot {what}: {probe.stderr[-500:]}"
    return None


def interchange_prmtop(sdf, out_dir, forcefield=DEFAULT_FORCEFIELD, charges=None):
    """`run_interchange` in this interpreter if OpenFF is importable, else
    under $PAPRIKA_OPENFF_PYTHON. Returns the interchange.json metadata."""
    out_dir = Path(out_dir)
    if _openff_importable():
        return run_interchange(sdf, out_dir, forcefield, charges)
    reason = openff_backend_error()
    if reason:
        raise OpenFFError(reason)
    cmd = [
        os.environ[OPENFF_PYTHON_ENV],
        "-I",
        str(Path(__file__).resolve()),
        str(Path(sdf).resolve()),
        str(out_dir.resolve()),
        "--forcefield",
        forcefield,
    ]
    if charges is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cj = out_dir / "charges.json"
        cj.write_text(json.dumps([float(x) for x in charges]))
        cmd += ["--charges-json", str(cj.resolve())]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise OpenFFError(f"OpenFF Interchange failed:\n{res.stderr[-3000:]}")
    return json.loads((out_dir / "interchange.json").read_text())


# ── prmtop → tleap template ──────────────────────────────────────────────────

ELEMENTS = {
    1: "H",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}
TYPE_SUFFIXES = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Parameter sets whose atom types the generated types must not shadow:
# GAFF/GAFF2, Lipid21, Amber protein/nucleic parm*, water and ion frcmods
# (AmberTools dat/leap/parm) and the bundled glycam04.dat (q4md-CD hosts).
_PARM_FILES = ("gaff.dat", "gaff2.dat", "lipid21.dat", "parm99.dat", "parm10.dat")
_PARM_GLOBS = ("frcmod.ions*", "frcmod.tip*", "frcmod.opc*", "frcmod.spce")
# Also reserve 2-character chemical element symbols so tleap never maps a
# synthesized atom type (e.g. 'Cl' for a carbon atom) to the wrong built-in
# ATOMIC_NUMBER in prmtop.
_ELEMENT_SYMBOLS_2CHAR = {
    "Ba",
    "Be",
    "Bh",
    "Bi",
    "Bk",
    "Br",
    "Ca",
    "Cd",
    "Ce",
    "Cf",
    "Cl",
    "Cm",
    "Cn",
    "Co",
    "Cr",
    "Cs",
    "Cu",
    "Fe",
    "Fl",
    "Fm",
    "Fr",
    "He",
    "Hf",
    "Hg",
    "Ho",
    "Hs",
    "In",
    "Ir",
    "Na",
    "Nb",
    "Nd",
    "Ne",
    "Nh",
    "Ni",
    "No",
    "Np",
    "Og",
    "Os",
    "Pa",
    "Pb",
    "Pd",
    "Pm",
    "Po",
    "Pr",
    "Pt",
    "Pu",
    "Sb",
    "Sc",
    "Se",
    "Sg",
    "Si",
    "Sm",
    "Sn",
    "Sr",
}
_STATIC_RESERVED = {
    "OW",
    "HW",
    "EP",
    "Na+",
    "Cl-",
    "K+",
    "Li+",
    # Amber ion/special types whose atomic mass differs from their first letter
    # (e.g. C0=Ca2+, H3=F-, NH=NH4+, IB/IM/IP=ions).
    "C0",
    "H3",
    "NH",
    "IB",
    "IM",
    "IP",
} | _ELEMENT_SYMBOLS_2CHAR
GLYCAM04_DAT = (
    Path(__file__).resolve().parents[1] / "apr" / "data" / "q4md" / "glycam04.dat"
)


def mol2_atom_types(mol2_path: Path) -> set[str]:
    """Return the set of atom-type strings (column 6) in a TRIPOS mol2 file."""
    out: set[str] = set()
    in_atoms = False
    for ln in Path(mol2_path).read_text(errors="replace").splitlines():
        s = ln.strip()
        if s.startswith("@<TRIPOS>"):
            in_atoms = s == "@<TRIPOS>ATOM"
            continue
        if in_atoms and s:
            parts = s.split()
            if len(parts) >= 6:
                out.add(parts[5])
    return out


def _amber_parm_dir():
    cands = []
    if os.environ.get("AMBERHOME"):
        cands.append(Path(os.environ["AMBERHOME"]) / "dat" / "leap" / "parm")
    tleap = shutil.which("tleap")
    if tleap:
        cands.append(Path(tleap).resolve().parents[1] / "dat" / "leap" / "parm")
    return next((c for c in cands if c.is_dir()), None)


_FIRST_LETTER_STD_MASS = {
    "c": 12.01,
    "h": 1.008,
    "n": 14.01,
    "o": 16.00,
    "s": 32.06,
    "p": 30.97,
    "f": 19.00,
    "b": 10.81,
    "i": 126.90,
}


def _mass_types(path: Path) -> dict[str, set[float]]:
    """Map exact-case atom types in the MASS block of a parm .dat or frcmod
    file to their declared atomic masses."""
    lines = Path(path).read_text(errors="replace").splitlines()
    if path.suffix == ".dat":
        start = 1
    else:
        idx = [i for i, ln in enumerate(lines) if ln.strip().upper().startswith("MASS")]
        if not idx:
            return {}
        start = idx[0] + 1
    out: dict[str, set[float]] = {}
    for ln in lines[start:]:
        if not ln.strip():
            break
        t = ln[:2].strip()
        if not t:
            continue
        parts = ln.split()
        masses = out.setdefault(t, set())
        if len(parts) >= 2:
            try:
                masses.add(float(parts[1]))
            except ValueError:
                pass
    return out


def _amber_reserved_info() -> tuple[set[str], set[str]]:
    """Return ``(exact_types, ci_element_mismatch)`` across bundled + AmberTools
    parameter files.

    ``exact_types`` holds every exact-case atom type (case-sensitive in tleap's
    MASS/BOND/ANGLE/DIHE/NONBON tables). ``ci_element_mismatch`` holds
    lowercased types whose element differs from their first letter (or static
    2-letter element/water/ion symbols), which must be blocked case-insensitively
    because tleap's ``addAtomTypes`` element table is case-insensitive.
    """
    exact = set(_STATIC_RESERVED)
    ci_mismatch = {t.lower() for t in _STATIC_RESERVED}
    files = [GLYCAM04_DAT]
    pdir = _amber_parm_dir()
    if pdir is not None:
        files += [pdir / f for f in _PARM_FILES]
        for g in _PARM_GLOBS:
            files += sorted(pdir.glob(g))
    for f in files:
        if not Path(f).is_file():
            continue
        for t, masses in _mass_types(Path(f)).items():
            exact.add(t)
            std = _FIRST_LETTER_STD_MASS.get(t[0].lower())
            if std is None or any(abs(m - std) > 2.0 for m in masses):
                ci_mismatch.add(t.lower())
    return exact, ci_mismatch


def reserved_types() -> set:
    """Atom types already defined by the parameter sets a build may load."""
    return _amber_reserved_info()[0]


def allocate_types(elements, reserved=None, extra_reserved=None) -> list:
    """One new 2-character atom type per entry of `elements` (symbols).

    tleap's mol2 reader derives an atom's element — and from it the
    BONDS_INC_HYDROGEN list (SHAKE/HBonds, HMR) and GB radii — from the
    FIRST LETTER of its type, so every type starts with its element's
    letter. tleap matches parameters case-sensitively (MASS/BOND/ANGLE/DIHE/
    NONBON) but looks elements up case-insensitively via ``addAtomTypes``.

    When ``reserved`` is given explicitly, it is treated as case-insensitively
    blocked (preserving strict caller-supplied exclusions). When ``reserved``
    is None (default), Amber parameter types are checked exact-case while
    cross-element Amber types, 2-letter chemical element symbols, and
    ``extra_reserved`` (e.g. a host's custom OpenFF types) are blocked
    case-insensitively, giving 20+ disjoint case-insensitive slots per element
    even alongside GAFF2 + Lipid21 + GLYCAM04 + parm99."""
    extra_l = {t.lower() for t in (extra_reserved or ())}
    if reserved is not None:
        reserved_l = {t.lower() for t in reserved} | extra_l
        taken: dict = {}  # lowercase → element
        out = []
        for el in elements:
            letter = el[0]
            for t in (
                c + x for c in (letter.lower(), letter.upper()) for x in TYPE_SUFFIXES
            ):
                tl = t.lower()
                if tl in reserved_l or taken.get(tl, el) != el or t in out:
                    continue
                taken[tl] = el
                out.append(t)
                break
            else:
                raise OpenFFError(
                    f"no free 2-character atom type left for element {el} "
                    f"({sum(1 for e in elements if e == el)} needed)"
                )
        return out

    amber_exact, amber_ci_mismatch = _amber_reserved_info()
    amber_l = {t.lower() for t in amber_exact}
    taken: dict = {}  # lowercase → element
    out = []
    for el in elements:
        letter = el[0]
        all_cands = [
            c + x for c in (letter.lower(), letter.upper()) for x in TYPE_SUFFIXES
        ]
        # Tier 1: unused even ignoring case in Amber and not yet used here.
        # Tier 2 (1-letter elements only): exact-case unused in Amber, same-
        #   element safe (e.g. `cb`/`C1` alongside Amber's `CB`/`c1`), and
        #   distinct lowercase key.
        # Tier 3: allow another casing of a lowercase key already assigned to
        #   the same element in this molecule.
        is_single = len(el) == 1
        tiers = [
            lambda t, tl: (
                t not in amber_exact
                and tl not in amber_l
                and tl not in extra_l
                and tl not in taken
            ),
            *(
                [
                    lambda t, tl: (
                        t not in amber_exact
                        and tl not in amber_ci_mismatch
                        and tl not in extra_l
                        and tl not in taken
                    )
                ]
                if is_single
                else []
            ),
            lambda t, tl, _el=el, _single=is_single: (
                t not in amber_exact
                and tl not in (amber_ci_mismatch if _single else amber_l)
                and tl not in extra_l
                and taken.get(tl, _el) == _el
                and t not in out
            ),
        ]
        chosen = None
        for ok in tiers:
            for t in all_cands:
                tl = t.lower()
                if ok(t, tl):
                    chosen = t
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise OpenFFError(
                f"no free 2-character atom type left for element {el} "
                f"({sum(1 for e in elements if e == el)} needed)"
            )
        taken[chosen.lower()] = el
        out.append(chosen)
    return out


def _hybridization(atom) -> str:
    """Nominal hybridization for addAtomTypes (informational for tleap)."""
    n, z = len(atom.bond_partners), atom.atomic_number
    if z == 6:
        return {4: "sp3", 3: "sp2"}.get(n, "sp")
    if z == 7:
        return "sp2" if n == 2 else "sp3"
    return "sp3"


def _bond_orders(rdmol) -> dict:
    """{(i, j): mol2 bond type} from an RDKit molecule (i < j).

    Writes explicit kekulized bond orders (``"1"``/``"2"``/``"3"``) rather than
    ``"ar"`` so RDKit's mol2 reader (used by ``match_atom_names``) can parse
    charged heteroaromatics (e.g. imidazolium/pyridinium rings) whose formal
    charges are not represented in TRIPOS mol2.
    """
    out = {}
    if rdmol is None:
        return out
    from rdkit import Chem

    m = Chem.Mol(rdmol)
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        m = rdmol
    for b in m.GetBonds():
        i, j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        if b.GetIsAromatic():
            out[(i, j)] = "ar"
        else:
            out[(i, j)] = str(int(b.GetBondTypeAsDouble()))
    return out


def _center(atoms):
    """The atom bonded to the other three, or None (a proper torsion)."""
    for c in atoms:
        if all(o in c.bond_partners for o in atoms if o is not c):
            return c
    return None


def _is_chain(atoms) -> bool:
    return all(atoms[i + 1] in atoms[i].bond_partners for i in range(3))


def _collect_terms(s):
    """Bonded terms of a parmed Structure keyed by atom indices:
    propers {(i,j,k,l) canonical: [terms]} — including zero-term entries for
    bonded torsions without parameters — and impropers {center: [terms]}.
    A dihedral whose atoms do not form a bonded chain is an improper even if
    the prmtop did not flag it (Amber cannot flag an improper whose 3rd/4th
    atom is atom 0)."""
    propers, impropers = {}, {}
    for d in s.dihedrals:
        q = (d.atom1, d.atom2, d.atom3, d.atom4)
        if d.improper or not _is_chain(q):
            c = _center(q)
            if c is None:
                raise OpenFFError(
                    f"dihedral {[a.idx for a in q]} is neither proper nor improper"
                )
            impropers.setdefault(c.idx, []).append(d)
            continue
        k = tuple(a.idx for a in q)
        propers.setdefault(min(k, k[::-1]), []).append(d.type)
    for b in s.bonds:
        for a in b.atom1.bond_partners:
            for z in b.atom2.bond_partners:
                if a is b.atom2 or z is b.atom1 or a is z:
                    continue
                k = (a.idx, b.atom1.idx, b.atom2.idx, z.idx)
                propers.setdefault(min(k, k[::-1]), [])
    return propers, impropers


def _proper_terms(types) -> tuple:
    uniq = {}
    for t in types:  # one Fourier term per periodicity/phase
        uniq.setdefault(
            (abs(float(t.per)), round(float(t.phase), 4)),
            (
                round(float(t.phi_k), 6),
                round(float(t.scee), 4),
                round(float(t.scnb), 4),
            ),
        )
    return tuple(sorted((p, ph, *rest) for (p, ph), rest in uniq.items()))


def _improper_term(s, center, terms) -> tuple:
    outer = sorted(
        {a.idx for d in terms for a in (d.atom1, d.atom2, d.atom3, d.atom4)} - {center}
    )
    t0 = terms[0].type
    k_sum = round(sum(float(d.type.phi_k) for d in terms), 6)
    return outer, (k_sum, round(float(t0.phase), 4), abs(float(t0.per)))


def _type_conflicts(s, cls, propers, impropers) -> set:
    """Atoms whose parameters would be ambiguous if atoms with equal `cls`
    shared one atom type: some type-keyed term (nonbonded, bond, angle,
    torsion — including "no torsion" — or improper, including "no improper"
    at any 3-connected centre, which tleap would otherwise pick up from the
    frcmod) would map to two parameter sets."""
    seen, bad = {}, set()

    def canon(key):
        return min(key, key[::-1])

    def check(key, value, atoms):
        prev = seen.setdefault(key, (value, atoms))
        if prev[0] != value:
            bad.update(atoms)
            bad.update(prev[1])

    for a in s.atoms:
        check(
            ("nb", cls[a.idx]),
            (round(a.mass, 4), round(a.rmin, 6), round(a.epsilon, 6)),
            (a.idx,),
        )
    for b in s.bonds:
        ij = (b.atom1.idx, b.atom2.idx)
        check(
            ("b",) + tuple(sorted(cls[i] for i in ij)),
            (round(b.type.k, 6), round(b.type.req, 6)),
            ij,
        )
    for t in s.angles:
        ijk = (t.atom1.idx, t.atom2.idx, t.atom3.idx)
        check(
            ("a",) + canon(tuple(cls[i] for i in ijk)),
            (round(t.type.k, 6), round(t.type.theteq, 4)),
            ijk,
        )
    for q, terms in propers.items():
        check(("d",) + canon(tuple(cls[i] for i in q)), _proper_terms(terms), q)
    for a in s.atoms:
        c = a.idx
        if c in impropers:
            outer, val = _improper_term(s, c, impropers[c])
        elif len(a.bond_partners) == 3:
            outer, val = sorted(b.idx for b in a.bond_partners), None
        else:
            continue
        check(("i", cls[c]) + tuple(sorted(cls[i] for i in outer)), val, (c, *outer))
    return bad


def _type_classes(s, rdmol, propers, impropers):
    """Atom classes that share one atom type.

    Start from graph-symmetric atoms (RDKit canonical ranks, ties kept);
    split classes until every type-keyed term is unambiguous; then greedily
    merge classes of the same element whenever that keeps every term
    unambiguous, so large molecules (cholesterol: 27 carbons) fit in the
    small pool of free 2-character types."""
    n = len(s.atoms)
    if rdmol is not None and rdmol.GetNumAtoms() == n:
        from rdkit import Chem

        cls = list(
            Chem.CanonicalRankAtoms(rdmol, breakTies=False, includeChirality=False)
        )
    else:
        cls = list(range(n))
    nxt = max(cls) + 1

    for _ in range(n + 1):
        bad = _type_conflicts(s, cls, propers, impropers)
        if not bad:
            break
        for i in sorted(bad):  # split every atom involved in a conflict
            cls[i] = nxt
            nxt += 1
    else:
        raise OpenFFError("could not derive consistent atom-type classes")

    # greedy merge, in first-atom order, into the earliest compatible class
    order = []
    for c in cls:
        if c not in order:
            order.append(c)
    elem = {cls[a.idx]: a.atomic_number for a in s.atoms}
    kept = []
    for c in order:
        for k in kept:
            if elem[k] != elem[c]:
                continue
            trial = [k if x == c else x for x in cls]
            if not _type_conflicts(s, trial, propers, impropers):
                cls = trial
                break
        else:
            kept.append(c)
    return cls


def prmtop_to_tleap(
    prmtop,
    inpcrd,
    out_dir,
    names,
    resname: str,
    rdmol=None,
    prefix: str = "guest",
    reserved=None,
    extra_reserved=None,
) -> dict:
    """Rewrite an Amber prmtop of ONE small molecule as a tleap template:
    `<prefix>.mol2`, `<prefix>.frcmod` and `leap_lines.json` in `out_dir`.

    `names` are the atom names to write (prmtop atom order); `rdmol` (same
    order) supplies mol2 bond orders and the graph symmetry used to share
    atom types between equivalent atoms. Returns {mol2, frcmod, leap_lines,
    warnings}."""
    import parmed as pmd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = pmd.load_file(str(prmtop), str(inpcrd))
    if len(s.residues) != 1:
        raise OpenFFError(f"{prmtop}: expected one residue, got {len(s.residues)}")
    if len(names) != len(s.atoms):
        raise OpenFFError(f"{len(names)} names for {len(s.atoms)} atoms")
    for a in s.atoms:
        if a.atomic_number not in ELEMENTS:
            raise OpenFFError(f"element Z={a.atomic_number} is not supported")

    propers, impropers = _collect_terms(s)
    cls = _type_classes(s, rdmol, propers, impropers)
    first = {}
    for a in s.atoms:
        first.setdefault(cls[a.idx], a)
    class_type = dict(
        zip(
            first,
            allocate_types(
                [ELEMENTS[a.atomic_number] for a in first.values()],
                reserved=reserved,
                extra_reserved=extra_reserved,
            ),
        )
    )
    for a, nm in zip(s.atoms, names):
        a.type, a.name = class_type[cls[a.idx]], nm

    entries = [
        f'{{ "{a.type}" "{ELEMENTS[a.atomic_number]}" "{_hybridization(a)}" }}'
        for a in first.values()
    ]
    leap_lines = [
        "addAtomTypes { " + " ".join(entries[i : i + 8]) + " }"
        for i in range(0, len(entries), 8)
    ]

    orders = _bond_orders(rdmol)
    mol2 = [
        "@<TRIPOS>MOLECULE",
        resname,
        f"{len(s.atoms):5d} {len(s.bonds):5d}     1     0     0",
        "SMALL",
        "USER_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    for i, a in enumerate(s.atoms, 1):
        mol2.append(
            f"{i:7d} {a.name:<8s} {a.xx:10.4f} {a.xy:10.4f} {a.xz:10.4f} "
            f"{a.type:<6s} {1:4d} {resname:<6s} {a.charge:10.6f}"
        )
    mol2.append("@<TRIPOS>BOND")
    for k, b in enumerate(s.bonds, 1):
        i, j = sorted((b.atom1.idx, b.atom2.idx))
        mol2.append(f"{k:6d} {i + 1:5d} {j + 1:5d} {orders.get((i, j), '1')}")
    mol2 += [
        "@<TRIPOS>SUBSTRUCTURE",
        f"     1 {resname:<8s}      1 TEMP              0 ****  ****    0 ROOT",
        "",
    ]

    def key(atoms):
        return "-".join(f"{s.atoms[i].type:<2s}" for i in atoms)

    def once(section):
        seen = set()

        def add(k, line):
            if k not in seen:
                seen.add(k)
                section.append(line)

        return add

    mass, bond, angle, dihe, impr, nonb = [], [], [], [], [], []
    add = once(mass)
    for a in first.values():
        add(a.type, f"{a.type:<2s} {a.mass:8.4f}   0.000")
    add = once(bond)
    for b in s.bonds:
        t = tuple(sorted((b.atom1.type, b.atom2.type)))
        add(t, f"{t[0]:<2s}-{t[1]:<2s}  {b.type.k:10.4f}  {b.type.req:8.4f}")
    add = once(angle)
    for t in s.angles:
        ijk = (t.atom1.idx, t.atom2.idx, t.atom3.idx)
        k = min(
            tuple(s.atoms[i].type for i in ijk),
            tuple(s.atoms[i].type for i in ijk[::-1]),
        )
        add(k, f"{key(ijk)}  {t.type.k:10.4f}  {t.type.theteq:10.4f}")
    add = once(dihe)
    for q, terms in propers.items():
        tk = tuple(s.atoms[i].type for i in q)
        k = min(tk, tk[::-1])
        fourier = _proper_terms(terms)
        if not fourier:
            add(k, f"{key(q)}   1  {0.0:12.6f}  {0.0:10.4f}  {1.0:6.1f}")
            continue
        lines = []
        for n, (per, phase, phi_k, scee, scnb) in enumerate(fourier):
            sign = -1 if n < len(fourier) - 1 else 1
            lines.append(
                f"{key(q)}   1  {phi_k:12.6f}  {phase:10.4f}  {sign * per:6.1f}"
                f"   SCEE={scee:.4f} SCNB={scnb:.4f}"
            )
        add(k, "\n".join(lines))
    add = once(impr)
    warnings = []
    for c, terms in impropers.items():
        outer, (k_sum, phase, per) = _improper_term(s, c, terms)
        outer = sorted(outer, key=lambda i: (s.atoms[i].type, i))
        quad = (outer[0], outer[1], c, outer[2])
        add(
            (s.atoms[c].type,) + tuple(s.atoms[i].type for i in outer),
            f"{key(quad)}  {k_sum:12.6f}  {phase:10.4f}  {per:6.1f}",
        )
        if len(terms) > 1 and not _planar(s, c, outer):
            warnings.append(
                f"improper centre {s.atoms[c].name} is not planar: tleap applies "
                f"one improper per centre, so the SMIRNOFF trefoil "
                f"({len(terms)} terms) is only approximated there"
            )
    add = once(nonb)
    for a in first.values():
        add(a.type, f"  {a.type:<2s}  {a.rmin:12.6f}  {a.epsilon:12.6f}")

    frc = [f"OpenFF parameters for {resname} (paprika openff_param)", "MASS"]
    frc += mass + ["", "BOND"] + bond + ["", "ANGLE"] + angle + ["", "DIHE"] + dihe
    frc += ["", "IMPROPER"] + impr + ["", "NONBON"] + nonb + ["", ""]

    mol2_path = out_dir / f"{prefix}.mol2"
    frcmod_path = out_dir / f"{prefix}.frcmod"
    lines_path = out_dir / "leap_lines.json"
    mol2_path.write_text("\n".join(mol2))
    frcmod_path.write_text("\n".join(frc))
    lines_path.write_text(json.dumps(leap_lines, indent=2))
    return {
        "mol2": mol2_path,
        "frcmod": frcmod_path,
        "leap_lines": leap_lines,
        "warnings": warnings,
    }


def _planar(s, center, outer, tol_deg: float = 5.0) -> bool:
    """Sum of the three bond angles at `center` within `tol_deg` of 360°."""
    import numpy as np

    xyz = np.array([[a.xx, a.xy, a.xz] for a in s.atoms])
    v = [xyz[i] - xyz[center] for i in outer]
    tot = 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cos = np.dot(v[i], v[j]) / (np.linalg.norm(v[i]) * np.linalg.norm(v[j]))
        tot += np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return tot >= 360.0 - tol_deg


def openff_template(
    rdmol,
    names,
    resname: str,
    out_dir,
    charges=None,
    forcefield: str = DEFAULT_FORCEFIELD,
    prefix: str = "guest",
    reserved=None,
    extra_reserved=None,
) -> dict:
    """OpenFF tleap template for an RDKit molecule (explicit H, 3D; atom
    order kept): Interchange → prmtop → `prefix`.mol2/.frcmod +
    leap_lines.json in `out_dir`. `charges` None → native NAGLCharges (Sage
    2.3+ / Rosemary 3.0+) or NAGL AM1-BCC-ELF10 (Sage 2.2.1)."""
    from rdkit import Chem

    out_dir = Path(out_dir)
    work = out_dir / "openff"
    work.mkdir(parents=True, exist_ok=True)
    sdf = work / "input.sdf"
    w = Chem.SDWriter(str(sdf))
    w.write(rdmol)
    w.close()
    meta = interchange_prmtop(sdf, work, forcefield, charges)
    out = prmtop_to_tleap(
        work / "interchange.prmtop",
        work / "interchange.inpcrd",
        out_dir,
        names,
        resname,
        rdmol=rdmol,
        prefix=prefix,
        reserved=reserved,
        extra_reserved=extra_reserved,
    )
    out["meta"] = meta
    for w in out["warnings"]:
        logger.warning(w)
    return out


if __name__ == "__main__":
    _main()

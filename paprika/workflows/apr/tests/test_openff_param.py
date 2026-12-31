"""OpenFF → tleap template export (`paprika.workflows.common.openff_param`).

The type-allocation / prmtop-rewrite logic is tested without OpenFF by
round-tripping an antechamber GAFF2 prmtop through `prmtop_to_tleap` (GAFF
impropers are single terms, so the rebuilt topology must reproduce the
energy exactly). The full Interchange path runs only when OpenFF is
importable here or ``$PAPRIKA_OPENFF_PYTHON`` names an interpreter that has
it.
"""

import shutil
import subprocess

import numpy as np
import pytest

from paprika.workflows.common import openff_param as op

needs_amber = pytest.mark.skipif(
    shutil.which("tleap") is None or shutil.which("antechamber") is None,
    reason="needs AmberTools (tleap, antechamber)",
)
needs_openff = pytest.mark.skipif(
    op.openff_backend_error() is not None,
    reason="needs openff-toolkit/interchange/nagl or $PAPRIKA_OPENFF_PYTHON",
)


# ── type allocation ──────────────────────────────────────────────────────────


def test_allocate_types_led_by_element_and_avoid_reserved():
    reserved = {"c0", "C1", "h0", "hA"}
    types = op.allocate_types(["C", "C", "H", "O", "Cl"], reserved)
    assert len(set(types)) == 5
    for t, el in zip(types, ["C", "C", "H", "O", "Cl"]):
        assert len(t) == 2 and t[0].lower() == el[0].lower()
        assert t.lower() not in {r.lower() for r in reserved}
    # C and Cl share the letter: their types must differ ignoring case
    lowered = [t.lower() for t in types]
    assert lowered[4] not in lowered[:2]


def test_allocate_types_exhausted_pool_raises():
    reserved = {"c" + x for x in op.TYPE_SUFFIXES.lower()}
    with pytest.raises(op.OpenFFError, match="no free 2-character atom type"):
        op.allocate_types(["C"], reserved)


def test_reserved_types_include_bundled_glycam_and_static():
    r = op.reserved_types()
    assert {"OW", "HW"} <= r  # water types are always reserved
    assert "CG" in r  # glycam04 (bundled)
    # 2-char chemical element symbols must be reserved so tleap never maps a
    # carbon type like 'Cl' to ATOMIC_NUMBER=17
    assert {"Cl", "Ca", "Na", "Os", "He", "C0"} <= r


def test_allocate_types_host_and_guest_many_carbons_disjoint():
    """Substituted host + steroid guest both using OpenFF can need 10+ carbon
    types combined; exact-case Amber checking + case-insensitive extra_reserved
    keeps host and guest disjoint while avoiding cross-element collisions."""
    amber_exact = op.reserved_types()
    host_c = op.allocate_types(["C"] * 10 + ["H"] * 8 + ["O"] * 4)
    guest_c = op.allocate_types(
        ["C"] * 10 + ["H"] * 8 + ["O"] * 2, extra_reserved=set(host_c)
    )
    assert not (set(host_c) & amber_exact)
    assert not (set(guest_c) & amber_exact)
    assert not ({t.lower() for t in host_c} & {t.lower() for t in guest_c})
    for t in host_c + guest_c:
        assert t.lower() not in {"cl", "ca", "c0", "h3", "ow", "hw"}


def test_bond_orders_kekulized_for_charged_heteroaromatic():
    """Cationic imidazolium rings must emit explicit kekulized 1/2 bonds rather
    than 'ar' so RDKit's mol2 reader can parse them without formal charges."""
    m = _rdmol("C[n+]1ccn(C)c1")
    orders = op._bond_orders(m)
    assert orders
    assert "ar" not in orders.values()
    assert {"1", "2"} <= set(orders.values())


# ── prmtop → tleap round trip (no OpenFF needed) ─────────────────────────────


def _energy(prmtop, crd):
    import openmm
    import openmm.app as app
    import openmm.unit as u

    p = app.AmberPrmtopFile(str(prmtop))
    c = app.AmberInpcrdFile(str(crd))
    s = p.createSystem(nonbondedMethod=app.NoCutoff)
    ctx = openmm.Context(
        s,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(c.positions)
    e = ctx.getState(getEnergy=True).getPotentialEnergy()
    return e.value_in_unit(u.kilocalories_per_mole)


def _rdmol(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(m)
    return m


def _names(m):
    cnt, out = {}, []
    for a in m.GetAtoms():
        el = a.GetSymbol()
        cnt[el] = cnt.get(el, 0) + 1
        out.append(f"{el.upper()}{cnt[el]}")
    return out


def _tleap(work, lines):
    (work / "t.in").write_text("\n".join(lines + ["quit"]) + "\n")
    res = subprocess.run(
        ["tleap", "-f", "t.in"], cwd=work, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stdout[-2000:]
    return res.stdout


def _build_template(work, tpl, extra=()):
    lines = [
        "source leaprc.gaff2",
        *extra,
        *tpl["leap_lines"],
        f"loadamberparams {tpl['frcmod'].resolve()}",
        f"LIG = loadmol2 {tpl['mol2'].resolve()}",
        "saveamberparm LIG rt.prmtop rt.rst7",
    ]
    out = _tleap(work, lines)
    assert "Could not find" not in out, out[-2000:]
    return work / "rt.prmtop", work / "rt.rst7"


def _bih(prmtop):
    import parmed as pmd

    s = pmd.load_file(str(prmtop))
    n_h = sum(1 for b in s.bonds if 1 in (b.atom1.atomic_number, b.atom2.atomic_number))
    return len(s.parm_data["BONDS_INC_HYDROGEN"]) // 3, n_h


@needs_amber
@pytest.mark.parametrize(
    "smiles",
    [
        "Cc1ccc(cc1)C(N)=O",  # aromatic + planar amide (impropers)
        "OC(=O)CCc1cccc[nH+]1",  # charged heteroaromatic, flexible chain
    ],
)
def test_gaff2_prmtop_round_trip_is_exact(tmp_path, smiles):
    """A GAFF2 prmtop rewritten with new types reproduces energy, charges,
    hydrogen-bond bookkeeping and atom names exactly."""
    from rdkit import Chem

    m = _rdmol(smiles)
    q = Chem.GetFormalCharge(m)
    names = _names(m)
    src = tmp_path / "src"
    src.mkdir()
    Chem.MolToMolFile(m, str(src / "in.mdl"))
    subprocess.run(
        [
            "antechamber",
            "-i",
            "in.mdl",
            "-fi",
            "mdl",
            "-o",
            "gaff.mol2",
            "-fo",
            "mol2",
            "-at",
            "gaff2",
            "-c",
            "gas",
            "-nc",
            str(q),
            "-pf",
            "y",
        ],
        cwd=src,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["parmchk2", "-i", "gaff.mol2", "-f", "mol2", "-o", "gaff.frcmod", "-s", "2"],
        cwd=src,
        check=True,
        capture_output=True,
    )
    _tleap(
        src,
        [
            "source leaprc.gaff2",
            "loadamberparams gaff.frcmod",
            "LIG = loadmol2 gaff.mol2",
            "saveamberparm LIG ref.prmtop ref.rst7",
        ],
    )
    ref_e = _energy(src / "ref.prmtop", src / "ref.rst7")

    tpl = op.prmtop_to_tleap(
        src / "ref.prmtop", src / "ref.rst7", tmp_path / "tpl", names, "LIG", rdmol=m
    )
    assert tpl["mol2"].name == "guest.mol2" and tpl["frcmod"].is_file()
    assert (tmp_path / "tpl" / "leap_lines.json").is_file()
    assert tpl["warnings"] == []
    prm, _ = _build_template(tmp_path / "tpl", tpl)
    assert _energy(prm, src / "ref.rst7") == pytest.approx(ref_e, abs=2e-3)

    import parmed as pmd

    a, b = pmd.load_file(str(src / "ref.prmtop")), pmd.load_file(str(prm))
    assert [x.name for x in b.atoms] == names
    np.testing.assert_allclose(
        [x.charge for x in b.atoms], [x.charge for x in a.atoms], atol=2e-6
    )
    assert sum(x.charge for x in b.atoms) == pytest.approx(
        sum(x.charge for x in a.atoms), abs=1e-5
    )
    n_bih, n_h = _bih(prm)
    assert n_bih == n_h
    # new types: element-led and not GAFF2 types
    types = {x.type for x in b.atoms}
    assert all(x.type[0].lower() == x.element_name[0].lower() for x in b.atoms)
    assert not types & {x.type for x in a.atoms}


@needs_amber
def test_template_coexists_with_lipid21_and_glycam(tmp_path):
    """Generated types do not collide with Lipid21 / parm99 / glycam04 types
    loaded in the same tleap session (case-insensitive element lookup)."""
    m = _rdmol("Cc1ccccc1")
    src = tmp_path / "src"
    src.mkdir()
    from rdkit import Chem

    Chem.MolToMolFile(m, str(src / "in.mdl"))
    subprocess.run(
        "antechamber -i in.mdl -fi mdl -o g.mol2 -fo mol2 -at gaff2 -c gas -pf y "
        "&& parmchk2 -i g.mol2 -f mol2 -o g.frcmod -s 2",
        shell=True,
        cwd=src,
        check=True,
        capture_output=True,
    )
    _tleap(
        src,
        [
            "source leaprc.gaff2",
            "loadamberparams g.frcmod",
            "LIG = loadmol2 g.mol2",
            "saveamberparm LIG ref.prmtop ref.rst7",
        ],
    )
    tpl = op.prmtop_to_tleap(
        src / "ref.prmtop", src / "ref.rst7", tmp_path / "tpl", _names(m), "LIG", m
    )
    prm, _ = _build_template(
        tmp_path / "tpl",
        tpl,
        extra=[
            "source leaprc.lipid21",
            "loadamberparams parm99.dat",
            f"loadamberparams {op.GLYCAM04_DAT}",
        ],
    )
    assert _energy(prm, src / "ref.rst7") == pytest.approx(
        _energy(src / "ref.prmtop", src / "ref.rst7"), abs=2e-3
    )


# ── full OpenFF path ─────────────────────────────────────────────────────────

CHOLESTEROL = (
    "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3"
    "(CC[C@@H](C4)O)C)C"
)


def _openff_case(tmp_path, smiles, charges=None, forcefield=op.DEFAULT_FORCEFIELD):
    m = _rdmol(smiles)
    tpl = op.openff_template(
        m, _names(m), "LIG", tmp_path, charges=charges, forcefield=forcefield
    )
    prm, _ = _build_template(tmp_path, tpl, extra=["source leaprc.lipid21"])
    work = tmp_path / "openff"
    e_ic = _energy(work / "interchange.prmtop", work / "interchange.inpcrd")
    e_tl = _energy(prm, work / "interchange.inpcrd")
    return m, tpl, prm, e_ic, e_tl


@needs_amber
@needs_openff
def test_openff_cholesterol_matches_interchange(tmp_path):
    """27 carbons fit the free type pool (types are merged where parameters
    allow), no carbon gets mis-typed as an element symbol like 'Cl' (Z=17),
    and the tleap topology reproduces the Interchange energy."""
    from rdkit import Chem

    m, tpl, prm, e_ic, e_tl = _openff_case(tmp_path, CHOLESTEROL)
    assert e_tl == pytest.approx(e_ic, abs=0.05)
    assert tpl["meta"]["forcefield"] == op.DEFAULT_FORCEFIELD
    assert tpl["meta"]["charge_model"] == op.NAGL_MODEL
    n_bih, n_h = _bih(prm)
    assert n_bih == n_h
    import parmed as pmd

    s = pmd.load_file(str(prm))
    assert [a.atomic_number for a in s.atoms] == [
        a.GetAtomicNum() for a in m.GetAtoms()
    ]
    assert sum(a.charge for a in s.atoms) == pytest.approx(
        Chem.GetFormalCharge(m), abs=1e-4
    )
    np.testing.assert_allclose(
        [a.charge for a in s.atoms], tpl["meta"]["charges"], atol=2e-6
    )


@needs_amber
@pytest.mark.parametrize("ff", ["openff-2.3.0.offxml", "openff-3.0.0-rc1.offxml"])
def test_openff_23_and_30_native_nagl_cholesterol(tmp_path, ff):
    """Sage 2.3.0 and Rosemary 3.0.0-rc1 use their built-in NAGLCharges
    handler and round-trip through tleap cleanly with exact atomic numbers."""
    if op.openff_backend_error(ff) is not None:
        pytest.skip(f"{ff} not available in OpenFF backend")
    import parmed as pmd

    m, tpl, prm, e_ic, e_tl = _openff_case(tmp_path, CHOLESTEROL, forcefield=ff)
    assert e_tl == pytest.approx(e_ic, abs=0.05)
    assert tpl["meta"]["forcefield"] == ff
    assert (
        "gnn" in tpl["meta"]["charge_model"].lower()
        or "nagl" in tpl["meta"]["charge_model"].lower()
    )
    n_bih, n_h = _bih(prm)
    assert n_bih == n_h
    s = pmd.load_file(str(prm))
    assert [a.atomic_number for a in s.atoms] == [
        a.GetAtomicNum() for a in m.GetAtoms()
    ]
    np.testing.assert_allclose(
        [a.charge for a in s.atoms], tpl["meta"]["charges"], atol=2e-6
    )


@needs_amber
@needs_openff
def test_openff_user_charges_and_planar_impropers(tmp_path):
    m = _rdmol("OC(=O)CCc1cccc[nH+]1")
    q = np.full(m.GetNumAtoms(), 1.0 / m.GetNumAtoms())
    tpl = op.openff_template(m, _names(m), "LIG", tmp_path, charges=q)
    assert tpl["meta"]["charge_model"] == "user"
    np.testing.assert_allclose(tpl["meta"]["charges"], q, atol=1e-6)
    prm, _ = _build_template(tmp_path, tpl)
    work = tmp_path / "openff"
    assert _energy(prm, work / "interchange.inpcrd") == pytest.approx(
        _energy(work / "interchange.prmtop", work / "interchange.inpcrd"), abs=0.1
    )


@needs_amber
@needs_openff
def test_openff_nonplanar_improper_is_reported(tmp_path):
    """A pyramidal sulfonamide N cannot be represented by one Amber improper:
    the export warns about it."""
    m = _rdmol("NS(=O)(=O)c1ccc(Cl)s1")
    tpl = op.openff_template(m, _names(m), "LIG", tmp_path)
    assert any("planar" in w for w in tpl["warnings"])

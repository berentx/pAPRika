"""mol2 parsing, host force-field detection, the `config` subcommand and
the validity of detected host-anchor names after parametrization."""

import shutil
from pathlib import Path

import numpy as np
import parmed as pmd
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from paprika.workflows.apr import cli
from paprika.workflows.apr.config import load_config
from paprika.workflows.apr.paths import DATA_DIR, paths
from paprika.workflows.common import param
from paprika.workflows.common.atom_names import (
    element_from_name,
    load_molecule,
    mol2_atom_names,
    mol2_net_charge,
    mol_from_mol2,
)
from paprika.workflows.common.leap import ion_pairs_for

HERE = Path(__file__).resolve().parent
Q4MD = DATA_DIR / "q4md" / "host.q4md_charges.mol2"
CHL = DATA_DIR / "lipid21" / "chl.lipid21.mol2"
BUNDLED_MOL2 = sorted(DATA_DIR.glob("*/*.mol2")) + sorted(HERE.glob("data/*.mol2"))

needs_tleap = pytest.mark.skipif(shutil.which("tleap") is None, reason="no tleap")
needs_antechamber = pytest.mark.skipif(
    shutil.which("antechamber") is None, reason="no antechamber"
)


@pytest.mark.parametrize("mol2", BUNDLED_MOL2, ids=lambda p: p.name)
def test_every_bundled_mol2_parses_with_sane_elements(mol2):
    mol = mol_from_mol2(mol2, sanitize=True)
    assert mol.GetNumAtoms() == len(mol2_atom_names(mol2))
    assert {a.GetSymbol() for a in mol.GetAtoms()} <= {"C", "H", "O", "N", "S"}


@pytest.mark.parametrize(
    "name, atype, expected",
    [
        ("HO", "HO", "H"),
        ("HO3", "ho", "H"),
        ("C12", "c3", "C"),
        ("CL1", "cl", "Cl"),
        ("CL", "c3", "C"),
        ("Br2", "br", "Br"),
        ("O5", "os", "O"),
        ("1H", None, "X"),
    ],
)
def test_element_from_name(name, atype, expected):
    assert element_from_name(name, atype) == expected


def test_mol2_net_charge():
    assert mol2_net_charge(HERE / "data" / "butyrate.gaff.mol2") == -1
    assert mol2_net_charge(Q4MD) == 0


def test_ion_pairs_round_not_truncate():
    assert ion_pairs_for(1000, 0.15) == 3  # 2.70 → 3 (int() gave 2)
    assert ion_pairs_for(1000, 0.01) == 1  # at least one pair


# ── detect_host_ff ───────────────────────────────────────────────────────────


def test_gaff_typed_bcd_mol2_is_q4md():
    # The bundled q4md mol2 is GAFF2-typed: RDKit cannot read it natively, but
    # it must still be recognised as β-CD rather than sent to antechamber.
    assert Chem.MolFromMol2File(str(Q4MD), removeHs=False) is None
    assert param.detect_host_ff(Q4MD) == "q4md"


def test_non_cd_is_antechamber():
    assert param.detect_host_ff(CHL) == "antechamber"


def test_substituted_seven_ring_host_is_not_q4md(tmp_path):
    """7 glucopyranose units but a different heavy-atom count (one O-methyl)
    must not get the bundled native β-CD parameters."""
    mol = Chem.RWMol(load_molecule(Q4MD))
    Chem.SanitizeMol(mol)
    ho = next(
        a
        for a in mol.GetAtoms()
        if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "O"
    )
    o = ho.GetNeighbors()[0].GetIdx()
    mol.RemoveAtom(ho.GetIdx())
    c = mol.AddAtom(Chem.Atom(6))
    mol.AddBond(o, c, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)
    sdf = tmp_path / "me_bcd.sdf"
    Chem.MolToMolFile(mol, str(sdf))
    assert param.count_glucopyranose(load_molecule(sdf)) == 7
    assert param.detect_host_ff(sdf) == "fragmenter"


# ── `config` subcommand ──────────────────────────────────────────────────────


def test_config_template_and_overwrite_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["config", "--template"]) == 0
    text = (tmp_path / "config.yml").read_text()
    assert yaml.safe_load(text)["h1"] is None
    assert cli.main(["config", "--template"]) == 1  # exists, no --force
    assert cli.main(["config", "--template", "--force"]) == 0


def _complex_pdb(path):
    """Bound complex from the bundled host + guest, with scrambled atom names
    (the pipeline must rename them by MCS) and the guest moved off-centre."""
    host = pmd.load_file(str(Q4MD)).to_structure()
    guest = pmd.load_file(str(CHL)).to_structure()
    for r in host.residues:
        r.name = "MOL"
    for r in guest.residues:
        r.name = "CHL"
    guest.coordinates = guest.coordinates + np.array([0.0, 0.0, 25.0])
    for i, a in enumerate(host.atoms):
        a.name = f"X{i}"
    for i, a in enumerate(guest.atoms):
        a.name = f"Y{i}"
    (host + guest).save(str(path), overwrite=True)


@needs_tleap
def test_config_from_bundled_molecules_gives_names_valid_after_param(
    tmp_path, monkeypatch
):
    """`config --host/--guest/--complex` on the bundled β-CD + cholesterol:
    routes, anchors, residue names; then the detected h1-h3 resolve to
    exactly one atom each after the real param + tleap build, and they are
    the C1 atoms of monomers 0, 2, -2 of the built host (the old auto-pick)."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(Q4MD, tmp_path / "host.mol2")
    shutil.copy(CHL, tmp_path / "guest.mol2")
    _complex_pdb(tmp_path / "complex.pdb")
    rc = cli.main(
        [
            "config",
            "--host",
            "host.mol2",
            "--guest",
            "guest.mol2",
            "--complex",
            "complex.pdb",
        ]
    )
    assert rc == 0
    cfg = load_config(tmp_path / "config.yml")
    assert (cfg.host_resname, cfg.guest_resname) == ("MOL", "CHL")
    assert (cfg.h1, cfg.h2, cfg.h3) != (None, None, None)
    header = (tmp_path / "config.yml").read_text().splitlines()[1]
    assert "q4md" in header and "7 glucopyranose" in header

    # real parametrization (bundled q4md + Lipid21, no antechamber) + build
    P = paths(cfg)
    prm = param.stage_param(cfg, P)
    from paprika.workflows.apr.build import leap_inputs
    from paprika.workflows.common.leap import build_vacuum

    out = tmp_path / "built"
    build_vacuum(leap_inputs(cfg, P), prm["complex_matched"], out, "vac")
    s = pmd.load_file(str(out / "vac.prmtop"), str(out / "vac.rst7"))
    from parmed.amber.mask import AmberMask

    picked = []
    for name in (cfg.h1, cfg.h2, cfg.h3):
        sel = list(AmberMask(s, f":{cfg.host_resname}&@{name}").Selected())
        assert len(sel) == 1, name
        picked.append(sel[0])
    # old runtime auto-pick on the built host residue
    host_pdb = tmp_path / "host_built.pdb"
    s[f":{cfg.host_resname}"].save(str(host_pdb), overwrite=True)
    hm = Chem.MolFromPDBFile(str(host_pdb), removeHs=False)
    mono = hm.GetSubstructMatches(Chem.MolFromSmarts(param.GLUCOPYRANOSE))
    assert picked == [mono[k][1] for k in (0, 2, -2)]
    # guest anchors also resolve in the built complex
    for name in (cfg.g1, cfg.g2):
        assert len(list(AmberMask(s, f":CHL&@{name}").Selected())) == 1


@needs_antechamber
def test_antechamber_naming_run_matches_parametrization(tmp_path):
    """The fast naming-only antechamber run used by `config` assigns the same
    atom names, in the same order, as the AM1-BCC parametrization."""
    from paprika.workflows.apr.compose import _antechamber_names_mol2

    mol = Chem.AddHs(Chem.MolFromSmiles("OCCc1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    sdf = tmp_path / "g.sdf"
    Chem.MolToMolFile(mol, str(sdf))
    names = mol2_atom_names(_antechamber_names_mol2(sdf, tmp_path, "g"))
    mol2, _ = param._antechamber(sdf, "sdf", tmp_path / "par", "guest", "LIG")
    assert mol2_atom_names(mol2) == names

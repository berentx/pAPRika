"""Guest anchor auto-detection (detect_guest_anchors)."""

from pathlib import Path

from paprika.workflows.apr.anchors import detect_guest_anchors
from paprika.workflows.apr.paths import DATA_DIR
from paprika.workflows.common.atom_names import mol2_atom_names, mol_from_mol2

HERE = Path(__file__).resolve().parent


def test_butyrate_anchors():
    # GAFF-typed butyrate (a-but guest): tail C4 → g1, carboxyl C1 → g2
    assert detect_guest_anchors(HERE / "data" / "butyrate.gaff.mol2") == ("C4", "C1")


def test_cholesterol_anchors_not_terminal():
    mol2 = DATA_DIR / "lipid21" / "chl.lipid21.mol2"
    g1, g2 = detect_guest_anchors(mol2)
    mol = mol_from_mol2(mol2, sanitize=False)
    names = mol2_atom_names(mol2)

    def heavy_deg(name):
        atom = mol.GetAtomWithIdx(names.index(name))
        return sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1)

    assert heavy_deg(g1) > 1 and heavy_deg(g2) > 1

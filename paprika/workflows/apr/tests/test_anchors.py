"""
Regression tests for detect_guest_anchors.

Run with:
    conda run -n beren pytest apr_quad/tests/test_anchors.py -v

Requires mol2 files from the slochower benchmark repo (populated via
`python add_system.py`).  Tests are skipped if a file is absent so the
suite still passes in CI environments without the full data set.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from anchors import detect_guest_anchors
from rdkit import Chem

# Absolute paths to GAFF-typed mol2 files used in regression checks
_BENCH = Path("/data/beren/targets/cholesterol/test/apr/systems")
_CHOL_MOL2 = Path(
    "/data/beren/targets/cholesterol/3_dock/alpha_di_homo/gaff2/guest.gaff2.mol2"
)

CASES = [
    ("a-bam", _BENCH / "a-bam/guest/guest.mol2", "C4", "N1"),
    ("a-but", _BENCH / "a-but/guest/guest.mol2", "C4", "C1"),
]


@pytest.mark.parametrize("label,mol2_path,exp_g1,exp_g2", CASES)
def test_small_guest(label, mol2_path, exp_g1, exp_g2):
    if not mol2_path.exists():
        pytest.skip(f"{label}: mol2 not found at {mol2_path}")
    g1, g2 = detect_guest_anchors(mol2_path)
    assert (g1, g2) == (
        exp_g1,
        exp_g2,
    ), f"{label}: expected g1={exp_g1} g2={exp_g2}, got g1={g1} g2={g2}"


def test_cholesterol_no_terminal():
    """Cholesterol anchors must not be terminal (deg-1) heavy atoms."""
    if not _CHOL_MOL2.exists():
        pytest.skip(f"cholesterol mol2 not found at {_CHOL_MOL2}")
    g1, g2 = detect_guest_anchors(_CHOL_MOL2)

    # Parse mol to check degrees
    text = _CHOL_MOL2.read_text()
    out, in_atom = [], False
    names: list[str] = []
    for line in text.splitlines(keepends=True):
        if in_atom and line.startswith("@"):
            in_atom = False
        if in_atom:
            parts = line.rstrip().split()
            if len(parts) >= 6:
                aid, name, x, y, z = parts[:5]
                element = re.sub(r"\d+", "", name) or "X"
                line = (
                    f"{int(aid):>7} {name:<8} "
                    f"{float(x):>10.4f} {float(y):>10.4f} {float(z):>10.4f} "
                    f"{element:<10}\n"
                )
        out.append(line)
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom = True

    in_atom = False
    for line in text.splitlines():
        if line.startswith("@"):
            in_atom = line.startswith("@<TRIPOS>ATOM")
            continue
        if in_atom:
            parts = line.split()
            if len(parts) >= 2:
                names.append(parts[1])

    mol = Chem.MolFromMol2Block("".join(out), removeHs=False, sanitize=False)
    assert mol is not None

    def heavy_deg(atom_name: str) -> int:
        idx = names.index(atom_name)
        atom = mol.GetAtomWithIdx(idx)
        return sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1)

    assert heavy_deg(g1) > 1, f"g1={g1} is terminal"
    assert heavy_deg(g2) > 1, f"g2={g2} is terminal"

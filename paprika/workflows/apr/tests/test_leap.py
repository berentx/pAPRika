"""tleap header generation and the water-model protection against parameter
sets (glycam04.dat for q4md-CD) that redefine OW/HW after the water leaprc."""

import shutil
from pathlib import Path

import parmed as pmd
import pytest

from paprika.workflows.apr.paths import DATA_DIR
from paprika.workflows.common.leap import (
    WATER_MODELS,
    LeapInputs,
    _header,
    loads_parameters,
    solvate,
    water_protection_lines,
)

GLYCAM04 = DATA_DIR / "q4md" / "glycam04.dat"
needs_tleap = pytest.mark.skipif(shutil.which("tleap") is None, reason="needs tleap")

# Reference OPC parameters (Izadi, Anandakrishnan & Onufriev 2014).
OPC_OW_RMIN, OPC_OW_EPS, OPC_OH, OPC_HH = 1.777167, 0.2128, 0.8724, 1.3712

WATER_PDB = """\
ATOM      1  O   WAT     1       0.000   0.000   0.000  1.00  0.00           O
ATOM      2  H1  WAT     1       0.957   0.000   0.000  1.00  0.00           H
ATOM      3  H2  WAT     1      -0.240   0.927   0.000  1.00  0.00           H
END
"""


def _inputs(**kw):
    return LeapInputs(gaff="gaff2", templates=[], **kw)


def test_default_header_has_no_protection_and_one_water_source():
    for wm in WATER_MODELS:
        lines = _header(_inputs(water_model=wm), water=True)
        leaprc = WATER_MODELS[wm][0]
        assert lines.count(f"source {leaprc}") == 1
        assert lines[-1] == "set default PBRadii mbondi2"


def test_default_header_unchanged_by_non_parameter_extra_lines():
    extra = ['addAtomTypes { { "CG" "C" "sp3" } }']
    lines = _header(_inputs(water_model="opc", extra_lines=extra), water=True)
    assert lines.count("source leaprc.water.opc") == 1
    assert lines[-1] == extra[0]


def test_protection_is_last_parameter_load_and_solvated_only():
    extra = ["loadamberparams parm99.dat", f"loadamberparams {GLYCAM04}"]
    inp = _inputs(water_model="opc", extra_lines=extra)
    lines = _header(inp, water=True)
    assert lines[-1] == "source leaprc.water.opc"
    assert lines.index(f"loadamberparams {GLYCAM04}") < len(lines) - 1
    # vacuum builds never source a water model
    assert not any("leaprc.water" in ln for ln in _header(inp, water=False))
    # explicit opt-out reproduces the legacy (unprotected) script
    lines_off = _header(
        _inputs(water_model="opc", extra_lines=extra, protect_water=False), True
    )
    assert lines_off.count("source leaprc.water.opc") == 1


def test_loads_parameters_detection():
    assert loads_parameters(["loadAmberParams glycam04.dat"])
    assert loads_parameters(["  source leaprc.GLYCAM_06j-1"])
    assert not loads_parameters(['addAtomTypes { { "CG" "C" "sp3" } }'])
    assert not loads_parameters([])
    assert water_protection_lines("tip4pew") == ["source leaprc.water.tip4pew"]


def _water_ion_params(prmtop: Path) -> dict:
    """{key: value} of every water-atom LJ / bond and the Na+/Cl- LJ."""
    s = pmd.load_file(str(prmtop))
    wat = next(r for r in s.residues if r.name == "WAT")
    out = {}
    for a in wat.atoms:
        out[f"lj:{a.type}"] = (round(a.rmin, 5), round(a.epsilon, 5))
    for b in s.bonds:
        if b.atom1.residue is wat:
            key = "-".join(sorted((b.atom1.type, b.atom2.type)))
            out[f"bond:{key}"] = round(b.type.req, 5)
    for ion in ("Na+", "Cl-"):
        a = next(r for r in s.residues if r.name == ion).atoms[0]
        out[f"lj:{ion}"] = (round(a.rmin, 5), round(a.epsilon, 5))
    return out


def _solvated(tmp_path: Path, name: str, inp: LeapInputs) -> dict:
    model = tmp_path / "water.pdb"
    model.write_text(WATER_PDB)
    out = tmp_path / name
    top = solvate(inp, model, out, (6.0, 6.0, 6.0), 0.15, False, n_ion_pairs=1)
    return _water_ion_params(top)


@needs_tleap
@pytest.mark.parametrize("wm", sorted(WATER_MODELS))
def test_glycam04_cannot_clobber_water_or_ions(tmp_path, wm):
    clean = _solvated(tmp_path, "clean", _inputs(water_model=wm))
    extra = ["loadamberparams parm99.dat", f"loadamberparams {GLYCAM04}"]
    protected = _solvated(
        tmp_path, "protected", _inputs(water_model=wm, extra_lines=extra)
    )
    assert protected == clean
    if wm == "opc":
        assert clean["bond:HW-OW"] == pytest.approx(OPC_OH, abs=1e-4)
        assert clean["bond:HW-HW"] == pytest.approx(OPC_HH, abs=1e-4)
        assert clean["lj:OW"][0] == pytest.approx(OPC_OW_RMIN, abs=1e-3)
        assert clean["lj:OW"][1] == pytest.approx(OPC_OW_EPS, abs=1e-4)


@needs_tleap
def test_unprotected_glycam04_corrupts_opc(tmp_path):
    """The bug the protection guards against: glycam04.dat loaded after
    leaprc.water.opc turns the OPC O-H bond into TIP3P's 0.9572 Å."""
    extra = [f"loadamberparams {GLYCAM04}"]
    bad = _solvated(
        tmp_path,
        "bad",
        _inputs(water_model="opc", extra_lines=extra, protect_water=False),
    )
    assert bad["bond:HW-OW"] == pytest.approx(0.9572, abs=1e-4)

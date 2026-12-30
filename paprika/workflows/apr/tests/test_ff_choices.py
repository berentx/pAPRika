"""Host / guest force-field and charge routes: config keys and validation,
route resolution, parametrization wiring (RESP / OpenFF backends faked or
skipped), tleap lines, `config` / `param` CLI and Fovus pinning."""

import json
import re
import shutil
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from paprika.workflows.apr import cli
from paprika.workflows.apr.build import leap_inputs
from paprika.workflows.apr.config import FF_DEFAULTS, Config, ConfigError
from paprika.workflows.apr.fovus import FovusError, prepare_job
from paprika.workflows.apr.paths import DATA_DIR, paths
from paprika.workflows.common import param, resp
from paprika.workflows.common.atom_names import mol2_atom_names, mol2_net_charge
from paprika.workflows.common.leap import _header, _protect_water
from paprika.workflows.common.openff_param import GLYCAM04_DAT, openff_backend_error

Q4MD = DATA_DIR / "q4md" / "host.q4md_charges.mol2"
CHL = DATA_DIR / "lipid21" / "chl.lipid21.mol2"
FF_KEYS = set(FF_DEFAULTS)

needs_antechamber = pytest.mark.skipif(
    shutil.which("antechamber") is None, reason="no antechamber"
)
needs_openff = pytest.mark.skipif(
    openff_backend_error() is not None, reason="OpenFF not available"
)


def _cfg(**kw):
    base = dict(h1="C1", h2="C2", h3="C3")
    base.update(kw)
    return Config(**base)


# ── config ───────────────────────────────────────────────────────────────────


def test_ff_defaults_match_dataclass_and_keep_historical_routes():
    defaults = {f.name: f.default for f in fields(Config) if f.name in FF_KEYS}
    assert defaults == FF_DEFAULTS
    cfg = _cfg()
    cfg.validate()
    assert not cfg.has_custom_ff()
    assert param.resolve_guest_route(cfg) == ("antechamber", "am1bcc")
    assert param.resolve_guest_route(_cfg(guest_resname="CHL")) == ("lipid21", None)
    assert param.resolve_host_route(cfg, Q4MD) == ("q4md", "q4md")


def test_old_config_without_ff_keys_loads(tmp_path):
    p = tmp_path / "config.yml"
    p.write_text(yaml.safe_dump({"h1": "C1", "h2": "C2", "h3": "C3"}))
    from paprika.workflows.apr.config import load_config

    cfg = load_config(p)
    assert {k: getattr(cfg, k) for k in FF_KEYS} == FF_DEFAULTS


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"host_ff": "amber"}, "host_ff"),
        ({"host_charge": "resp"}, "host_charge"),
        ({"host_ff": "gaff2", "host_charge": "nagl"}, "host_ff gaff2"),
        ({"host_ff": "openff-2.3.0", "host_charge": "am1bcc"}, "openff-2.3.0"),
        ({"host_ff": "q4md_cd"}, "host_mol2 and host_frcmod"),
        (
            {
                "host_ff": "q4md_cd",
                "host_charge": "frag_resp",
                "host_mol2": "h.mol2",
                "host_frcmod": "h.frcmod",
            },
            "host_charge must be auto",
        ),
        ({"guest_ff": "openff"}, "guest_ff"),
        ({"guest_charge": "resp"}, "not valid with guest_ff auto"),
        ({"guest_ff": "lipid21", "guest_charge": "am1bcc"}, "guest_ff lipid21"),
        ({"guest_ff": "gaff2", "guest_charge": "elf10"}, "guest_ff gaff2"),
        ({"guest_ff": "gaff2", "guest_charge": "nagl"}, "guest_ff gaff2"),
        ({"guest_ff": "openff-2.2.1", "guest_charge": "am1bcc"}, "openff-2.2.1"),
        ({"guest_ff": "openff-2.3.0", "guest_charge": "am1bcc"}, "openff-2.3.0"),
        (
            {"guest_ff": "openff-3.0.0-rc1", "guest_charge": "am1bcc"},
            "openff-3.0.0-rc1",
        ),
        ({"resp_conformers": 0}, "resp_conformers"),
        ({"resp_conformers": True}, "resp_conformers"),
        ({"resp_backend": "gaussian"}, "resp_backend"),
    ],
)
def test_ff_validation_errors(kw, msg):
    with pytest.raises(ConfigError, match=msg):
        _cfg(**kw).validate()


@pytest.mark.parametrize(
    "kw",
    [
        {"host_charge": "am1bcc"},
        {"host_charge": "frag_resp", "resp_backend": "psi4", "resp_conformers": 3},
        {"host_charge": "joint_resp"},
        {"host_ff": "q4md_cd", "host_mol2": "h.mol2", "host_frcmod": "h.frcmod"},
        {"host_ff": "openff-2.2.1"},
        {"host_ff": "openff-2.3.0"},
        {"host_ff": "openff-2.3.0", "host_charge": "nagl"},
        {"host_ff": "openff-2.3.0", "host_charge": "frag_resp"},
        {"host_ff": "openff-3.0.0-rc1"},
        {"host_ff": "openff-3.0.0-rc1", "host_charge": "nagl"},
        {"host_ff": "openff-3.0.0"},
        {"guest_ff": "lipid21"},
        {"guest_ff": "gaff2"},
        {"guest_ff": "gaff2", "guest_charge": "resp"},
        {"guest_ff": "openff-2.2.1"},
        {"guest_ff": "openff-2.2.1", "guest_charge": "elf10"},
        {"guest_ff": "openff-2.2.1", "guest_charge": "nagl"},
        {"guest_ff": "openff-2.2.1", "guest_charge": "resp"},
        {"guest_ff": "openff-2.3.0"},
        {"guest_ff": "openff-2.3.0", "guest_charge": "nagl"},
        {"guest_ff": "openff-2.3.0", "guest_charge": "resp"},
        {"guest_ff": "openff-3.0.0-rc1"},
        {"guest_ff": "openff-3.0.0-rc1", "guest_charge": "nagl"},
        {"guest_ff": "openff-3.0.0", "guest_charge": "nagl"},
    ],
)
def test_ff_valid_combinations(kw):
    cfg = _cfg(**kw)
    cfg.validate()
    assert cfg.has_custom_ff()


# ── route resolution ─────────────────────────────────────────────────────────


def test_host_routes(tmp_path):
    assert param.resolve_host_route(_cfg(host_charge="am1bcc"), Q4MD) == (
        "fragmenter",
        "am1bcc",
    )
    assert param.resolve_host_route(_cfg(host_charge="joint_resp"), Q4MD) == (
        "fragmenter",
        "joint_resp",
    )
    assert param.resolve_host_route(_cfg(host_charge="am1bcc"), CHL) == (
        "antechamber",
        "am1bcc",
    )
    assert param.resolve_host_route(_cfg(host_ff="openff-2.3.0"), Q4MD) == (
        "openff",
        "nagl",
    )
    assert param.resolve_host_route(
        _cfg(host_ff="openff-3.0.0-rc1", host_charge="nagl"), CHL
    ) == ("openff", "nagl")
    assert param.resolve_host_route(
        _cfg(host_ff="openff-2.3.0", host_charge="frag_resp"), Q4MD
    ) == ("openff", "frag_resp")
    with pytest.raises(ValueError, match="cyclodextrin"):
        param.resolve_host_route(_cfg(host_charge="frag_resp"), CHL)
    with pytest.raises(ValueError, match="cyclodextrin"):
        param.resolve_host_route(
            _cfg(host_ff="openff-2.3.0", host_charge="frag_resp"), CHL
        )
    ov = _cfg(host_charge="frag_resp", host_mol2="a.mol2", host_frcmod="a.frcmod")
    assert param.resolve_host_route(ov, Q4MD) == ("override", None)


def test_guest_routes():
    r = param.resolve_guest_route
    assert r(_cfg(guest_ff="lipid21")) == ("lipid21", None)
    assert r(_cfg(guest_ff="gaff2", guest_resname="CHL")) == ("antechamber", "am1bcc")
    assert r(_cfg(guest_ff="gaff2", guest_charge="resp")) == ("antechamber", "resp")
    assert r(_cfg(guest_ff="openff-2.2.1")) == ("openff", "elf10")
    assert r(_cfg(guest_ff="openff-2.2.1", guest_charge="nagl")) == ("openff", "nagl")
    assert r(_cfg(guest_ff="openff-2.2.1", guest_charge="resp")) == ("openff", "resp")
    assert r(_cfg(guest_ff="openff-2.3.0")) == ("openff", "nagl")
    assert r(_cfg(guest_ff="openff-3.0.0-rc1")) == ("openff", "nagl")
    assert r(_cfg(guest_ff="openff-3.0.0", guest_charge="resp")) == ("openff", "resp")
    ov = _cfg(guest_ff="openff-2.2.1", guest_mol2="g.mol2", guest_frcmod="g.frcmod")
    assert r(ov) == ("override", None)


def test_param_backend_errors(tmp_path, monkeypatch):
    cfg = _cfg(guest_ff="openff-2.2.1", guest_charge="resp", resp_backend="psi4")
    cfg.config_dir = str(tmp_path)
    monkeypatch.chdir(tmp_path)
    P = paths(cfg)
    monkeypatch.setattr(
        "paprika.workflows.common.openff_param.openff_backend_error",
        lambda: "no openff",
    )
    monkeypatch.setattr(resp, "resp_backend_error", lambda name: f"no {name}")
    errs = param.param_backend_errors(cfg, P)
    assert any("no openff" in e for e in errs)
    assert any("no psi4" in e for e in errs)
    # parameters already on disk need no backend
    P.guest_par_dir.mkdir(parents=True)
    (P.guest_par_dir / "guest.mol2").write_text("x")
    (P.guest_par_dir / "guest.frcmod").write_text("x")
    assert param.param_backend_errors(cfg, P) == []
    # the historical routes never need one
    assert param.param_backend_errors(_cfg(), P) == []


# ── tleap lines ──────────────────────────────────────────────────────────────


def test_q4md_cd_leap_lines_and_water_protection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(
        host_ff="q4md_cd",
        host_mol2="h.mol2",
        host_frcmod="h.frcmod",
        extra_leap_lines=["# user line"],
        water_model="opc",
    )
    inp = leap_inputs(cfg, paths(cfg))
    assert inp.extra_lines[0].startswith("addAtomTypes {")
    assert '{ "CG" "C" "sp3" }' in inp.extra_lines[0]
    assert inp.extra_lines[1:3] == [
        "loadamberparams parm99.dat",
        f"loadamberparams {GLYCAM04_DAT}",
    ]
    assert GLYCAM04_DAT.is_file()
    assert inp.extra_lines[-1] == "# user line"
    assert _protect_water(inp)
    hdr = _header(inp, water=True)
    assert hdr.index(f"loadamberparams {GLYCAM04_DAT}") < len(hdr) - 1
    assert hdr[-1] == "source leaprc.water.opc"
    # default routes add nothing
    assert leap_inputs(_cfg(), paths(_cfg())).extra_lines == []


def test_glycam04_dihedral_comments_are_not_numbers():
    """tleap reads a number after the periodicity of a dihedral line as SCEE
    (then SCNB): a comment such as "2,3-Dimethylbutanol" silently scaled the
    1-4 electrostatics of that dihedral by 1/2 instead of 1/1.2."""
    dihedral = re.compile(
        r"^\S\S ?-\S\S ?-\S\S ?-\S\S ?\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+(\S.*)$"
    )
    comments = [
        m.group(1)
        for m in map(dihedral.match, GLYCAM04_DAT.read_text().splitlines())
        if m
    ]
    assert len(comments) > 30
    assert not [c for c in comments if re.match(r"[-+.\d]", c)]


def test_openff_route_leap_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(guest_ff="openff-2.2.1")
    P = paths(cfg)
    with pytest.raises(FileNotFoundError, match="leap_lines.json"):
        param.route_leap_lines(cfg, P)
    P.guest_par_dir.mkdir(parents=True)
    lines = ['addAtomTypes { { "c7" "C" "sp3" } }']
    (P.guest_par_dir / "leap_lines.json").write_text(json.dumps(lines))
    assert leap_inputs(cfg, P).extra_lines == lines
    assert not _protect_water(leap_inputs(cfg, P))


# ── parametrization wiring ───────────────────────────────────────────────────


def _guest_sdf(path, smiles="OCCc1ccccc1"):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    Chem.MolToMolFile(mol, str(path))
    return mol


@needs_antechamber
def test_guest_gaff2_resp_keeps_names_and_types(tmp_path, monkeypatch):
    """gaff2 + resp: antechamber names/types/frcmod of the AM1-BCC route, RESP
    charges spliced in (QM faked)."""
    from paprika.workflows.apr.compose import _antechamber_names_mol2

    mol = _guest_sdf(tmp_path / "g.sdf")
    q = np.linspace(-0.3, 0.3, mol.GetNumAtoms())
    q -= q.mean()
    seen = {}

    def fake_resp(m, work_dir, backend=None, mode="ensemble", n_confs=5, **kw):
        seen.update(mode=mode, n_confs=n_confs, n=m.GetNumAtoms())
        return q

    monkeypatch.setattr(resp, "molecule_resp", fake_resp)
    monkeypatch.setattr(param, "_resp_backend", lambda cfg: None)
    cfg = _cfg(guest_ff="gaff2", guest_charge="resp", resp_conformers=3)
    mol2, frcmod = param.parametrize_guest(
        cfg, None, tmp_path / "g.sdf", tmp_path / "par"
    )
    assert seen == {"mode": "joint", "n_confs": 3, "n": mol.GetNumAtoms()}
    names = mol2_atom_names(_antechamber_names_mol2(tmp_path / "g.sdf", tmp_path, "n"))
    assert mol2_atom_names(mol2) == names
    import parmed as pmd

    s = pmd.load_file(str(mol2))
    np.testing.assert_allclose([a.charge for a in s.atoms], q, atol=2e-6)
    assert {a.type for a in s.atoms} <= {"oh", "ho", "c3", "h1", "hc", "ca", "ha"}
    assert frcmod.is_file()
    assert mol2_net_charge(mol2) == 0


@needs_antechamber
def test_host_frag_resp_splices_into_fragmenter_template(tmp_path, monkeypatch):
    """frag_resp on β-CD: fragmenter GAFF2 template (not the bundled q4md
    file), charges from cyclodextrin_resp in host atom order."""
    import parmed as pmd

    ref_q = np.array([a.charge for a in pmd.load_file(str(Q4MD)).atoms])
    seen = {}

    def fake_cd_resp(host, work_dir, backend=None, mode="ensemble", **kw):
        seen["mode"] = mode
        return ref_q

    monkeypatch.setattr(resp, "cyclodextrin_resp", fake_cd_resp)
    monkeypatch.setattr(param, "_resp_backend", lambda cfg: None)
    host = tmp_path / "host.mol2"
    shutil.copy(Q4MD, host)
    cfg = _cfg(host_charge="joint_resp")
    mol2, frcmod = param.parametrize_host(cfg, None, host, tmp_path / "par")
    assert seen["mode"] == "joint"
    s = pmd.load_file(str(mol2))
    np.testing.assert_allclose([a.charge for a in s.atoms], ref_q, atol=2e-6)
    tpl = tmp_path / "par" / "template" / "host.mol2"
    assert mol2_atom_names(mol2) == mol2_atom_names(tpl)
    assert (
        frcmod.read_text()
        == (tmp_path / "par" / "template" / "host.frcmod").read_text()
    )


def test_overrides_take_precedence_over_routes(tmp_path):
    (tmp_path / "g.mol2").write_text("G\n")
    (tmp_path / "g.frcmod").write_text("F\n")
    cfg = _cfg(
        guest_ff="openff-2.2.1",
        guest_charge="resp",
        guest_mol2="g.mol2",
        guest_frcmod="g.frcmod",
    )
    cfg.config_dir = str(tmp_path)
    mol2, frcmod = param.parametrize_guest(
        cfg, None, tmp_path / "x.sdf", tmp_path / "par"
    )
    assert mol2.read_text() == "G\n" and frcmod.read_text() == "F\n"


@needs_antechamber
@needs_openff
def test_guest_openff_elf10_route(tmp_path, monkeypatch):
    from paprika.workflows.apr.compose import _antechamber_names_mol2

    monkeypatch.chdir(tmp_path)
    _guest_sdf(tmp_path / "g.sdf")
    cfg = _cfg(guest_ff="openff-2.2.1")
    P = paths(cfg)
    mol2, frcmod = param.parametrize_guest(cfg, P, tmp_path / "g.sdf", P.guest_par_dir)
    names = mol2_atom_names(_antechamber_names_mol2(tmp_path / "g.sdf", tmp_path, "n"))
    assert mol2_atom_names(mol2) == names
    lines = param.route_leap_lines(cfg, P)
    assert lines and all(x.startswith("addAtomTypes") for x in lines)
    assert mol2_net_charge(mol2) == 0


# ── config / param CLI ───────────────────────────────────────────────────────


def test_config_cli_writes_ff_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(Q4MD, tmp_path / "host.mol2")
    shutil.copy(CHL, tmp_path / "guest.mol2")
    rc = cli.main(
        [
            "config",
            "--host",
            "host.mol2",
            "--guest",
            "guest.mol2",
            "--guest-resname",
            "CHL",
            "--guest-ff",
            "lipid21",
            "--host-charge",
            "frag_resp",
        ]
    )
    assert rc == 0
    from paprika.workflows.apr.config import load_config

    cfg = load_config(tmp_path / "config.yml")
    assert (cfg.guest_ff, cfg.host_charge) == ("lipid21", "frag_resp")
    assert "fragmenter [frag_resp]" in (tmp_path / "config.yml").read_text()


def test_config_cli_rejects_invalid_ff_combination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(Q4MD, tmp_path / "host.mol2")
    shutil.copy(CHL, tmp_path / "guest.mol2")
    rc = cli.main(
        [
            "config",
            "--host",
            "host.mol2",
            "--guest",
            "guest.mol2",
            "--guest-ff",
            "lipid21",
            "--guest-charge",
            "resp",
        ]
    )
    assert rc == 1 and not (tmp_path / "config.yml").exists()


def test_param_cli_runs_only_parametrization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump({"h1": "C1", "h2": "C2", "h3": "C3"})
    )
    calls = []
    monkeypatch.setattr(param, "stage_param", lambda cfg, P: calls.append(P.root))
    assert cli.main(["param"]) == 0
    assert calls == [tmp_path.resolve()] or calls == [tmp_path]


# ── Fovus ────────────────────────────────────────────────────────────────────


def _project(root, extra=None, host_override=False):
    root.mkdir(parents=True)
    for f in ("host.sdf", "guest.sdf", "complex.pdb"):
        (root / f).write_text("X\n")
    d = {"h1": "C1", "h2": "C2", "h3": "C3", "tags": ["ud"]}
    if host_override:
        (root / "q4md_cd.mol2").write_text("H\n")
        (root / "q4md_cd.frcmod").write_text("F\n")
        d.update(host_mol2="q4md_cd.mol2", host_frcmod="q4md_cd.frcmod")
    d.update(extra or {})
    (root / "config.yml").write_text(yaml.safe_dump(d))
    return root


def _staged(out):
    task = out / "job" / "proj"
    return task, yaml.safe_load((task / "config.yml").read_text())


def test_fovus_default_config_has_no_new_keys(tmp_path):
    proj = _project(tmp_path / "proj")
    task, data = _staged(prepare_job([proj], tmp_path / "out"))
    assert not FF_KEYS & set(data)
    assert "pool_release" not in data
    assert data["extra_leap_lines"] == []
    assert not (task / "glycam04.dat").exists()
    assert set(data) <= set(Config.yaml_keys()) - FF_KEYS - {"pool_release"}


def test_fovus_pins_openff_guest_and_resp_host(tmp_path):
    proj = _project(
        tmp_path / "proj",
        {"guest_ff": "openff-2.2.1", "host_charge": "frag_resp", "resp_conformers": 3},
    )
    with pytest.raises(FovusError, match="param"):
        prepare_job([proj], tmp_path / "out0")
    for which in ("host", "guest"):
        (proj / which).mkdir()
        (proj / which / f"{which}.mol2").write_text(f"{which} mol2\n")
        (proj / which / f"{which}.frcmod").write_text(f"{which} frcmod\n")
    with pytest.raises(FovusError, match="leap_lines.json"):
        prepare_job([proj], tmp_path / "out1")
    lines = ['addAtomTypes { { "c7" "C" "sp3" } }']
    (proj / "guest" / "leap_lines.json").write_text(json.dumps(lines))
    task, data = _staged(prepare_job([proj], tmp_path / "out"))
    assert not FF_KEYS & set(data)
    assert (data["host_mol2"], data["host_frcmod"]) == (
        "host.param.mol2",
        "host.param.frcmod",
    )
    assert (task / "guest.param.mol2").read_text() == "guest mol2\n"
    assert data["extra_leap_lines"] == lines
    cfg = Config.from_yaml(task / "config.yml")
    cfg.validate()
    assert not cfg.has_custom_ff()


def test_fovus_pins_openff_host_and_guest(tmp_path):
    proj = _project(
        tmp_path / "proj",
        {"host_ff": "openff-2.3.0", "guest_ff": "openff-3.0.0-rc1"},
    )
    for which in ("host", "guest"):
        (proj / which).mkdir()
        (proj / which / f"{which}.mol2").write_text(f"{which} mol2\n")
        (proj / which / f"{which}.frcmod").write_text(f"{which} frcmod\n")
    with pytest.raises(FovusError, match="host/leap_lines.json"):
        prepare_job([proj], tmp_path / "out0")
    h_lines = ['addAtomTypes { { "c7" "C" "sp3" } }']
    g_lines = ['addAtomTypes { { "c8" "C" "sp3" } }']
    (proj / "host" / "leap_lines.json").write_text(json.dumps(h_lines))
    (proj / "guest" / "leap_lines.json").write_text(json.dumps(g_lines))
    task, data = _staged(prepare_job([proj], tmp_path / "out"))
    assert not FF_KEYS & set(data)
    assert data["extra_leap_lines"] == h_lines + g_lines
    assert (task / "host.param.mol2").read_text() == "host mol2\n"
    assert (task / "guest.param.mol2").read_text() == "guest mol2\n"


def test_fovus_q4md_cd_glycam_and_water_lines(tmp_path):
    proj = _project(
        tmp_path / "proj",
        {"host_ff": "q4md_cd", "water_model": "opc", "extra_leap_lines": ["# mine"]},
        host_override=True,
    )
    task, data = _staged(prepare_job([proj], tmp_path / "out"))
    assert not FF_KEYS & set(data)
    assert data["host_mol2"] == "q4md_cd.mol2"
    assert (task / "glycam04.dat").read_bytes() == GLYCAM04_DAT.read_bytes()
    assert data["extra_leap_lines"] == param.q4md_cd_leap_lines("/run/glycam04.dat") + [
        "source leaprc.water.opc",
        "# mine",
    ]


def test_restaged_q4md_lines_bring_glycam04(tmp_path):
    """A config already pinned by an earlier staging (as `fovus extend`
    re-stages it) has no FF keys but still references /run/glycam04.dat."""
    proj = _project(
        tmp_path / "proj",
        {"extra_leap_lines": param.q4md_cd_leap_lines("/run/glycam04.dat")},
        host_override=True,
    )
    task, data = _staged(prepare_job([proj], tmp_path / "out"))
    assert (task / "glycam04.dat").is_file()


def test_lipid21_guest_must_be_cholesterol(tmp_path):
    P = paths(_cfg())
    sdf = tmp_path / "g.sdf"
    _guest_sdf(sdf)
    with pytest.raises(ValueError, match="not cholesterol"):
        param.parametrize_guest(_cfg(guest_ff="lipid21"), P, sdf, tmp_path / "a")
    # auto (resname CHL) keeps the historical behaviour: warning only
    mol2, _ = param.parametrize_guest(_cfg(guest_resname="CHL"), P, sdf, tmp_path / "b")
    assert mol2.read_text() == CHL.read_text()
    mol2, _ = param.parametrize_guest(_cfg(guest_ff="lipid21"), P, CHL, tmp_path / "c")
    assert mol2.read_text() == CHL.read_text()

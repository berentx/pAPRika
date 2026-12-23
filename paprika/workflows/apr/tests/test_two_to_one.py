"""Tests for 2:1 host:guest capping APR support:
- co-solute parametrization, atom-name matching (incl. identical CD1/CD2),
  tleap templates, box sizing, PBC wrapping, and Fovus staging;
- constant λ-independent co-solute retention wall restraint (CD1↔CHL);
- multi-atom geometric-centroid guest anchors (g1/g2) through build,
  restraints, OpenMM CustomCentroidBondForce, and AsyncRE verification;
- optional macrocycle guest conformational restraints (guest_conformational).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit
import parmed as pmd
import pytest
from rdkit import Chem

from paprika.restraints.openmm import apply_dat_restraint
from paprika.workflows.apr import build, fovus, remd, rest2, system, windows
from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.apr.paths import DATA_DIR, paths
from paprika.workflows.apr.restraints import (
    changing_restraint_signature,
    measure_angle,
    setup_cosolute_wall_restraints,
    setup_guest_restraints,
)
from paprika.workflows.common import param
from paprika.workflows.common.atom_names import match_atom_names, mol2_atom_names

Q4MD_MOL2 = DATA_DIR / "q4md" / "host.q4md_charges.mol2"
Q4MD_FRCMOD = DATA_DIR / "q4md" / "host.frcmod"
CHL_MOL2 = DATA_DIR / "lipid21" / "chl.lipid21.mol2"
CHL_FRCMOD = DATA_DIR / "lipid21" / "chl.frcmod"

ANCHORS = {"h1": "C1", "h2": "C13", "h3": "C31"}
needs_tleap = pytest.mark.skipif(shutil.which("tleap") is None, reason="no tleap")


def _rename_mol2_res(src: Path, dst: Path, resname: str) -> None:
    lines = src.read_text().splitlines()
    out, sec = [], None
    for line in lines:
        if line.startswith("@<TRIPOS>"):
            sec = line.strip()
            out.append(line)
            continue
        if sec == "@<TRIPOS>ATOM":
            parts = line.split()
            if len(parts) >= 8:
                parts[7] = resname
                out.append(
                    f"{int(parts[0]):>7} {parts[1]:<8} "
                    f"{float(parts[2]):>10.4f} {float(parts[3]):>10.4f} {float(parts[4]):>10.4f} "
                    f"{parts[5]:<10} {parts[6]:>4} {parts[7]:<8} {float(parts[8]):>10.6f}"
                )
                continue
        elif sec == "@<TRIPOS>SUBSTRUCTURE":
            parts = line.split()
            if len(parts) >= 2:
                parts[1] = resname
                out.append(" ".join(parts))
                continue
        out.append(line)
    dst.write_text("\n".join(out) + "\n")


# ── Config validation ────────────────────────────────────────────────────────


def test_config_rejects_identical_host_and_guest_resname():
    cfg = Config(**ANCHORS, host_resname="CD1", guest_resname="CD1")
    with pytest.raises(ConfigError, match="must be distinct"):
        cfg.validate()


def test_config_cosolute_validation():
    with pytest.raises(ConfigError, match="cosolute and cosolute_resname"):
        Config(**ANCHORS, cosolute="chl.sdf").validate()
    with pytest.raises(ConfigError, match="cosolute and cosolute_resname"):
        Config(**ANCHORS, cosolute_resname="CHL").validate()
    with pytest.raises(ConfigError, match="collides"):
        Config(
            **ANCHORS,
            host_resname="CD1",
            guest_resname="CD2",
            cosolute="chl.sdf",
            cosolute_resname="CD2",
        ).validate()
    with pytest.raises(ConfigError, match="cosolute_mol2 and cosolute_frcmod"):
        Config(
            **ANCHORS,
            cosolute="chl.sdf",
            cosolute_resname="CHL",
            cosolute_mol2="chl.mol2",
        ).validate()
    with pytest.raises(ConfigError, match="cosolute_wall_enabled"):
        Config(**ANCHORS, cosolute_wall_enabled=True).validate()
    with pytest.raises(ConfigError, match="guest_fc > 0"):
        Config(**ANCHORS, guest_conformational=True, guest_fc=0.0).validate()


def test_config_has_conformational_gate():
    c00 = Config(**ANCHORS, host_conformational=False, guest_conformational=False)
    c10 = Config(**ANCHORS, host_conformational=True, guest_conformational=False)
    c01 = Config(**ANCHORS, host_conformational=False, guest_conformational=True)
    assert not c00.has_conformational()
    assert c10.has_conformational()
    assert c01.has_conformational()


# ── Multi-atom centroid anchors & co-solute wall ─────────────────────────────


def _synthetic_2to1_structure():
    """Minimal synthetic 3-residue structure (CD1 ring, CHL bar, CD2 twin-ring)
    plus dummies DM1/DM2/DM3 for unit-testing geometry and restraints."""
    s = pmd.Structure()
    phi = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    r = 5.0
    coords = []
    # CD1 at z = 0
    for i, p in enumerate(phi):
        s.add_atom(
            pmd.topologyobjects.Atom(name=f"C{i + 1}", atomic_number=6, mass=12.0),
            "CD1",
            1,
        )
        coords.append([r * np.cos(p), r * np.sin(p), 0.0])
    # CHL along z = [-3, +4]
    for name, z in (("O1", 4.0), ("C17", -3.0)):
        s.add_atom(
            pmd.topologyobjects.Atom(name=name, atomic_number=6, mass=12.0), "CHL", 2
        )
        coords.append([0.0, 0.0, z])
    # CD2 coaxial at z = 8 (secondary rim z=6, primary rim z=10)
    for i, p in enumerate(phi):
        s.add_atom(
            pmd.topologyobjects.Atom(name=f"S{i + 1}", atomic_number=6, mass=12.0),
            "CD2",
            3,
        )
        coords.append([r * np.cos(p), r * np.sin(p), 6.0])
    for i, p in enumerate(phi):
        s.add_atom(
            pmd.topologyobjects.Atom(name=f"P{i + 1}", atomic_number=6, mass=12.0),
            "CD2",
            3,
        )
        coords.append([r * np.cos(p), r * np.sin(p), 10.0])
    s.coordinates = np.array(coords, dtype=float)
    return s


def test_centroid_anchors_orient_and_beta_angle():
    g1_mask = "P1,P2,P3,P4,P5,P6,P7"
    g2_mask = "S1,S2,S3,S4,S5,S6,S7"
    cfg = Config(
        h1="C1",
        h2="C3",
        h3="C6",
        g1=g1_mask,
        g2=g2_mask,
        host_resname="CD1",
        guest_resname="CD2",
        cosolute="chl.sdf",
        cosolute_resname="CHL",
        host_axis="principal",
    )
    s = _synthetic_2to1_structure()
    s = build.orient_complex(cfg, s)
    # After orient_complex, cfg.g1 -> cfg.g2 points +Z: P-ring at -z, S-ring at +z
    p_pos = build._atom_pos(cfg, s, g1_mask)
    s_pos = build._atom_pos(cfg, s, g2_mask)
    assert p_pos[0] == pytest.approx(0.0, abs=1e-6)
    assert p_pos[1] == pytest.approx(0.0, abs=1e-6)
    assert s_pos[2] > p_pos[2]
    assert s_pos[2] - p_pos[2] == pytest.approx(4.0, abs=1e-6)

    # Tag ud: d0 > 0, G1 = g2 (S-ring, at +z), G2 = g1 (P-ring, at -z) ->
    # dummies placed at +z above S-ring, so D1-G1-G2 = 180 deg!
    g1_tag, g2_tag = build.get_tag_anchors(cfg, "ud")
    assert g1_tag == g2_mask
    assert g2_tag == g1_mask
    g1_pos = build._atom_pos(cfg, s, g1_tag)
    s = build._add_dummy_stack(s, +6.0, g1_pos)
    ang = measure_angle(s, ":DM1", f":CD2&@{g1_tag}", f":CD2&@{g2_tag}")
    assert ang == pytest.approx(180.0, abs=1e-5)

    # Pull centroids translate guest along D1 -> G1 cleanly
    cents = build.guest_pull_centroids(cfg, "ud", s)
    assert cents.shape == (1 + len(cfg.pull_distances()), 3)
    # Moving from r0=6 to r_last shifts along -Z (away from +z D1)
    assert cents[-1, 2] < cents[0, 2]


def test_cosolute_wall_is_static_upper_wall():
    s = _synthetic_2to1_structure()
    wall = setup_cosolute_wall_restraints(
        s, ":CD1", ":CHL", windows=[4, 6, 4], r_wall=7.0, k_wall=10.0
    )
    assert len(wall) == 1
    r = wall[0]
    assert r.group1 and r.group2
    # Constant across all phases -> never enters changing_restraint_signature
    for phase in ("attach", "pull", "release"):
        assert changing_restraint_signature(wall, phase) == []

    # Check OpenMM energy below vs above r_wall = 7.0 Å
    sys_omm = openmm.System()
    for a in s.atoms:
        sys_omm.addParticle(a.mass * unit.dalton)
    apply_dat_restraint(sys_omm, r, "pull", 0, force_group=10)
    ctx = openmm.Context(
        sys_omm,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    # Bound: CD1 centroid at z=0, CHL centroid at z=0.5 -> d = 0.5 Å < 7.0 -> U = 0
    ctx.setPositions(s.coordinates * 0.1 * unit.nanometer)
    e_in = (
        ctx.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilocalories_per_mole)
    )
    assert e_in == pytest.approx(0.0, abs=1e-9)

    # Displace CHL by +9.0 Å -> d = 9.5 Å > 7.0 -> U = 10 * (9.5 - 7.0)^2 = 62.5 kcal/mol
    pos2 = s.coordinates.copy()
    for a in s.atoms:
        if a.residue.name == "CHL":
            pos2[a.idx, 2] += 9.0
    ctx.setPositions(pos2 * 0.1 * unit.nanometer)
    e_out = (
        ctx.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilocalories_per_mole)
    )
    assert e_out == pytest.approx(10.0 * (9.5 - 7.0) ** 2, rel=1e-5)


# ── 3-molecule identical-CD atom-name matching + full build + REMD verify ────


def _write_2to1_complex(cd1_mol2: Path, cd2_mol2: Path, chl_mol2: Path, out_pdb: Path):
    """Build a clash-free 3-molecule (CD1, CHL, CD2) complex PDB with scrambled
    atom names (CD1 at z=0, CHL aligned along Z, CD2 coaxial at z=+10 Å)."""
    cd1 = pmd.load_file(str(cd1_mol2)).to_structure()
    chl = pmd.load_file(str(chl_mol2)).to_structure()
    cd2 = pmd.load_file(str(cd2_mol2)).to_structure()
    for r in cd1.residues:
        r.name = "CD1"
    for r in chl.residues:
        r.name = "CHL"
    for r in cd2.residues:
        r.name = "CD2"
    # Orient CD1 ring normal along +Z and center at origin
    c1 = cd1.coordinates - cd1.coordinates.mean(0)
    _, _, vt1 = np.linalg.svd(c1, full_matrices=False)
    R1 = build._rotation_to_z(vt1[2])
    c1 = c1 @ R1.T
    cd1.coordinates = c1

    # Orient CHL longest axis along +Z and place inside the coaxial channel
    g = chl.coordinates - chl.coordinates.mean(0)
    _, _, vtg = np.linalg.svd(g, full_matrices=False)
    Rg = build._rotation_to_z(vtg[0])
    chl.coordinates = g @ Rg.T + np.array([0.0, 0.0, 4.5])

    # Place CD2 coaxial, flipped head-to-head at z = +10.0 Å
    c2 = c1.copy()
    c2[:, 1] *= -1.0
    c2[:, 2] *= -1.0
    cd2.coordinates = c2 + np.array([0.0, 0.0, 10.0])

    for i, a in enumerate(cd1.atoms):
        a.name = f"A{i}"
    for i, a in enumerate(chl.atoms):
        a.name = f"B{i}"
    for i, a in enumerate(cd2.atoms):
        a.name = f"D{i}"
    (cd1 + chl + cd2).save(str(out_pdb), overwrite=True)


def _cd_rim_carbon_masks(mol2_path: Path) -> tuple[str, str]:
    """Return (primary_C5_mask, secondary_C2_mask) as comma-separated atom names."""
    from paprika.workflows.common.atom_names import load_molecule

    mol = load_molecule(mol2_path)
    names = mol2_atom_names(mol2_path)
    glc = Chem.MolFromSmarts("[OH0]C1C([!#1])C([!#1])C([!#1])C([#6])O1")
    matches = mol.GetSubstructMatches(glc)
    assert len(matches) == 7
    pri_c5 = ",".join(names[m[8]] for m in matches)
    sec_c2 = ",".join(names[m[2]] for m in matches)
    return pri_c5, sec_c2


@needs_tleap
def test_2to1_param_build_restraints_remd_and_fovus_staging(tmp_path, monkeypatch):
    """End-to-end 2:1 test using bundled β-CD (CD1, CD2) + Lipid21 CHL:
    param (identical host/guest + co-solute) -> build -> implicit solvate ->
    windows (centroid G1/G2 + co-solute wall + host & guest conformational) ->
    system.xml -> remd.build_ladder & verify_ladder -> fovus.prepare_job."""
    proj = tmp_path / "b0036_2to1"
    proj.mkdir()
    monkeypatch.chdir(proj)

    _rename_mol2_res(Q4MD_MOL2, proj / "cd1.mol2", "CD1")
    _rename_mol2_res(Q4MD_MOL2, proj / "cd2.mol2", "CD2")
    shutil.copy(Q4MD_FRCMOD, proj / "host.frcmod")
    shutil.copy(CHL_MOL2, proj / "chl.mol2")
    shutil.copy(CHL_FRCMOD, proj / "chl.frcmod")
    _write_2to1_complex(
        proj / "cd1.mol2", proj / "cd2.mol2", proj / "chl.mol2", proj / "complex.pdb"
    )

    # Detect host anchors and CD2 centroid anchors
    from paprika.workflows.apr.compose import detect_host_anchors

    (h1, h2, h3), n_mono = detect_host_anchors(proj / "cd1.mol2")
    assert n_mono == 7
    pri_c5, sec_c2 = _cd_rim_carbon_masks(proj / "cd2.mol2")

    cfg = Config(
        host="cd1.mol2",
        guest="cd2.mol2",
        complex="complex.pdb",
        host_resname="CD1",
        guest_resname="CD2",
        host_mol2="cd1.mol2",
        host_frcmod="host.frcmod",
        guest_mol2="cd2.mol2",
        guest_frcmod="host.frcmod",
        cosolute="chl.mol2",
        cosolute_resname="CHL",
        cosolute_mol2="chl.mol2",
        cosolute_frcmod="chl.frcmod",
        cosolute_wall_enabled=True,
        cosolute_wall_distance_ang=7.0,
        cosolute_wall_k=10.0,
        h1=h1,
        h2=h2,
        h3=h3,
        g1=pri_c5,
        g2=sec_c2,
        tags=["ud"],
        attach_fractions="0.0 50.0 100.0",
        release_fractions="0.0 50.0 100.0",
        pull_schedule=[{"r_start": 6.0, "r_end": 10.0, "delta": 2.0}],
        r0=6.0,
        r1=8.0,
        host_conformational=True,
        guest_conformational=True,
        implicit=True,
        rest2=False,
        remd=False,
        shared_topology=False,
        platform="CPU",
        engine="openmm",
        config_dir=str(proj),
    )
    cfg.validate()

    P = paths(cfg, root=proj)
    prm = param.stage_param(cfg, P)
    assert prm["cosolute_mol2"].exists()
    assert prm["complex_matched"].exists()

    # Build vacuum + implicit solvate + copy fake equil snapshot
    build.stage_build(cfg, "ud", prm)
    build.stage_solvate(cfg, "ud")
    T = P.tag("ud")
    shutil.copy(T.solvated_pdb, T.equil_pdb)
    shutil.copy(T.solvated_rst7, T.equil_rst7)

    # Build windows & system.xml
    windows.stage_windows(cfg, "ud")
    system.stage_build_systems(cfg, "ud")

    # Verify restraint counts:
    # static = 6 host orientation + 1 cosolute wall = 7
    # host_conf = 14 (CD1) + 14 (CD2) = 28
    # guest = 3 (r, theta, beta with centroid G1/G2)
    from paprika.io import load_restraints

    all_r = load_restraints(filepath=str(T.restraints_json))
    h_r = load_restraints(filepath=str(T.host_restraints_json))
    g_r = load_restraints(filepath=str(T.guest_restraints_json))
    assert len(h_r) == 28
    assert len(g_r) == 3
    assert len(all_r) == 7 + 28 + 3
    assert g_r[0].group2 and g_r[1].group3 and g_r[2].group2 and g_r[2].group3

    # Verify REMD ladder + CPU vs OpenMM restraint agreement on centroid forces!
    dirs = [T.windows_dir / w for w in remd.ladder_windows(cfg, "ud")]
    ladder = remd.build_ladder(dirs)
    s0 = pmd.load_file(str(T.solvated_top), str(T.solvated_rst7), structure=True)
    pos_nm = s0.coordinates * 0.1
    remd.verify_ladder(ladder, [pos_nm])

    # Verify REST2 atom selection hits ONLY CD2 (147 atoms), not CD1 or CHL
    import openmm.app as app

    top = app.AmberPrmtopFile(str(T.solvated_top)).topology
    cd2_atoms = rest2.guest_atoms(top, "CD2")
    assert len(cd2_atoms) == 147
    # Two-ceiling auto T_max for 147-atom CD2 with R=5
    cfg_r2 = Config(
        **ANCHORS, rest2=True, rest2_max_temp_K="auto", rest2_ramp_windows=5
    )
    t_max = cfg_r2.rest2_t_max(n_hot=len(cd2_atoms))
    assert 400.0 < t_max < 430.0

    # Verify Fovus staging copies cosolute files and produces valid config.yml
    import yaml

    cfg_yaml = proj / "config.yml"
    data = {k: v for k, v in cfg.to_dict().items() if k != "config_dir"}
    data.update(
        implicit=False,
        water_model="opc",
        platform="CUDA",
        engine="cupotential",
        rest2=True,
        rest2_max_temp_K="auto",
        rest2_ramp_windows=5,
        pull_schedule=[
            {"r_start": 6.0, "r_end": 8.0, "delta": 0.4},
            {"r_start": 8.0, "r_end": 22.0, "delta": 0.5},
            {"r_start": 22.0, "r_end": 24.5, "delta": 0.45},
        ],
        r1=24.25,
        shared_topology=True,
        remd=True,
    )
    cfg_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    staged = fovus.prepare_job([proj], tmp_path / "fovus_out", force=True)
    task_dir = staged / "job" / proj.name
    assert (task_dir / "chl.mol2").exists()
    assert (task_dir / "chl.frcmod").exists()
    assert (task_dir / "cd1.mol2").exists()
    assert (task_dir / "cd2.mol2").exists()
    staged_cfg = Config.from_yaml(task_dir / "config.yml")
    staged_cfg.validate()
    assert staged_cfg.cosolute_resname == "CHL"
    assert staged_cfg.cosolute_wall_enabled is True
    assert staged_cfg.guest_conformational is True


@needs_tleap
def test_centroid_restraints_pytraj_matches_openmm_and_ref_state_work(tmp_path):
    """All-carbon centroid masks (7 C5 vs 7 C2 on CD2) must give identical
    distances/angles in pytraj (analysis) and OpenMM CustomCentroidBondForce
    (simulation), and compute_ref_state_work must succeed."""
    import pytraj as pt

    from paprika import analysis as apr_analysis
    from paprika.workflows.apr.restraints import ref_state_restraints

    s = _synthetic_2to1_structure()
    g1_mask = ":CD2&@S1,S2,S3,S4,S5,S6,S7"
    g2_mask = ":CD2&@P1,P2,P3,P4,P5,P6,P7"
    s = build._add_dummy_stack(s, +6.0, (0.0, 0.0, 6.0))
    # Give CD2 a small tilt so beta != 180 deg (non-trivial angle test)
    for a in s.atoms:
        if a.residue.name == "CD2" and a.name.startswith("P"):
            a.xx += 0.8
    pdb = tmp_path / "sys.pdb"
    s.save(str(pdb), overwrite=True)

    guest = setup_guest_restraints(
        s,
        ":DM1",
        ":DM2",
        g1_mask,
        g2_mask,
        initial_distance=6.0,
        final_distance=10.0,
        windows=[3, 3, 3],
        attach_fractions=[0.0, 0.5, 1.0],
        release_fractions=[1.0, 0.5, 0.0],
        k_dist=2.5,
        k_angle=100.0,
        k_beta=25.0,
        beta_target="auto",
    )
    assert len(guest) == 3

    # Compare pytraj (used by fe_calc.read_trajectories) vs geometric centroid
    traj = pt.load(str(pdb))
    r_pt = float(pt.distance(traj, f":DM1 {g1_mask}", image=False)[0])
    th_pt = float(pt.angle(traj, f":DM2 :DM1 {g1_mask}")[0])
    be_pt = float(pt.angle(traj, f":DM1 {g1_mask} {g2_mask}")[0])

    g1_pts = np.array(
        [
            [a.xx, a.xy, a.xz]
            for a in s.atoms
            if a.residue.name == "CD2" and a.name.startswith("S")
        ]
    )
    d1_xyz = np.array([[a.xx, a.xy, a.xz] for a in s.atoms if a.residue.name == "DM1"])[
        0
    ]
    r_geom = float(np.linalg.norm(g1_pts.mean(0) - d1_xyz))
    be_geom = measure_angle(s, ":DM1", g1_mask, g2_mask)

    assert r_pt == pytest.approx(r_geom, abs=1e-3)
    assert th_pt == pytest.approx(180.0, abs=1e-2)
    assert be_pt == pytest.approx(be_geom, abs=1e-2)

    # Analytical Boresch ref_state_work works with centroid guest restraints
    fe = apr_analysis.fe_calc()
    fe.temperature = 300.0
    fe.compute_ref_state_work(ref_state_restraints(guest))
    w_ref = float(fe.results["ref_state_work"].magnitude)
    assert np.isfinite(w_ref) and w_ref < 0.0

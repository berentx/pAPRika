"""RESP solver, grid, equivalences, fragmentation and the AmberTools `resp`
oracle. No QM: ESPs are synthesised from known point charges (+ noise)."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from paprika.workflows.common import resp
from paprika.workflows.common.atom_names import load_molecule
from paprika.workflows.common.param import BUNDLED_Q4MD_MOL2

B = resp.ANGSTROM_TO_BOHR


def _ethanol():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return mol


def _synthetic_esp(mol, xyz, q_true, noise=0.0, seed=0):
    els = [a.GetSymbol() for a in mol.GetAtoms()]
    grid = resp.connolly_grid(xyz, els)
    _, inv_r = resp.design_matrix(xyz * B, grid * B)
    esp = inv_r.T @ q_true
    if noise:
        esp = esp + np.random.default_rng(seed).normal(0, noise, esp.shape)
    return grid, esp


@pytest.fixture(scope="module")
def bcd_monomer():
    host = load_molecule(BUNDLED_Q4MD_MOL2)
    return resp.fragment_cyclodextrin(host)[0]


def test_connolly_grid_is_outside_scaled_vdw():
    mol = _ethanol()
    xyz = mol.GetConformer().GetPositions()
    els = [a.GetSymbol() for a in mol.GetAtoms()]
    grid = resp.connolly_grid(xyz, els)
    r = np.array([resp.BONDI_VDW[e] for e in els])
    d = np.linalg.norm(grid[:, None] - xyz[None], axis=-1)
    assert len(grid) > 300
    assert (d >= 1.4 * r[None] - 1e-9).all()
    assert d.min(axis=1).max() <= 2.0 * r.max() + 1e-9


def test_equivalence_groups_merge_transitively():
    assert resp.normalize_equivalence_groups([[1, 2], [2, 3], [7, 5], [9]]) == [
        [1, 2, 3],
        [5, 7],
    ]


def test_stage_equivalences_of_acetate_and_ethanol():
    acetate = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    s1 = resp.normalize_equivalence_groups(resp.stage1_equivalences(acetate))
    assert s1 == [[2, 3]]  # carboxylate O's; methyl H's are stage 2 only
    eth = _ethanol()
    assert resp.ch2_ch3_atoms(eth) == {0, 1, 3, 4, 5, 6, 7}
    assert sorted(resp.ch2_ch3_h_equivalences(eth)) == [[3, 4, 5], [6, 7]]


def test_unrestrained_fit_recovers_exact_charges():
    mol = _ethanol()
    xyz = mol.GetConformer().GetPositions()
    q_true = np.array([-0.2, 0.15, -0.65, 0.07, 0.07, 0.07, 0.03, 0.03, 0.43])
    q_true -= q_true.mean()
    grid, esp = _synthetic_esp(mol, xyz, q_true)
    fit = resp.fit_resp_stage([xyz * B], [grid * B], [esp], 0.0, restraint_a=0.0)
    np.testing.assert_allclose(fit.charges, q_true, atol=1e-8)
    assert fit.rrms < 1e-8


def test_constraints_are_exact():
    mol = _ethanol()
    xyz = mol.GetConformer().GetPositions()
    q_true = np.linspace(-0.5, 0.5, mol.GetNumAtoms())
    grid, esp = _synthetic_esp(mol, xyz, q_true, noise=1e-3)
    fit = resp.fit_resp_stage(
        [xyz * B],
        [grid * B],
        [esp],
        1.0,
        equivalence_groups=[[3, 4, 5]],
        frozen={2: -0.6},
        group_constraints=[([0, 1], 0.25)],
    )
    q = fit.charges
    assert q.sum() == pytest.approx(1.0, abs=1e-10)
    assert q[0] + q[1] == pytest.approx(0.25, abs=1e-10)
    assert q[2] == pytest.approx(-0.6, abs=1e-10)
    assert q[3] == pytest.approx(q[4], abs=1e-10) == pytest.approx(q[5], abs=1e-10)


def test_joint_fit_of_identical_copies_equals_single_conformer():
    mol = _ethanol()
    xyz = mol.GetConformer().GetPositions()
    q_true = np.linspace(-0.4, 0.4, mol.GetNumAtoms())
    grid, esp = _synthetic_esp(mol, xyz, q_true, noise=2e-3)
    single = resp.fit_two_stage(mol, [xyz], [grid], [esp], 0)
    joint = resp.fit_two_stage(mol, [xyz] * 3, [grid] * 3, [esp] * 3, 0)
    np.testing.assert_allclose(joint.charges, single.charges, atol=1e-9)
    ens, stats = resp.combine_conformers(mol, [xyz] * 2, [grid] * 2, [esp] * 2, 0)
    np.testing.assert_allclose(ens, single.charges, atol=1e-12)
    assert stats["n_conformers"] == 2


def test_fragment_bcd_into_capped_glucose(bcd_monomer):
    host = load_molecule(BUNDLED_Q4MD_MOL2)
    frags = resp.fragment_cyclodextrin(host)
    assert len(frags) == 7
    assert len({f.smiles for f in frags}) == 1
    f = frags[0]
    assert f.charge == 0
    assert len(f.cap_indices) == 9  # CH3 on O1, OCH3 on C4
    assert len(f.host_indices) == 21  # 147 / 7
    capped = Chem.RemoveHs(f.capped)
    assert Chem.rdMolDescriptors.CalcMolFormula(capped) == "C8H16O6"
    for g in frags[1:]:
        m = resp._map_fragment(f, g)
        assert all(m[i] in set(f.cap_indices) for i in g.cap_indices)


def test_cap_constraint_gives_integer_monomer_charge(bcd_monomer):
    f = bcd_monomer
    xyz = f.capped.GetConformer().GetPositions()
    rng = np.random.default_rng(3)
    q_true = rng.normal(0, 0.3, f.capped.GetNumAtoms())
    q_true -= q_true.mean()
    grid, esp = _synthetic_esp(f.capped, xyz, q_true, noise=1e-3)
    fit = resp.fit_two_stage(f.capped, [xyz], [grid], [esp], 0, [(f.cap_indices, 0.0)])
    assert fit.charges[f.cap_indices].sum() == pytest.approx(0.0, abs=1e-10)
    assert fit.charges[f.frag_indices].sum() == pytest.approx(0.0, abs=1e-10)


def test_conformers_keep_the_chair(bcd_monomer):
    f = bcd_monomer
    confs = resp.generate_conformers(
        f.capped,
        3,
        42,
        ref_atoms=f.ring,
        ref_xyz=f.ring_ref_xyz,
        max_ref_rmsd=0.15,
        n_embed=60,
        fold_guard_ring=f.ring,
    )
    assert len(confs) == 3
    for x in confs:
        assert resp.kabsch_rmsd(x[f.ring], f.ring_ref_xyz) <= 0.15


def test_splice_mol2_charges_exact_net(tmp_path):
    data = Path(__file__).parent / "data" / "butyrate.gaff.mol2"
    n = sum(1 for _ in load_molecule(data).GetAtoms())
    q = np.full(n, -1.0 / n) + 1e-7
    out = resp.splice_mol2_charges(data, tmp_path / "x.mol2", q, -1)
    assert out.sum() == pytest.approx(-1.0, abs=1e-9)
    mol = load_molecule(tmp_path / "x.mol2")
    assert mol.GetNumAtoms() == n
    with pytest.raises(ValueError):
        resp.splice_mol2_charges(data, tmp_path / "y.mol2", q[:-1])


def test_esp_cache_is_reused_only_for_the_same_atom_order(tmp_path):
    mol = _ethanol()

    class Fake:
        parallel_gpus = False
        calls = 0

        def compute_esp(self, coords, elements, total_charge, grid, gpu=None):
            Fake.calls += 1
            return np.zeros(len(grid))

    resp.conformer_esps(mol, tmp_path, Fake(), 2, 1, conformer_kwargs={"n_embed": 8})
    assert Fake.calls == 2
    resp.conformer_esps(mol, tmp_path, None, 2, 1)  # cached → no backend needed
    perm = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    with pytest.raises(resp.RespBackendError):
        resp.conformer_esps(perm, tmp_path, None, 2, 1)


def test_backend_selection_errors(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv("PAPRIKA_QUICK_BIN", raising=False)
    monkeypatch.delenv("QUICK_BIN", raising=False)
    assert "QUICK not found" in resp.resp_backend_error("quick")
    assert "unknown" in resp.resp_backend_error("orca")
    monkeypatch.setenv("PAPRIKA_QUICK_BIN", "/opt/quick.cuda")
    assert resp.resp_backend_error("quick") is None
    assert isinstance(resp.get_backend("quick"), resp.QuickBackend)


def test_parse_quick_esp(tmp_path):
    p = tmp_path / "mol.esp"
    p.write_text(
        "ELECTROSTATIC POTENTIAL CALCULATION (ESP) [atomic units]\n"
        "----\n  X  Y  Z  ESP\n  1.0 2.0 3.0 -0.0125\n  0.5 0.5 0.5 0.25\n"
    )
    np.testing.assert_allclose(resp.parse_quick_esp(p, 2), [-0.0125, 0.25])
    with pytest.raises(resp.RespBackendError):
        resp.parse_quick_esp(p, 3)


# ── AmberTools `resp` oracle ─────────────────────────────────────────────────

RESP_BIN = shutil.which("resp")


def _ivary(n, groups, frozen=()):
    """AmberTools ivary flags: -1 frozen, k > 0 equivalent to atom k (1-based,
    an earlier atom), 0 free."""
    flags = [0] * n
    for g in resp.normalize_equivalence_groups(groups):
        if all(i in frozen for i in g):
            continue
        for i in g[1:]:
            flags[i] = g[0] + 1
    for i in frozen:
        flags[i] = -1
    return flags


def _write_resp_inputs(tmp, z, conformers, total, caps, s1_groups, s2_groups, frozen):
    """Stage 1/2 inputs for N copies (nmol = N) of one molecule, with
    Σq_caps = 0 per molecule and every atom equivalenced across molecules."""
    nmol, n = len(conformers), len(z)
    esp_lines = []
    for xyz, grid, esp in conformers:
        esp_lines.append(f"{n:5d}{len(grid):5d}{0:5d}")
        esp_lines += [f"{'':17s}{x:16.7E}{y:16.7E}{w:16.7E}" for x, y, w in xyz * B]
        esp_lines += [
            f" {v:16.7E}{x:16.7E}{y:16.7E}{w:16.7E}"
            for v, (x, y, w) in zip(esp, grid * B)
        ]
    (tmp / "mol.esp").write_text("\n".join(esp_lines) + "\n")

    def deck(name, flags, qwt, iqopt):
        L = [
            name,
            " &cntrl",
            f"  nmol = {nmol}, ihfree = 1, iqopt = {iqopt}, ioutopt = 1,",
            f"  qwt = {qwt:.5f},",
            " &end",
        ]

        def pairs_lines(pairs):
            return [
                "".join(f"{m:5d}{a:5d}" for m, a in pairs[s : s + 8])
                for s in range(0, len(pairs), 8)
            ]

        # resp.F: per molecule weight, title, charge/natom, ivary cards and
        # its charge constraints (blank-terminated); nmol > 1 then reads
        # inter-molecule constraints (blank-terminated) and the
        # inter-molecule equivalence cards (blank-terminated).
        for k in range(nmol):
            L += ["    1.0", f"{name} {k}", f"{total:5d}{n:5d}"]
            L += [f"{zi:5d}{f:5d}" for zi, f in zip(z, flags)]
            L.append(f"{len(caps):5d}{0.0:10.5f}")
            L += pairs_lines([(k + 1, i + 1) for i in caps])
            L.append("")
        if nmol > 1:
            L.append("")
            for i in range(n):
                L.append(f"{nmol:5d}")
                L += pairs_lines([(k + 1, i + 1) for k in range(nmol)])
            L.append("")
        L.append("")
        return "\n".join(L)

    (tmp / "resp1.in").write_text(deck("stage1", _ivary(n, s1_groups), 0.0005, 1))
    (tmp / "resp2.in").write_text(
        deck("stage2", _ivary(n, s2_groups, frozen), 0.001, 2)
    )


def _run_amber_resp(tmp, n):
    for args in (
        ["-i", "resp1.in", "-o", "resp1.out", "-t", "qout1"],
        ["-i", "resp2.in", "-o", "resp2.out", "-q", "qout1", "-t", "qout2"],
    ):
        subprocess.run(
            [RESP_BIN, "-O", *args, "-p", "punch", "-e", "mol.esp"],
            cwd=tmp,
            check=True,
            capture_output=True,
        )
    q1 = np.array((tmp / "qout1").read_text().split(), float)[:n]
    q2 = np.array((tmp / "qout2").read_text().split(), float)[:n]
    return q1, q2


@pytest.mark.skipif(RESP_BIN is None, reason="needs AmberTools resp")
@pytest.mark.parametrize("n_conf", [1, 3])
def test_matches_amber_resp(tmp_path, bcd_monomer, n_conf):
    """Two-stage fit (Σq_caps = 0) equals AmberTools resp; n_conf > 1 is the
    joint multi-conformer fit (nmol = N with inter-molecule equivalence)."""
    f = bcd_monomer
    mol = f.capped
    n = mol.GetNumAtoms()
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    confs = resp.generate_conformers(
        mol, n_conf, 11, ref_atoms=f.ring, ref_xyz=f.ring_ref_xyz, n_embed=40
    )
    rng = np.random.default_rng(5)
    q_true = rng.normal(0, 0.35, n)
    q_true -= q_true.mean()
    data = []
    for k, xyz in enumerate(confs):
        grid, esp = _synthetic_esp(mol, xyz, q_true, noise=3e-3, seed=k)
        data.append((xyz, grid, esp))
    caps = list(f.cap_indices)
    fit = resp.fit_two_stage(
        mol,
        [d[0] for d in data],
        [d[1] for d in data],
        [d[2] for d in data],
        0,
        [(caps, 0.0)],
    )
    ch23 = resp.ch2_ch3_atoms(mol)
    frozen = [i for i in range(n) if i not in ch23]
    _write_resp_inputs(
        tmp_path,
        z,
        data,
        0,
        caps,
        resp.stage1_equivalences(mol),
        resp.stage2_equivalences(mol),
        frozen,
    )
    q1, q2 = _run_amber_resp(tmp_path, n)
    np.testing.assert_allclose(fit.stage1, q1, atol=2e-5)
    np.testing.assert_allclose(fit.charges, q2, atol=2e-5)


# ── Optional QM backends (real HF/6-31G* on water) ───────────────────────────


def _water():
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return mol


@pytest.mark.skipif(
    resp.resp_backend_error("psi4") is not None, reason="psi4 not installed"
)
def test_psi4_water_resp(tmp_path):
    q = resp.molecule_resp(_water(), tmp_path, resp.get_backend("psi4"), n_confs=1)
    assert q.sum() == pytest.approx(0.0, abs=1e-8)
    assert -0.95 < q[0] < -0.6 and q[1] == pytest.approx(q[2], abs=1e-8)


@pytest.mark.skipif(
    os.environ.get("PAPRIKA_TEST_QUICK") != "1"
    or resp.resp_backend_error("quick") is not None,
    reason="set PAPRIKA_TEST_QUICK=1 with QUICK available to run",
)
def test_quick_water_resp(tmp_path):
    q = resp.molecule_resp(_water(), tmp_path, resp.get_backend("quick"), n_confs=1)
    assert q.sum() == pytest.approx(0.0, abs=1e-8)
    assert -0.95 < q[0] < -0.6 and q[1] == pytest.approx(q[2], abs=1e-8)

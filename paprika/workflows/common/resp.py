"""
HF/6-31G* RESP charges: Bayly two-stage restrained ESP fits on multi-conformer
QM electrostatic potentials, for guests (whole molecule) and cyclodextrin
hosts (capped glucopyranose fragments).

Protocol (validated on the 22-host cholesterol/cyclodextrin APR benchmark;
β-CD fragment charges reproduce q4md-CD to 0.05 e RMSD and the solver matches
AmberTools ``resp`` to < 1e-5 e on identical ESP grids):

1. Conformers: ETKDGv3 + MMFF94 (ε = 78.5) minimisation, ring heavy atoms
   kept within an RMSD cut-off of the input pose (⁴C₁ chairs for CD
   monomers), energy window, then max-min heavy-atom RMSD diversity picks.
   CD monomers additionally reject self-folded charged tails.
2. ESP: HF/6-31G* on a 4-shell Connolly/MSK grid (1.4/1.6/1.8/2.0 × Bondi
   radii, 1 pt/Å²) with GPU QUICK (``quick.cuda``, ≥ 26.03) or Psi4.
3. Fit: classic Bayly two-stage RESP. Stage 1 (a = 0.0005, b = 0.1) restrains
   heavy atoms with resonance + topological equivalences of every
   non-CH2/CH3 atom; stage 2 (a = 0.001) refits only aliphatic CH2/CH3 groups
   (all other charges frozen) with their hydrogens equivalenced. Fragment
   caps are constrained to Σq_caps = 0 so every real monomer carries an
   exact integer charge.
4. Conformers are combined either by averaging per-conformer fits
   (``ensemble``, GLYCAM06 protocol) or by one simultaneous fit to all ESPs
   (``joint``, AmberTools ``resp`` nmol = N; better conditioned for buried
   atoms).

Pure numpy/RDKit. The QM backends import their dependencies lazily and raise
:class:`RespBackendError` with an actionable message when unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger("resp")

ANGSTROM_TO_BOHR = 1.8897259886

# Stage restraint weights (Bayly et al. 1993; AmberTools defaults).
RESP_A1, RESP_A2, RESP_B = 0.0005, 0.001, 0.1
RESP_MODES = ("ensemble", "joint")
RESP_BACKENDS = ("auto", "quick", "psi4")
DEFAULT_N_CONFORMERS = 5
DEFAULT_SEED = 42

# Bondi (1964) van der Waals radii (Å).
BONDI_VDW = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "Si": 2.10,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}


class RespBackendError(RuntimeError):
    """A QM backend for RESP is unavailable or failed."""


# ── ESP grid ─────────────────────────────────────────────────────────────────


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    z = 1.0 - (2.0 * i + 1.0) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = 2.0 * np.pi * i / phi
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)


def connolly_grid(
    coords_ang: np.ndarray,
    elements: Sequence[str],
    shells: Tuple[float, ...] = (1.4, 1.6, 1.8, 2.0),
    density: float = 1.0,
) -> np.ndarray:
    """Merz–Singh–Kollman grid (Å): `density` points/Å² on each atom's
    sphere of radius s × r_vdW for every shell factor s, keeping only points
    outside every other atom's sphere at the same scale."""
    pos = np.asarray(coords_ang, dtype=float)
    try:
        radii = np.array([BONDI_VDW[e] for e in elements])
    except KeyError as e:
        raise ValueError(f"no Bondi vdW radius for element {e.args[0]!r}") from None
    points = []
    for s in shells:
        r = radii * s
        for i in range(len(pos)):
            n = max(1, int(round(density * 4.0 * np.pi * r[i] ** 2)))
            pts = _fibonacci_sphere(n) * r[i] + pos[i]
            d2 = ((pts[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
            d2[:, i] = np.inf
            points.append(pts[(d2 >= (r**2)[None, :]).all(axis=1)])
    return np.concatenate(points) if points else np.zeros((0, 3))


# ── Equivalences ─────────────────────────────────────────────────────────────


def normalize_equivalence_groups(groups) -> List[List[int]]:
    """Union-find merge of overlapping groups (transitive equivalence), so the
    constraint matrix has no redundant rows. Singletons are dropped."""
    parent: Dict[int, int] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in groups or ():
        atoms = sorted({int(i) for i in g})
        for a in atoms[1:]:
            ra, rb = find(atoms[0]), find(a)
            if ra != rb:
                parent[ra] = rb
    by_root: Dict[int, List[int]] = {}
    for atom in list(parent):
        by_root.setdefault(find(atom), []).append(atom)
    return sorted(sorted(g) for g in by_root.values() if len(g) >= 2)


def topological_equivalences(mol) -> List[List[int]]:
    """Graph-symmetric atom groups (RDKit canonical ranks, ties kept)."""
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False)
    by_rank: Dict[int, List[int]] = {}
    for i, r in enumerate(ranks):
        by_rank.setdefault(int(r), []).append(i)
    return [g for g in by_rank.values() if len(g) >= 2]


def ch2_ch3_atoms(mol) -> set:
    """Aliphatic sp3 CH2/CH3 carbons and their hydrogens (Bayly stage 2)."""
    out = set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3:
            hs = [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1]
            if len(hs) >= 2:
                out.add(a.GetIdx())
                out.update(hs)
    return out


def ch2_ch3_h_equivalences(mol) -> List[List[int]]:
    groups = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3:
            hs = sorted(n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1)
            if len(hs) >= 2:
                groups.append(hs)
    return groups


_RESONANCE_SMARTS = (
    ("[CX3](=[OX1])[O-X1]", (1, 2)),  # carboxylate
    ("[SX4](=[OX1])(=[OX1])[O-X1]", (1, 2, 3)),  # sulfonate / sulfate
    ("[PX4](=[OX1])([O-X1])[O-X1]", (1, 2, 3)),  # phosphonate dianion
    ("[NX3+](=[OX1])[O-X1]", (1, 2)),  # nitro
)


def resonance_equivalences(mol) -> List[List[int]]:
    groups = []
    for smarts, idx in _RESONANCE_SMARTS:
        for m in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            groups.append(sorted(m[i] for i in idx))
    return groups


def stage1_equivalences(mol) -> List[List[int]]:
    """Resonance groups + topological equivalences among non-CH2/CH3 atoms
    (e.g. NH3+ hydrogens, symmetric branches), as AmberTools respgen does."""
    ch23 = ch2_ch3_atoms(mol)
    groups = list(resonance_equivalences(mol))
    for g in topological_equivalences(mol):
        rest = [i for i in g if i not in ch23]
        if len(rest) >= 2:
            groups.append(sorted(rest))
    return groups


def stage2_equivalences(mol) -> List[List[int]]:
    return (
        stage1_equivalences(mol)
        + ch2_ch3_h_equivalences(mol)
        + topological_equivalences(mol)
    )


# ── Solver ───────────────────────────────────────────────────────────────────


def design_matrix(atoms_bohr: np.ndarray, grid_bohr: np.ndarray):
    """(A, inv_r): A_ij = Σ_p 1/(r_ip r_jp), inv_r_ip = 1/r_ip."""
    r = np.linalg.norm(atoms_bohr[:, None, :] - grid_bohr[None, :, :], axis=-1)
    if np.any(r < 1e-8):
        raise ValueError("an ESP grid point coincides with an atom")
    inv_r = 1.0 / r
    return inv_r @ inv_r.T, inv_r


@dataclass
class StageFit:
    charges: np.ndarray
    rrms: float
    n_iter: int


def _independent_rows(C: np.ndarray, d: np.ndarray):
    keep, cur = [], []
    for i in range(C.shape[0]):
        cand = np.vstack(cur + [C[i]])
        if np.linalg.matrix_rank(cand, tol=1e-10) > len(cur):
            cur.append(C[i])
            keep.append(i)
    return C[keep], d[keep]


def fit_resp_stage(
    coords_bohr: Sequence[np.ndarray],
    grids_bohr: Sequence[np.ndarray],
    esps_au: Sequence[np.ndarray],
    total_charge: float,
    equivalence_groups=(),
    frozen: Optional[Dict[int, float]] = None,
    group_constraints: Sequence[Tuple[Sequence[int], float]] = (),
    restrained_atoms: Optional[Sequence[int]] = None,
    restraint_a: float = RESP_A1,
    restraint_b: float = RESP_B,
    initial_charges: Optional[np.ndarray] = None,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> StageFit:
    """One RESP stage, fitted simultaneously to every conformer's ESP.

    Minimises Σ_conf Σ_p (V_p - Σ_i q_i/r_ip)² + N_conf · a Σ_i∈restrained
    (sqrt(q_i² + b²) - b) subject to total charge, group-sum, frozen-charge and
    equivalence constraints, with Bayly's iteration on the hyperbolic
    restraint. A single conformer is the usual one-molecule RESP; N conformers
    reproduce AmberTools ``resp`` with nmol = N (the restraint is counted once
    per molecule). Positions/grids in Bohr, ESP in Hartree/e.
    """
    n_atoms = coords_bohr[0].shape[0]
    A = np.zeros((n_atoms, n_atoms))
    b = np.zeros(n_atoms)
    inv_rs = []
    for pos, grid, esp in zip(coords_bohr, grids_bohr, esps_au):
        Ac, inv_r = design_matrix(np.asarray(pos, float), np.asarray(grid, float))
        A += Ac
        b += inv_r @ np.asarray(esp, float)
        inv_rs.append(inv_r)

    rows, targets = [np.ones(n_atoms)], [float(total_charge)]
    for atoms, q in group_constraints:
        row = np.zeros(n_atoms)
        row[list(atoms)] = 1.0
        rows.append(row)
        targets.append(float(q))
    frozen = dict(frozen or {})
    for i, q in sorted(frozen.items()):
        row = np.zeros(n_atoms)
        row[i] = 1.0
        rows.append(row)
        targets.append(float(q))
    for g in normalize_equivalence_groups(equivalence_groups):
        if all(i in frozen for i in g):
            continue
        for i, j in zip(g[:-1], g[1:]):
            row = np.zeros(n_atoms)
            row[i], row[j] = 1.0, -1.0
            rows.append(row)
            targets.append(0.0)
    C, d = _independent_rows(np.array(rows), np.array(targets))
    n_c = C.shape[0]

    mask = np.zeros(n_atoms, bool)
    if restrained_atoms is None:
        mask[:] = True
    else:
        mask[list(restrained_atoms)] = True
    mask[list(frozen)] = False
    a_eff = float(restraint_a) * len(coords_bohr)

    M = np.zeros((n_atoms + n_c, n_atoms + n_c))
    M[:n_atoms, n_atoms:] = C.T
    M[n_atoms:, :n_atoms] = C
    rhs = np.concatenate([b, d])
    q = np.zeros(n_atoms) if initial_charges is None else np.array(initial_charges)
    q = q.astype(float)
    it = 0
    for it in range(1, max_iter + 1):
        diag = np.zeros(n_atoms)
        if a_eff > 0:
            diag[mask] = a_eff / np.sqrt(q[mask] ** 2 + restraint_b**2)
        M[:n_atoms, :n_atoms] = A + np.diag(diag)
        q_new = np.linalg.solve(M, rhs)[:n_atoms]
        delta = float(np.max(np.abs(q_new - q)))
        q = q_new
        if delta < tol:
            break

    ss_res = ss_tot = 0.0
    for inv_r, esp in zip(inv_rs, esps_au):
        esp = np.asarray(esp, float)
        ss_res += float(np.sum((inv_r.T @ q - esp) ** 2))
        ss_tot += float(np.sum(esp**2))
    return StageFit(q, float(np.sqrt(ss_res / max(ss_tot, 1e-30))), it)


@dataclass
class RespFit:
    charges: np.ndarray  # final (stage 2) charges, e
    stage1: np.ndarray
    rrms1: float
    rrms2: float


def fit_two_stage(
    mol,
    coords_ang: Sequence[np.ndarray],
    grids_ang: Sequence[np.ndarray],
    esps_au: Sequence[np.ndarray],
    total_charge: int,
    group_constraints: Sequence[Tuple[Sequence[int], float]] = (),
    a1: float = RESP_A1,
    a2: float = RESP_A2,
    b: float = RESP_B,
) -> RespFit:
    """Bayly two-stage RESP of `mol` (RDKit, explicit H, atom order = coords)
    jointly over the given conformer ESPs (one conformer → standard RESP)."""
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    heavy = [i for i in range(len(z)) if z[i] > 1]
    ch23 = ch2_ch3_atoms(mol)
    pos = [np.asarray(x, float) * ANGSTROM_TO_BOHR for x in coords_ang]
    grd = [np.asarray(x, float) * ANGSTROM_TO_BOHR for x in grids_ang]
    s1 = fit_resp_stage(
        pos,
        grd,
        esps_au,
        total_charge,
        equivalence_groups=stage1_equivalences(mol),
        group_constraints=group_constraints,
        restrained_atoms=heavy,
        restraint_a=a1,
        restraint_b=b,
    )
    frozen = {i: float(s1.charges[i]) for i in range(len(z)) if i not in ch23}
    s2 = fit_resp_stage(
        pos,
        grd,
        esps_au,
        total_charge,
        equivalence_groups=stage2_equivalences(mol),
        frozen=frozen,
        group_constraints=group_constraints,
        restrained_atoms=[i for i in ch23 if z[i] > 1],
        restraint_a=a2,
        restraint_b=b,
        initial_charges=s1.charges,
    )
    return RespFit(s2.charges, s1.charges, s1.rrms, s2.rrms)


def combine_conformers(
    mol,
    coords_ang,
    grids_ang,
    esps_au,
    total_charge: int,
    mode: str = "ensemble",
    group_constraints=(),
) -> Tuple[np.ndarray, dict]:
    """RESP charges over several conformers: ``ensemble`` averages the
    per-conformer two-stage fits, ``joint`` fits all ESPs at once. Returns
    (charges, stats)."""
    if mode == "joint":
        fit = fit_two_stage(
            mol, coords_ang, grids_ang, esps_au, total_charge, group_constraints
        )
        return fit.charges, {
            "mode": mode,
            "n_conformers": len(coords_ang),
            "rrms1": fit.rrms1,
            "rrms2": fit.rrms2,
        }
    if mode != "ensemble":
        raise ValueError(f"RESP mode {mode!r} not in {RESP_MODES}")
    fits = [
        fit_two_stage(mol, [x], [g], [e], total_charge, group_constraints)
        for x, g, e in zip(coords_ang, grids_ang, esps_au)
    ]
    q = np.array([f.charges for f in fits])
    return q.mean(axis=0), {
        "mode": mode,
        "n_conformers": len(fits),
        "rrms1": float(np.mean([f.rrms1 for f in fits])),
        "rrms2": float(np.mean([f.rrms2 for f in fits])),
        "mean_conformer_std_e": float(q.std(axis=0).mean()),
    }


# ── QM ESP backends ──────────────────────────────────────────────────────────

QUICK_KEYWORDS = "HF BASIS=6-31G* CUTOFF=1.0E-9 DENSERMS=1.0E-6 DIPOLE ESP_GRID"


def _quick_binary() -> Optional[str]:
    for var in ("PAPRIKA_QUICK_BIN", "QUICK_BIN"):
        if os.environ.get(var):
            return os.environ[var]
    for name in ("quick.cuda", "quick"):
        found = shutil.which(name)
        if found:
            return found
    return None


@dataclass
class QuickBackend:
    """HF/6-31G* ESP with QUICK (>= 26.03, which honours ESP_GRID).

    The binary comes from ``$PAPRIKA_QUICK_BIN`` / ``$QUICK_BIN`` or
    ``quick.cuda`` / ``quick`` on PATH; the basis directory from
    ``$QUICK_BASIS`` (default: ``<binary>/../../basis``, the build layout).
    """

    binary: str
    basis: Optional[str] = None
    keywords: str = QUICK_KEYWORDS
    parallel_gpus: bool = True

    def compute_esp(self, coords, elements, total_charge, grid, gpu=None):
        kw = self.keywords
        if total_charge:
            kw += f" CHARGE={int(total_charge)}"
        env = dict(os.environ)
        basis = self.basis or os.environ.get("QUICK_BASIS")
        if not basis:
            guess = Path(self.binary).resolve().parents[2] / "basis"
            basis = str(guess) if guess.is_dir() else None
        if basis:
            env["QUICK_BASIS"] = basis
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        with tempfile.TemporaryDirectory(prefix="resp_quick_") as tmp:
            tmp = Path(tmp)
            lines = [kw, ""]
            lines += [
                f"{e:<3s} {x:14.7f} {y:14.7f} {z:14.7f}"
                for e, (x, y, z) in zip(elements, coords)
            ]
            lines.append("")
            lines += [f"{x:14.7f} {y:14.7f} {z:14.7f}" for x, y, z in grid]
            (tmp / "mol.in").write_text("\n".join(lines) + "\n")
            proc = subprocess.run(
                [self.binary, "mol.in"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            esp_file = tmp / "mol.esp"
            if proc.returncode != 0 or not esp_file.exists():
                tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
                raise RespBackendError(
                    f"QUICK failed (rc={proc.returncode}"
                    + (
                        ", no .esp: QUICK < 26.03 ignores ESP_GRID"
                        if not proc.returncode
                        else ""
                    )
                    + f"):\n{tail}"
                )
            return parse_quick_esp(esp_file, len(grid))


def parse_quick_esp(path: Path, n_expected: int) -> np.ndarray:
    """ESP column (Hartree/e) of a QUICK .esp file (`X Y Z ESP` rows)."""
    vals = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            row = [float(p) for p in parts]
        except ValueError:
            continue
        vals.append(row[3])
    if len(vals) != n_expected:
        raise RespBackendError(f"{path}: {len(vals)} ESP values, expected {n_expected}")
    return np.array(vals)


@dataclass
class Psi4Backend:
    """HF/6-31G* ESP with Psi4 (in-process, CPU)."""

    n_threads: int = 1
    memory: str = "2 GB"
    parallel_gpus: bool = False

    def compute_esp(self, coords, elements, total_charge, grid, gpu=None):
        import psi4

        psi4.core.be_quiet()
        psi4.set_memory(self.memory)
        psi4.core.set_num_threads(self.n_threads)
        psi4.set_options(
            {
                "basis": "6-31g*",
                "scf_type": "pk",
                "d_convergence": 1e-8,
                "e_convergence": 1e-8,
            }
        )
        # Molecule AND grid in Bohr: GRID_ESP reads grid.dat in the
        # molecule's units.
        pos = np.asarray(coords, float) * ANGSTROM_TO_BOHR
        geom = [f"{int(total_charge)} 1"]
        geom += [
            f"{e} {x:.10f} {y:.10f} {z:.10f}" for e, (x, y, z) in zip(elements, pos)
        ]
        geom += ["units bohr", "no_reorient", "no_com", "symmetry c1"]
        prev = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="resp_psi4_") as tmp:
            os.chdir(tmp)
            try:
                np.savetxt("grid.dat", np.asarray(grid, float) * ANGSTROM_TO_BOHR)
                mol = psi4.geometry("\n".join(geom))
                psi4.set_output_file(os.path.join(tmp, "psi4.out"), False)
                _, wfn = psi4.energy("scf", return_wfn=True, molecule=mol)
                psi4.oeprop(wfn, "GRID_ESP")
                return np.atleast_1d(np.loadtxt("grid_esp.dat"))
            finally:
                os.chdir(prev)


def _psi4_available() -> bool:
    try:
        import psi4  # noqa: F401
    except ImportError:
        return False
    return True


def resp_backend_error(name: str = "auto") -> Optional[str]:
    """None if the RESP QM backend `name` is usable here, else the reason."""
    if name not in RESP_BACKENDS:
        return f"unknown RESP backend {name!r}; valid: {RESP_BACKENDS}"
    quick, psi4_ok = _quick_binary(), _psi4_available()
    if name == "quick" and not quick:
        return "QUICK not found (set $PAPRIKA_QUICK_BIN or put quick.cuda on PATH)"
    if name == "psi4" and not psi4_ok:
        return "psi4 is not importable (conda install -c conda-forge psi4)"
    if name == "auto" and not (quick or psi4_ok):
        return (
            "no HF/6-31G* ESP backend: install QUICK >= 26.03 (set "
            "$PAPRIKA_QUICK_BIN or put quick.cuda on PATH) or psi4"
        )
    return None


def get_backend(name: str = "auto", n_threads: int = 1):
    """QM ESP backend: ``quick`` (GPU, preferred by ``auto``) or ``psi4``."""
    reason = resp_backend_error(name)
    if reason:
        raise RespBackendError(reason)
    if name in ("auto", "quick") and _quick_binary():
        return QuickBackend(_quick_binary())
    return Psi4Backend(n_threads=n_threads)


def compute_esps(
    backend, elements, total_charge, coords_list, grids, gpus=None
) -> List[np.ndarray]:
    """ESP for every conformer; GPU backends run one conformer per GPU."""
    gpus = list(gpus or [None])
    if not getattr(backend, "parallel_gpus", False) or len(gpus) == 1:
        return [
            backend.compute_esp(x, elements, total_charge, g, gpu=gpus[0])
            for x, g in zip(coords_list, grids)
        ]
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [
            ex.submit(
                backend.compute_esp,
                x,
                elements,
                total_charge,
                g,
                gpus[i % len(gpus)],
            )
            for i, (x, g) in enumerate(zip(coords_list, grids))
        ]
        return [f.result() for f in futs]


# ── Conformers ───────────────────────────────────────────────────────────────


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    if np.linalg.det(Vt.T @ U.T) < 0:
        Vt[-1] *= -1
    R = Vt.T @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def _xyz(mol, cid=-1) -> np.ndarray:
    return np.array(mol.GetConformer(cid).GetPositions(), dtype=float)


def _ionic_fold_ok(mol, xyz, ring_atoms) -> bool:
    """Reject self-folded charged substituents (carboxylate O near hydroxyl
    H or the ring; a distal cation near ring hydroxyl O)."""
    coo = [
        i
        for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=[OX1])[O-X1]"))
        for i in (m[1], m[2])
    ]
    oh_o, oh_h = [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 8:
            hs = [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1]
            if hs:
                oh_o.append(a.GetIdx())
                oh_h += hs
    ring = set(ring_atoms)

    def dmin(a, b):
        return np.linalg.norm(xyz[a][:, None] - xyz[b][None], axis=-1).min()

    if coo:
        if oh_h and dmin(coo, oh_h) < 3.5:
            return False
        if dmin(coo, list(ring)) < 3.8:
            return False
    ring_oh = [
        o
        for o in oh_o
        if any(n.GetIdx() in ring for n in mol.GetAtomWithIdx(o).GetNeighbors())
    ]
    if ring_oh:
        dist = Chem.GetDistanceMatrix(mol)
        cat_far, cat_h = [], []
        for a in mol.GetAtoms():
            if a.GetFormalCharge() > 0:
                if min(int(dist[a.GetIdx(), r]) for r in ring) >= 4:
                    cat_far.append(a.GetIdx())
                cat_h += [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1]
        if cat_far and dmin(cat_far, ring_oh) < 3.5:
            return False
        if cat_h and dmin(cat_h, ring_oh) < 2.8:
            return False
    return True


def generate_conformers(
    mol,
    n_confs: int = DEFAULT_N_CONFORMERS,
    seed: int = DEFAULT_SEED,
    ref_atoms: Optional[Sequence[int]] = None,
    ref_xyz: Optional[np.ndarray] = None,
    max_ref_rmsd: float = 0.25,
    n_embed: int = 120,
    energy_window: float = 6.0,
    fold_guard_ring: Optional[Sequence[int]] = None,
) -> List[np.ndarray]:
    """Diverse low-energy conformers (Å, atom order of `mol`).

    ETKDGv3 embeddings minimised with MMFF94 at ε = 78.5 (no gas-phase
    collapse of charged groups); conformers whose `ref_atoms` deviate more
    than `max_ref_rmsd` Å from `ref_xyz` are dropped (keeps the input ring
    puckers), as are self-folded ionic tails when `fold_guard_ring` is
    given. From the conformers within `energy_window` kcal/mol of the
    minimum, picks the lowest then greedily the farthest (heavy-atom RMSD).
    """
    work = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = True
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(work, numConfs=n_embed, params=params))
    if not cids:
        raise RuntimeError("ETKDG could not embed any conformer")
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94")
    if props is not None:
        props.SetMMFFDielectricConstant(78.5)
    cands = []
    for cid in cids:
        e = 0.0
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(work, props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=500)
                e = float(ff.CalcEnergy())
        xyz = _xyz(work, cid)
        if ref_atoms is not None and len(ref_atoms) >= 3:
            if kabsch_rmsd(xyz[list(ref_atoms)], np.asarray(ref_xyz)) > max_ref_rmsd:
                continue
        if fold_guard_ring is not None and not _ionic_fold_ok(
            work, xyz, fold_guard_ring
        ):
            continue
        cands.append((e, cid, xyz))
    if not cands:
        raise RuntimeError("no conformer passed the ring-pucker / self-folding filters")
    cands.sort(key=lambda c: c[0])
    pool = [c for c in cands if c[0] <= cands[0][0] + energy_window]
    if len(pool) < 2 * n_confs:
        pool = cands[: max(4 * n_confs, 20)]
    heavy = [a.GetIdx() for a in work.GetAtoms() if a.GetAtomicNum() > 1]
    chosen = [pool[0]]
    while len(chosen) < min(n_confs, len(pool)):
        best = max(
            (c for c in pool if all(c[1] != s[1] for s in chosen)),
            key=lambda c: min(kabsch_rmsd(c[2][heavy], s[2][heavy]) for s in chosen),
        )
        chosen.append(best)
    if len(chosen) < n_confs:
        logger.warning(
            f"only {len(chosen)} distinct conformers available (asked {n_confs})"
        )
    return [c[2] for c in chosen]


def ring_atoms(mol) -> List[int]:
    """Heavy atoms in rings (their pose is kept from the input)."""
    info = mol.GetRingInfo()
    return sorted(
        {
            i
            for ring in info.AtomRings()
            for i in ring
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        }
    )


# ── ESP cache ────────────────────────────────────────────────────────────────


def _cache_key(smiles: str, charge: int) -> str:
    return hashlib.sha1(f"{smiles}|{charge}".encode()).hexdigest()[:12]


def _signature(mol) -> str:
    """Formal charge, element sequence and bond list: an ESP cache is only
    reused for a molecule with exactly this atom order."""
    bonds = sorted(
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    )
    return json.dumps(
        [Chem.GetFormalCharge(mol), [a.GetSymbol() for a in mol.GetAtoms()], bonds]
    )


def _object_array(items) -> np.ndarray:
    arr = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        arr[i] = np.asarray(x, float)
    return arr


def conformer_esps(
    mol,
    cache_dir: Path,
    backend,
    n_confs: int,
    seed: int,
    gpus=None,
    conformer_kwargs: Optional[dict] = None,
):
    """(coords, grids, esps) for `mol`, from `cache_dir/esp.npz` if it was
    computed for the same atom order (see `_signature`), else generated,
    computed with `backend` and cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "esp.npz"
    charge = Chem.GetFormalCharge(mol)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if str(d["signature"]) == _signature(mol):
            coords = [np.asarray(x, float) for x in d["coords"]]
            logger.info(f"RESP: reusing cached ESP {cache} ({len(coords)} conformers)")
            return (
                coords,
                [np.asarray(x, float) for x in d["grids"]],
                [np.asarray(x, float) for x in d["esps"]],
            )
        logger.warning(f"RESP: ignoring ESP cache for another atom order: {cache}")
    if backend is None:
        raise RespBackendError(f"no cached ESP at {cache} and no QM backend")
    coords = generate_conformers(mol, n_confs, seed, **(conformer_kwargs or {}))
    grids = [connolly_grid(x, elements) for x in coords]
    logger.info(
        f"RESP: HF/6-31G* ESP for {len(coords)} conformers "
        f"({len(elements)} atoms, q={charge:+d}) with {type(backend).__name__}"
    )
    esps = compute_esps(backend, elements, charge, coords, grids, gpus)
    tmp = cache_dir / "esp.tmp.npz"
    np.savez(
        tmp,
        coords=_object_array(coords),
        grids=_object_array(grids),
        esps=_object_array(esps),
        signature=_signature(mol),
    )
    os.replace(tmp, cache)
    return coords, grids, esps


# ── Whole-molecule (guest) RESP ──────────────────────────────────────────────


def molecule_resp(
    mol,
    work_dir: Path,
    backend=None,
    mode: str = "ensemble",
    n_confs: int = DEFAULT_N_CONFORMERS,
    seed: int = DEFAULT_SEED,
    gpus=None,
) -> np.ndarray:
    """Multi-conformer RESP charges of a whole molecule (explicit H, 3D),
    in `mol`'s atom order. Ring heavy atoms keep the input pose (≤ 0.25 Å)."""
    rings = ring_atoms(mol)
    kw = {}
    if len(rings) >= 3 and mol.GetNumConformers():
        kw = {"ref_atoms": rings, "ref_xyz": _xyz(mol)[rings], "max_ref_rmsd": 0.25}
    coords, grids, esps = conformer_esps(
        mol, Path(work_dir), backend, n_confs, seed, gpus, kw
    )
    q, stats = combine_conformers(
        mol, coords, grids, esps, Chem.GetFormalCharge(mol), mode
    )
    (Path(work_dir) / "resp.json").write_text(
        json.dumps({**stats, "charges": q.tolist()}, indent=2)
    )
    logger.info(f"RESP ({mode}): RRMS1={stats['rrms1']:.4f} RRMS2={stats['rrms2']:.4f}")
    return q


# ── Cyclodextrin fragment RESP ───────────────────────────────────────────────

# Glucopyranose with the glycosidic O1 (map 1) of each α-(1→4) linkage; the
# O1–C4' bond to the next monomer is cut (CyclodextrinFragmenter convention).
GLC_SMARTS = (
    "[OH0:1][C@@H]1[C@H]([!#1])[C@@H]([!#1])[C@H]([!#1])[C@@H]([#6])O1",
    "[OH0:1]C1C([!#1])C([!#1])C([!#1])C([#6])O1",
)


@dataclass
class Fragment:
    """A capped monomer: O1 capped with CH3 (O1-CH3), C4 with OCH3."""

    capped: Chem.Mol  # explicit H
    host_indices: List[int]  # host atom index of each real atom
    frag_indices: List[int]  # fragment atom index of each real atom
    cap_indices: List[int]
    ring: List[int]  # pyranose ring atoms (fragment indices)
    ring_ref_xyz: np.ndarray  # their coordinates in the host
    smiles: str
    charge: int


def _clean_smiles(mol) -> str:
    m = Chem.RemoveHs(Chem.Mol(mol))
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
    return Chem.CanonSmiles(Chem.MolToSmiles(m, isomericSmiles=True))


def fragment_cyclodextrin(host) -> List[Fragment]:
    """Cut a cyclodextrin (RDKit, explicit H, 3D) into capped glucopyranose
    monomers."""
    pattern = None
    for sm in GLC_SMARTS:
        p = Chem.MolFromSmarts(sm)
        if host.HasSubstructMatch(p):
            pattern = p
            break
    if pattern is None:
        raise ValueError("host has no glucopyranose monomers to fragment")
    o1_q = next(a.GetIdx() for a in pattern.GetAtoms() if a.GetAtomMapNum() == 1)
    matches = host.GetSubstructMatches(pattern)
    bonds, labels = [], []
    for m in matches:
        o1 = m[o1_q]
        for nb in host.GetAtomWithIdx(o1).GetNeighbors():
            if nb.GetIdx() in m:
                continue
            bond = host.GetBondBetweenAtoms(o1, nb.GetIdx())
            if bond.GetIdx() in bonds:
                continue
            bonds.append(bond.GetIdx())
            labels.append((1, 4) if bond.GetBeginAtomIdx() == o1 else (4, 1))
    if not bonds:
        raise ValueError("no inter-monomer glycosidic bonds found")
    cut = Chem.FragmentOnBonds(host, bonds, dummyLabels=labels)
    xyz = _xyz(host)
    out = []
    for fm, orig in zip(
        Chem.GetMolFrags(cut, asMols=True), Chem.GetMolFrags(cut, asMols=False)
    ):
        rw = Chem.RWMol(fm)
        host_idx, frag_idx, caps = [], [], []
        for a, o in zip(fm.GetAtoms(), orig):
            if a.GetAtomicNum() == 0:
                if a.GetIsotope() == 1:  # replaces the cut O1, on C4 → O-CH3 cap
                    rw.ReplaceAtom(a.GetIdx(), Chem.Atom(8))
                    c = rw.AddAtom(Chem.Atom(6))
                    rw.AddBond(a.GetIdx(), c, Chem.BondType.SINGLE)
                    caps += [a.GetIdx(), c]
                else:  # replaces the next monomer's C4', on O1 → CH3 cap
                    rw.ReplaceAtom(a.GetIdx(), Chem.Atom(6))
                    caps.append(a.GetIdx())
            else:
                host_idx.append(int(o))
                frag_idx.append(a.GetIdx())
        capped = rw.GetMol()
        Chem.SanitizeMol(capped)
        n0 = capped.GetNumAtoms()
        capped = Chem.AddHs(capped, addCoords=True)
        caps += list(range(n0, capped.GetNumAtoms()))
        ring = next(
            (
                list(r)
                for r in capped.GetRingInfo().AtomRings()
                if sorted(capped.GetAtomWithIdx(i).GetAtomicNum() for i in r)
                == [6, 6, 6, 6, 6, 8]
            ),
            None,
        )
        if ring is None:
            raise ValueError("pyranose ring not found in a fragment")
        f2h = dict(zip(frag_idx, host_idx))
        out.append(
            Fragment(
                capped=capped,
                host_indices=host_idx,
                frag_indices=frag_idx,
                cap_indices=sorted(caps),
                ring=ring,
                ring_ref_xyz=xyz[[f2h[i] for i in ring]],
                smiles=_clean_smiles(capped),
                charge=Chem.GetFormalCharge(capped),
            )
        )
    covered = sorted(i for f in out for i in f.host_indices)
    if covered != list(range(host.GetNumAtoms())):
        raise ValueError("fragments do not cover every host atom exactly once")
    return out


def _map_fragment(ref: Fragment, frag: Fragment) -> Tuple[int, ...]:
    """Atom map frag → ref (chirality-aware) that keeps caps on caps."""
    ref_caps = set(ref.cap_indices)
    for m in ref.capped.GetSubstructMatches(
        frag.capped, useChirality=True, uniquify=False, maxMatches=10000
    ):
        if all(m[i] in ref_caps for i in frag.cap_indices):
            return m
    raise RuntimeError(f"cannot map monomer {frag.smiles} onto its reference")


def cyclodextrin_resp(
    host,
    work_dir: Path,
    backend=None,
    mode: str = "ensemble",
    n_confs: int = DEFAULT_N_CONFORMERS,
    seed: int = DEFAULT_SEED,
    gpus=None,
) -> np.ndarray:
    """Fragment-RESP charges for a cyclodextrin host (host atom order).

    Unique capped monomers (canonical SMILES) get multi-conformer ⁴C₁-chair
    HF/6-31G* RESP with Σq_caps = 0 (ESP cached per monomer under
    `work_dir/monomers/<key>/`); the real-atom charges are mapped back onto
    every monomer of the host. The host's charges sum to its formal charge
    up to the fit tolerance.
    """
    work_dir = Path(work_dir)
    frags = fragment_cyclodextrin(host)
    unique: Dict[str, Fragment] = {}
    for f in frags:
        unique.setdefault(f.smiles, f)
    logger.info(
        f"RESP: {len(frags)} monomers, {len(unique)} unique "
        f"({', '.join(f'q={u.charge:+d}' for u in unique.values())})"
    )
    monomer_q: Dict[str, np.ndarray] = {}
    summary = {}
    for smi, ref in unique.items():
        key = _cache_key(smi, ref.charge)
        coords, grids, esps = conformer_esps(
            ref.capped,
            work_dir / "monomers" / key,
            backend,
            n_confs,
            seed,
            gpus,
            {
                "ref_atoms": ref.ring,
                "ref_xyz": ref.ring_ref_xyz,
                "max_ref_rmsd": 0.15,
                "n_embed": 150,
                "fold_guard_ring": ref.ring,
            },
        )
        q, stats = combine_conformers(
            ref.capped,
            coords,
            grids,
            esps,
            ref.charge,
            mode,
            group_constraints=[(ref.cap_indices, 0.0)],
        )
        monomer_q[smi] = q
        summary[key] = {
            "smiles": smi,
            "charge": ref.charge,
            "cap_sum": float(q[ref.cap_indices].sum()),
            **stats,
        }
    q_host = np.full(host.GetNumAtoms(), np.nan)
    for f in frags:
        ref = unique[f.smiles]
        amap = _map_fragment(ref, f)
        q = monomer_q[f.smiles]
        for h, fi in zip(f.host_indices, f.frag_indices):
            q_host[h] = q[amap[fi]]
    if np.isnan(q_host).any():
        raise RuntimeError("some host atoms received no RESP charge")
    (work_dir / "resp.json").write_text(
        json.dumps(
            {"mode": mode, "monomers": summary, "charges": q_host.tolist()}, indent=2
        )
    )
    return q_host


# ── mol2 charge splicing ─────────────────────────────────────────────────────


def splice_mol2_charges(
    src_mol2: Path, dst_mol2: Path, charges, net_charge: Optional[int] = None
) -> np.ndarray:
    """Write `src_mol2` with its partial charges replaced by `charges`
    (atom order of the mol2), keeping names, types, coordinates and bonds.
    Charges are rounded to 6 decimals; with `net_charge` the rounding
    residual is put on the largest-|q| atom so they sum to it exactly."""
    lines = Path(src_mol2).read_text().splitlines()
    rows, in_atoms = [], False
    for i, ln in enumerate(lines):
        if ln.startswith("@<TRIPOS>"):
            in_atoms = ln.startswith("@<TRIPOS>ATOM")
            continue
        if in_atoms and ln.strip():
            rows.append(i)
    q = np.round(np.asarray(charges, float), 6)
    if len(rows) != len(q):
        raise ValueError(f"{src_mol2}: {len(rows)} atoms but {len(q)} charges")
    if net_charge is not None:
        resid = round(float(net_charge) - float(q.sum()), 6)
        if abs(resid) > 1e-3:
            raise ValueError(
                f"charges sum to {q.sum():+.6f}, expected net charge {net_charge:+d}"
            )
        j = int(np.argmax(np.abs(q)))
        q[j] = round(q[j] + resid, 6)
    for k, i in enumerate(rows):
        t = lines[i].split()
        lines[i] = (
            f"{int(t[0]):>7} {t[1]:<8} {float(t[2]):>9.4f} {float(t[3]):>9.4f} "
            f"{float(t[4]):>9.4f} {t[5]:<6} {int(t[6]):>3} {t[7]:<8} {q[k]:>10.6f}"
            + ("".join(f" {x}" for x in t[9:]))
        )
    Path(dst_mol2).write_text("\n".join(lines) + "\n")
    return q

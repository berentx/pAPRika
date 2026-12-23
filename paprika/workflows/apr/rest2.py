"""REST2 ramp: solute tempering of a "hot" region along the pull (no exchange).

(With rest2_ramp_phase: attach the up-ramp is over the attach windows of the
REMD ladder instead: a000 at s = 1 ... p000 at s_min; see Config.)

The hot region is the guest (atoms of cfg.guest_resname) by default; with
``rest2_hot_host: substituents`` it also contains the host's substituent
groups (:func:`host_substituent_atoms`), which are covalently bonded to the
cold host scaffold; with ``rest2_hot_host: all`` it contains every host atom
(cfg.host_resname), so host-host terms scale by s, host-solvent by sqrt(s),
and there is no covalent hot/cold boundary (no boundary terms).

Scaling (s = T0 / T_eff, "hot" = hot-region atom):

* hot charges              q    -> sqrt(s) q
* hot LJ epsilon           eps  -> s eps   (Lorentz-Berthelot: hot-hot LJ
                                            x s, hot-cold x sqrt(s))
* hot-hot exceptions       qq, eps -> s qq, s eps   (1-4 pairs)
* hot-cold exceptions      qq, eps -> sqrt(s) qq, sqrt(s) eps  (1-4 pairs
                           across a covalent hot/cold boundary; exclusions,
                           qq = eps = 0, need nothing)
* torsions (proper and improper PeriodicTorsionForce terms) whose four atoms
  are all hot              k    -> s k
* torsions with hot and cold atoms (across a covalent boundary)
                           k    -> sqrt(s) k

Bonds, angles, the cold atoms (host scaffold, water, ions) and all restraints
are unscaled, so

    U(s) = s U_gg + sqrt(s) U_ge + U_rest                                (1)

(U_gg: hot-hot nonbonded + all-hot torsions, U_ge: hot-cold nonbonded +
boundary torsions; PME self, exclusion, net-charge background and dispersion-
correction terms are bilinear in the charges/epsilons and fit the same form).
For a guest-only hot region there are no boundary terms and the system is
identical to the one built before boundaries were supported.

The scaling is carried by Context global parameters, so one Context can
evaluate U at a neighbouring s:

    rest2_sqrt_s_m1 = sqrt(s) - 1   NonbondedForce particle charge offsets
    rest2_s_m1      = s - 1         particle epsilon + exception offsets
    rest2_s         = s             CustomTorsionForce replacing guest torsions

system.xml holds them at their s = 1 defaults (the physical Hamiltonian) and
the window's s lives in <window>/rest2.json, which the runner applies with
set_scale() right after creating the Context and which analysis reads (never
the config). The defaults must stay at s = 1: OpenMM evaluates the long-range
dispersion correction once, at Context creation, from the parameters with the
DEFAULT offsets, and does not update it on setParameter. With defaults at s = 1
every window shares one Hamiltonian family, H(s) = (1) with the guest's share
of the isotropic LJ tail correction left unscaled, and the finite-difference
dU/ds is exact for it. (Defaults at the window's s would give each window a
different, s-dependent constant that dU/ds cannot see.)

During production dU/ds at the window's s is written for every DCD frame to
<window>/rest2_duds.dat (one value per line, kcal/mol per unit s), kept in step
with production.dcd through checkpoint / resume / truncation / NaN rollback.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import openmm

PARAM_Q = "rest2_sqrt_s_m1"
PARAM_EPS = "rest2_s_m1"
PARAM_TORSION = "rest2_s"
META = "rest2.json"
DUDS = "rest2_duds.dat"
KJ_PER_KCAL = 4.184

# Central-difference step in s. U(s) is (1), so the truncation error of the
# central difference is |U'''| d^2 / 6 = (d^2 / 16) s^-5/2 |U_ge|: ~1e-5 of
# |U_ge| at d = 0.01, s >= 0.5 (well under 0.01 kcal/mol for a guest).
# Round-off is ~eps_E / d, where eps_E is the noise of a potential-energy
# evaluation (deterministic on Reference/CPU; last-bit noise of the PME
# reciprocal sum on CUDA). d = 0.01 keeps both far below the thermal spread
# of dU/ds; test_rest2.py checks the derivative against (1) analytically.
DELTA = 0.01

TORSION_EXPR = f"{PARAM_TORSION}*k*(1+cos(n*theta-theta0))"
BOUNDARY_TORSION_EXPR = f"sqrt({PARAM_TORSION})*k*(1+cos(n*theta-theta0))"
HOT_HOST_RULES = ("none", "substituents", "all")


class Rest2Error(RuntimeError):
    pass


# ── System construction ──────────────────────────────────────────────────────


def guest_atoms(topology, resname: str) -> list[int]:
    atoms = [a.index for a in topology.atoms() if a.residue.name == resname]
    if not atoms:
        raise Rest2Error(f"no atoms with residue name {resname!r} (guest)")
    return atoms


def _pyranose_rings(adj: dict, elem: dict, atoms: set) -> list[tuple]:
    """6-membered rings of exactly 5 C + 1 O within `atoms` (bond graph)."""
    rings = set()
    for a in atoms:
        if elem[a] != "O":
            continue
        # paths O - c1 - c2 - c3 - c4 - c5 - O through carbons only
        stack = [(a, (a,))]
        while stack:
            cur, path = stack.pop()
            if len(path) == 6:
                if a in adj[cur]:
                    rings.add(tuple(sorted(path)))
                continue
            for nb in adj[cur]:
                if nb in path or nb not in atoms or elem[nb] != "C":
                    continue
                stack.append((nb, path + (nb,)))
    return sorted(rings)


def host_substituent_atoms(topology, resname: str) -> list[int]:
    """Host atoms that are not part of a glucopyranose unit, by a bond-graph
    rule (no atom names or indices):

    core = every pyranose ring (6-ring of 5 C + 1 O: C1-C5, O5) + every
    exocyclic carbon bonded to a ring carbon (C6) + every oxygen bonded to a
    ring carbon or to such a C6 (O1/O4 glycosidic, O2, O3, O6) + hydrogens
    bonded to core atoms. Substituents = all other host atoms, i.e. each
    substituent group starts at the first atom beyond the glucose oxygen
    (or carbon) it is attached to; that linking O stays in the core (cold).

    For a native CD the result is empty. Raises if the host has no
    pyranose ring."""
    host = [a for a in topology.atoms() if a.residue.name == resname]
    if not host:
        raise Rest2Error(f"no atoms with residue name {resname!r} (host)")
    hset = {a.index for a in host}
    elem = {a.index: (a.element.symbol if a.element is not None else "?") for a in host}
    adj = {i: set() for i in hset}
    for b in topology.bonds():
        i, j = b[0].index, b[1].index
        if i in hset and j in hset:
            adj[i].add(j)
            adj[j].add(i)
    rings = _pyranose_rings(adj, elem, hset)
    if not rings:
        raise Rest2Error(f"host {resname!r}: no pyranose (5 C + 1 O) ring found")
    ring_atoms = {i for r in rings for i in r}
    ring_c = {i for i in ring_atoms if elem[i] == "C"}
    core = set(ring_atoms)
    c6 = {n for c in ring_c for n in adj[c] if n not in ring_atoms and elem[n] == "C"}
    core |= c6
    core |= {n for c in ring_c | c6 for n in adj[c] if elem[n] == "O"}
    core |= {n for c in list(core) for n in adj[c] if elem[n] == "H"}
    return sorted(hset - core)


def host_atoms(topology, resname: str) -> list[int]:
    """Every atom of the host (residue name `resname`)."""
    atoms = [a.index for a in topology.atoms() if a.residue.name == resname]
    if not atoms:
        raise Rest2Error(f"no atoms with residue name {resname!r} (host)")
    return atoms


def hot_atoms(
    topology, guest_resname: str, host_resname: str = None, hot_host: str = "none"
) -> list[int]:
    """REST2 hot region: the guest, plus the host substituent groups when
    `hot_host` is ``"substituents"``, or the whole host when it is
    ``"all"``."""  # fmt: skip
    if hot_host not in HOT_HOST_RULES:
        raise Rest2Error(f"rest2_hot_host {hot_host!r} not in {HOT_HOST_RULES}")
    atoms = guest_atoms(topology, guest_resname)
    if hot_host == "all":
        if host_resname == guest_resname:
            raise Rest2Error("rest2_hot_host: all needs host_resname != guest_resname")
        return sorted(set(atoms) | set(host_atoms(topology, host_resname)))
    if hot_host == "substituents":
        sub = host_substituent_atoms(topology, host_resname)
        if not sub:
            raise Rest2Error(
                f"rest2_hot_host: substituents but host {host_resname!r} has no "
                f"substituent atoms (native cyclodextrin?)"
            )
        atoms = sorted(set(atoms) | set(sub))
    return atoms


def cfg_hot_atoms(cfg, topology) -> list[int]:
    """:func:`hot_atoms` for a workflow Config."""
    return hot_atoms(
        topology,
        cfg.guest_resname,
        cfg.host_resname,
        getattr(cfg, "rest2_hot_host", "none"),
    )


def _nonbonded(system) -> openmm.NonbondedForce:
    nbs = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(nbs) != 1:
        raise Rest2Error(f"expected exactly one NonbondedForce, found {len(nbs)}")
    return nbs[0]


def apply_rest2(system, guest: list[int]) -> dict:
    """Add the REST2 parameter offsets and the scaled guest-torsion force to
    `system`, all at their s = 1 defaults (see module docstring). Returns
    counts of scaled terms."""
    gset = set(int(i) for i in guest)
    nb = _nonbonded(system)
    nb.addGlobalParameter(PARAM_Q, 0.0)
    nb.addGlobalParameter(PARAM_EPS, 0.0)
    n_q = n_eps = 0
    for i in sorted(gset):
        q, _sig, eps = nb.getParticleParameters(i)
        q = q.value_in_unit(openmm.unit.elementary_charge)
        eps = eps.value_in_unit(openmm.unit.kilojoule_per_mole)
        if q != 0.0:
            nb.addParticleParameterOffset(PARAM_Q, i, q, 0.0, 0.0)
            n_q += 1
        if eps != 0.0:
            nb.addParticleParameterOffset(PARAM_EPS, i, 0.0, 0.0, eps)
            n_eps += 1
    n_exc = n_bexc = 0
    for k in range(nb.getNumExceptions()):
        i, j, qq, _sig, eps = nb.getExceptionParameters(k)
        qq = qq.value_in_unit(openmm.unit.elementary_charge**2)
        eps = eps.value_in_unit(openmm.unit.kilojoule_per_mole)
        if qq == 0.0 and eps == 0.0:
            continue
        inside = (i in gset) + (j in gset)
        if inside == 1:
            # 1-4 pair across a covalent hot/cold boundary: sqrt(s), like
            # every other hot-cold interaction.
            nb.addExceptionParameterOffset(PARAM_Q, k, qq, 0.0, eps)
            n_bexc += 1
        if inside == 2:
            nb.addExceptionParameterOffset(PARAM_EPS, k, qq, 0.0, eps)
            n_exc += 1

    def _custom(expr):
        f = openmm.CustomTorsionForce(expr)
        f.addGlobalParameter(PARAM_TORSION, 1.0)
        for name in ("n", "theta0", "k"):
            f.addPerTorsionParameter(name)
        return f

    tors = _custom(TORSION_EXPR)  # all four atoms hot: x s
    btors = _custom(BOUNDARY_TORSION_EXPR)  # hot and cold atoms: x sqrt(s)
    group = bgroup = None
    for f in system.getForces():
        if not isinstance(f, openmm.PeriodicTorsionForce):
            continue
        for t in range(f.getNumTorsions()):
            a, b, c, d, per, phase, k = f.getTorsionParameters(t)
            n_in = len({a, b, c, d} & gset)
            if n_in == 0:
                continue
            k_val = k.value_in_unit(openmm.unit.kilojoule_per_mole)
            if k_val == 0.0:
                continue
            target = tors if {a, b, c, d} <= gset else btors
            target.addTorsion(
                a, b, c, d, [float(per), phase.value_in_unit(openmm.unit.radian), k_val]
            )
            f.setTorsionParameters(t, a, b, c, d, per, phase, 0.0)
            if target is tors:
                group = f.getForceGroup()
            else:
                bgroup = f.getForceGroup()
    if tors.getNumTorsions():
        tors.setForceGroup(group)
        tors.setName("Rest2GuestTorsions")
        system.addForce(tors)
    if btors.getNumTorsions():
        btors.setForceGroup(bgroup)
        btors.setName("Rest2BoundaryTorsions")
        system.addForce(btors)
    counts = {"charges": n_q, "epsilons": n_eps, "exceptions": n_exc,
              "torsions": tors.getNumTorsions()}  # fmt: skip
    if n_bexc or btors.getNumTorsions():
        counts["boundary_exceptions"] = n_bexc
        counts["boundary_torsions"] = btors.getNumTorsions()
    return counts


# ── Context helpers ──────────────────────────────────────────────────────────


def set_scale(context, s: float) -> None:
    if not 0.0 < s <= 1.5:
        raise Rest2Error(f"REST2 scale s={s} out of range")
    context.setParameter(PARAM_Q, math.sqrt(s) - 1.0)
    context.setParameter(PARAM_EPS, s - 1.0)
    if PARAM_TORSION in context.getParameters():
        context.setParameter(PARAM_TORSION, s)


def get_scale(context) -> float:
    return float(context.getParameter(PARAM_EPS)) + 1.0


def has_rest2(system) -> bool:
    nbs = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(nbs) != 1:
        return False
    nb = nbs[0]
    names = {nb.getGlobalParameterName(i) for i in range(nb.getNumGlobalParameters())}
    return PARAM_EPS in names


def _energy_kj(context) -> float:
    st = context.getState(getEnergy=True)
    return st.getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)


def duds(context, s: float, delta: float = DELTA) -> float:
    """dU/ds (kJ/mol) at the current positions by a central difference in s;
    the Context is left at scale `s`."""
    if s - delta <= 0.0:
        raise Rest2Error(f"delta {delta} too large for s={s}")
    try:
        set_scale(context, s + delta)
        up = _energy_kj(context)
        set_scale(context, s - delta)
        down = _energy_kj(context)
    finally:
        set_scale(context, s)
    return (up - down) / (2.0 * delta)


class Rest2Reporter:
    """Writes dU/ds (kcal/mol) at every `interval` steps to `path`, aligned with
    a DCDReporter of the same interval."""

    def __init__(self, path: Path, interval: int, s: float, delta: float, append):
        self._path = Path(path)
        self._interval = int(interval)
        self._s = float(s)
        self._delta = float(delta)
        self._out = open(self._path, "a" if append else "w")

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, False, False, False, False)

    def report(self, simulation, state):
        v = duds(simulation.context, self._s, self._delta) / KJ_PER_KCAL
        if not np.isfinite(v):
            raise openmm.OpenMMException(f"REST2 dU/ds is NaN/inf ({v})")
        self._out.write(f"{v:.8f}\n")
        self._out.flush()

    def sync(self) -> None:
        self._out.flush()
        os.fsync(self._out.fileno())

    def close(self) -> None:
        if not self._out.closed:
            self._out.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ── Window metadata and dU/ds files ──────────────────────────────────────────


def write_meta(
    window_dir: Path, s: float, t0: float, counts: dict, hot_region: dict = None
) -> None:
    from ..common.openmm_run import atomic_write_text

    meta = {
        "s": float(s),
        "T0_K": float(t0),
        "T_eff_K": float(t0) / float(s),
        "delta": DELTA,
        "duds_file": DUDS,
        "duds_units": "kcal/mol per unit s",
        "scaled_terms": counts,
    }
    if hot_region is not None:
        meta["hot_region"] = hot_region
    atomic_write_text(Path(window_dir) / META, json.dumps(meta, indent=1) + "\n")


def read_meta(window_dir: Path) -> dict | None:
    p = Path(window_dir) / META
    if not p.exists():
        return None
    return json.loads(p.read_text())


def duds_count(window_dir: Path) -> int:
    """Complete (newline-terminated) dU/ds records on disk."""
    p = Path(window_dir) / DUDS
    if not p.exists():
        return 0
    data = p.read_bytes()
    return data.count(b"\n")


def truncate_duds(window_dir: Path, n: int) -> None:
    """Keep the first `n` complete records (drops a partial last line)."""
    from ..common.openmm_run import atomic_write_text

    p = Path(window_dir) / DUDS
    have = duds_count(window_dir)
    if n > have:
        raise Rest2Error(f"{p}: cannot truncate to {n} > {have} records")
    lines = p.read_text().split("\n")[:n]
    atomic_write_text(p, "".join(line + "\n" for line in lines))


def load_duds(window_dir: Path) -> np.ndarray:
    p = Path(window_dir) / DUDS
    if not p.exists():
        raise Rest2Error(f"{p} missing: REST2 window has no dU/ds data")
    n = duds_count(window_dir)
    vals = p.read_text().split("\n")[:n]
    return np.array([float(v) for v in vals], dtype=float)


# ── Analysis ─────────────────────────────────────────────────────────────────


def _block_sem(x: np.ndarray) -> float:
    """paprika's blocking SEM (same estimator as its ti-block)."""
    from paprika.analysis import get_block_sem, get_nearest_max

    n = get_nearest_max(len(x))
    return float(get_block_sem(x[:n]))


def trapezoid_weights(s: np.ndarray) -> np.ndarray:
    """w such that sum(w * g) is the trapezoid integral of g over s."""
    s = np.asarray(s, dtype=float)
    w = np.zeros_like(s)
    ds = np.diff(s)
    w[:-1] += ds / 2.0
    w[1:] += ds / 2.0
    return w


def rest2_work(windows_dir: Path, pull_windows: list[str], frames=None) -> dict:
    """W_rest2 = integral of <dU/ds> ds over the given REST2 windows in ladder
    order (pull windows, or attach + pull with rest2_ramp_phase: attach;
    bound -> unbound), kcal/mol, with its SEM from blocked per-window SEMs
    propagated through the trapezoid weights.

    `frames(window_dir) -> int` (optional) gives the trajectory frame count,
    which the dU/ds record count must equal."""
    windows_dir = Path(windows_dir)
    s, mean, sem, n = [], [], [], []
    for w in pull_windows:
        d = windows_dir / w
        meta = read_meta(d)
        if meta is None:
            raise Rest2Error(f"{d}: no {META} — not a REST2 window (rebuild?)")
        x = load_duds(d)
        if frames is not None:
            nf = frames(d)
            if nf != len(x):
                raise Rest2Error(
                    f"{d}: {len(x)} dU/ds records but {nf} trajectory frames"
                )
        if len(x) < 4:
            raise Rest2Error(f"{d}: only {len(x)} dU/ds records")
        s.append(float(meta["s"]))
        mean.append(float(np.mean(x)))
        sem.append(_block_sem(x))
        n.append(len(x))
    w = trapezoid_weights(np.array(s))
    W = float(np.dot(w, mean))
    sem_w = float(np.sqrt(np.sum((w * np.array(sem)) ** 2)))
    return {
        "W": W,
        "sem": sem_w,
        "windows": list(pull_windows),
        "s": s,
        "mean_duds": mean,
        "sem_duds": sem,
        "n_frames": n,
        "weights": w.tolist(),
    }

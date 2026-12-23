"""Asynchronous Hamiltonian replica exchange (AsyncRE) over attach + pull.

One replica per window of the tag's attach + pull ladder (exactly
``create_window_list(guest_restraints)`` minus release: with continuous APR
the last attach window is omitted and p000 is the λ = 1 attach endpoint). All
ladder windows share one topology (``shared_topology``), so they differ only
in restraint parameters and, with ``rest2: true``, the guest REST2 scale.

Single source of truth
    The template System and the per-state parameter table are built by
    deserializing and diffing every ladder window's ``system.xml``: all
    non-restraint forces must be identical (attach windows are compared after
    adding the REST2 terms at s = 1), restraint forces (groups 10-13) must have
    the same atoms and expressions, and any restraint whose parameters differ
    between windows (or that exists only in some, like the attach-only wall)
    is rewritten with Context global parameters ``remd<n>_*`` (an ``_on`` gate
    plus its force constant and target). State k therefore is exactly window
    k's Hamiltonian; :func:`verify_ladder` re-checks that numerically.

Exchange energies
    u(x, j) = β [U_restr^j(x) + s_j U_gg(x) + sqrt(s_j) U_ge(x)] (+ terms common
    to every state, which cancel). U_restr^j is evaluated analytically on the
    CPU from the replica's coordinates (:func:`restraint_energies`); U_gg and
    U_ge come from three potential-energy probes at fixed REST2 scales on the
    worker (U(s) is exactly linear in s and sqrt(s), see rest2.py), which also
    give dU/ds at the window's s for rest2_duds.dat.

Scheduling (coordinator, :class:`AsyncRE`)
    At most min(M_pool, max(1, K // 2)) replicas run at once; the rest are
    idle. After every finished cycle the idle replicas attempt alternating
    even/odd adjacent swaps plus random-pair swaps (Metropolis on the reduced
    potential matrix). Idle states are dispatched lowest-completion-first
    (state metadata only), and states that reach their frame target leave the
    dispatch / exchange set.

Files (per window, compatible with the non-REMD runner)
    A frame (and a dU/ds record for REST2 windows) is written every
    FRAME_PS / remd_cycle_ps cycles of that state; the worker truncates
    production.dcd / rest2_duds.dat to the frame it expects before appending,
    and writes production.chk (DCD → dU/ds → fsync → checkpoint) every
    checkpoint_ps and at completion, so `run` with remd on or off resumes from
    the same files. Diagnostics: <tag>/windows/remd/remd_{state,summary}.json.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit

from . import rest2
from .config import FRAME_PS, Config
from .paths import paths

logger = logging.getLogger("remd")

RESTRAINT_GROUPS = (10, 11, 12, 13)
KB_KJ_PER_MOL_K = 0.0083144626181532
KJ_PER_KCAL = 4.184
ACCEPT_WARN = 0.15
REMD_DIR = "remd"
STATE_JSON = "remd_state.json"
SUMMARY_JSON = "remd_summary.json"
TEMPLATE_XML = "template.xml"
STATE_SAVE_S = 60.0
# Rebuild a cuPotential Context when a replica box side exceeds the box it was
# created for by this factor (its envelope is DefaultNPTBoxSafety = 1.15 x).
ENVELOPE_REBUILD = 1.08
# Any velocity component above this (nm/ps) counts as a blown-up cycle.
MAX_SPEED_NM_PS = 100.0
WORKER_POLL_S = 5.0
WORKER_START_TIMEOUT_S = 900.0


class RemdError(RuntimeError):
    pass


# ── Ladder ───────────────────────────────────────────────────────────────────


def ladder_windows(cfg: Config, tag: str, guest_restraints=None) -> list[str]:
    """Attach + pull windows of `tag` in ladder order, strictly from
    create_window_list(guest_restraints). Attach windows are dropped when the
    tag consumes another tag's attach phase (share_phases)."""
    from paprika.io import load_restraints
    from paprika.restraints.restraints import create_window_list

    from .run import _is_shared_window

    if guest_restraints is None:
        T = paths(cfg).tag(tag)
        guest_restraints = load_restraints(filepath=str(T.guest_restraints_json))
    out = []
    for w in create_window_list(guest_restraints):
        if w[0] not in "ap":
            continue
        if _is_shared_window(cfg, tag, w)[0]:
            continue
        out.append(w)
    return out


# ── Template and state table ─────────────────────────────────────────────────


@dataclass
class Term:
    """A restraint that varies across states: CV kind ('distance', 'angle',
    'torsion'), mode ('harmonic', 'upper', 'lower'), atom groups (centroids
    with weights; single atoms are 1-atom groups) and per-state force constant
    k (kJ/mol/nm² or kJ/mol/rad²), target t (nm / rad) and on/off gate."""

    kind: str
    mode: str
    groups: list
    weights: list
    k: np.ndarray
    t: np.ndarray
    on: np.ndarray
    prefix: str = ""


@dataclass
class Ladder:
    windows: list
    dirs: list
    template_xml: str
    params: list  # per state {global name: value}
    s: np.ndarray  # REST2 scale per state (1 for non-REST2 windows)
    rest2_window: list  # window has rest2.json
    has_rest2: bool  # template carries REST2 terms
    terms: list = field(default_factory=list)
    n_particles: int = 0

    @property
    def n_states(self) -> int:
        return len(self.windows)

    def probes(self) -> list | None:
        """Fixed REST2 probe scales (1, mid, s_min) when any state is scaled."""
        if not self.has_rest2:
            return None
        s_min = float(np.min(self.s))
        if s_min >= 1.0 - 1e-12:
            return None
        return [1.0, 0.5 * (1.0 + s_min), s_min]


def _keyed(system) -> dict:
    out, counts = {}, {}
    for f in system.getForces():
        key0 = (int(f.getForceGroup()), type(f).__name__)
        n = counts.get(key0, 0)
        counts[key0] = n + 1
        out[key0 + (n,)] = f
    return out


def _clone(obj):
    return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(obj))


def _num(x) -> float:
    return (
        float(x.value_in_unit_system(unit.md_unit_system))
        if unit.is_quantity(x)
        else float(x)
    )


def _restraint_info(f) -> dict:
    """Structure + per-term parameters of a single-term restraint force."""
    cls = type(f).__name__
    if f.getNumGlobalParameters():
        raise RemdError(f"restraint {cls} with global parameters is not supported")
    if cls == "CustomBondForce":
        n, npar = f.getNumBonds(), f.getNumPerBondParameters()
        pn = [f.getPerBondParameterName(i) for i in range(npar)]
        if n != 1:
            raise RemdError(f"{cls} with {n} terms (expected 1)")
        *atoms, par = f.getBondParameters(0)
        groups, weights = [[int(a)] for a in atoms], [[1.0] for _ in atoms]
    elif cls == "CustomAngleForce":
        n, npar = f.getNumAngles(), f.getNumPerAngleParameters()
        pn = [f.getPerAngleParameterName(i) for i in range(npar)]
        if n != 1:
            raise RemdError(f"{cls} with {n} terms (expected 1)")
        *atoms, par = f.getAngleParameters(0)
        groups, weights = [[int(a)] for a in atoms], [[1.0] for _ in atoms]
    elif cls == "CustomTorsionForce":
        n, npar = f.getNumTorsions(), f.getNumPerTorsionParameters()
        pn = [f.getPerTorsionParameterName(i) for i in range(npar)]
        if n != 1:
            raise RemdError(f"{cls} with {n} terms (expected 1)")
        *atoms, par = f.getTorsionParameters(0)
        groups, weights = [[int(a)] for a in atoms], [[1.0] for _ in atoms]
    elif cls == "CustomCentroidBondForce":
        n, npar = f.getNumBonds(), f.getNumPerBondParameters()
        pn = [f.getPerBondParameterName(i) for i in range(npar)]
        if n != 1:
            raise RemdError(f"{cls} with {n} terms (expected 1)")
        gidx, par = f.getBondParameters(0)
        groups, weights = [], []
        for g in gidx:
            atoms, w = f.getGroupParameters(int(g))
            if len(w) == 0:
                raise RemdError("mass-weighted centroid restraints are not supported")
            groups.append([int(a) for a in atoms])
            weights.append([float(x) for x in w])
    else:
        raise RemdError(f"unsupported restraint force {cls}")
    return {
        "cls": cls,
        "expr": f.getEnergyFunction(),
        "pbc": bool(f.usesPeriodicBoundaryConditions()),
        "groups": groups,
        "weights": weights,
        "pnames": pn,
        "params": [float(p) for p in par],
    }


def _structure_sig(info: dict):
    return (
        info["cls"],
        info["expr"],
        info["pbc"],
        json.dumps(info["groups"]),
        json.dumps(info["weights"]),
        tuple(info["pnames"]),
    )


_PI = repr(np.pi)
_KIND_PARAMS = {
    "distance": ("r", "k_bond", "r_0"),
    "angle": ("theta", "k_angle", "theta_0"),
    "torsion": ("theta", "k_torsion", "theta_0"),
}


def _harmonic_text(kind: str) -> str:
    x, k, x0 = _KIND_PARAMS[kind]
    if kind == "torsion":
        return (
            f"{k}*min(min(abs({x}-{x0}),abs({x}-{x0}+2*{_PI})),"
            f"abs({x}-{x0}-2*{_PI}))^2"
        )
    return f"{k}*({x}-{x0})^2"


def _classify(info: dict) -> tuple[str, str]:
    """(kind, mode) of a paprika DAT restraint expression (see
    paprika.restraints.openmm.apply_dat_restraint); RemdError otherwise."""
    cls = info["cls"]
    segs = [s.replace(" ", "") for s in info["expr"].split(";") if s.strip()]
    main, defs = segs[0], segs[1:]
    if cls == "CustomBondForce":
        kind = "distance"
    elif cls == "CustomAngleForce":
        kind = "angle"
    elif cls == "CustomTorsionForce":
        kind = "torsion"
    else:
        ng = len(info["groups"])
        want = {
            2: ("distance", "r=distance(g1,g2)"),
            3: ("angle", "theta=angle(g1,g2,g3)"),
            4: ("torsion", "theta=dihedral(g1,g2,g3,g4)"),
        }.get(ng)
        if want is None or defs != [want[1]]:
            raise RemdError(
                f"unsupported centroid restraint expression {info['expr']!r}"
            )
        kind = want[0]
    if cls != "CustomCentroidBondForce" and defs:
        raise RemdError(f"unsupported restraint expression {info['expr']!r}")
    x, k, x0 = _KIND_PARAMS[kind]
    if tuple(info["pnames"]) != (k, x0):
        raise RemdError(f"unexpected restraint parameters {info['pnames']}")
    h = _harmonic_text(kind)
    for mode, text in (
        ("harmonic", h),
        ("upper", f"step({x}-{x0})*{h}"),
        ("lower", f"step({x0}-{x})*{h}"),
    ):
        if main == text:
            return kind, mode
    raise RemdError(f"unsupported restraint expression {info['expr']!r}")


def _globalized_force(info: dict, group: int, prefix: str, defaults: list, on: float):
    """Copy of the restraint with its per-term parameters (and an on/off gate)
    moved to global parameters `<prefix>_<name>` / `<prefix>_on`."""
    segs = [s.strip() for s in info["expr"].split(";") if s.strip()]
    expr = f"{prefix}_on*({segs[0]})"
    for d in segs[1:]:
        expr += f"; {d}"
    for p in info["pnames"]:
        expr += f"; {p}={prefix}_{p}"
    cls = info["cls"]
    if cls == "CustomCentroidBondForce":
        f = openmm.CustomCentroidBondForce(len(info["groups"]), expr)
        gids = [f.addGroup(a, w) for a, w in zip(info["groups"], info["weights"])]
        f.addBond(gids, [])
    else:
        f = getattr(openmm, cls)(expr)
        atoms = [g[0] for g in info["groups"]]
        add = {
            "CustomBondForce": "addBond",
            "CustomAngleForce": "addAngle",
            "CustomTorsionForce": "addTorsion",
        }[cls]
        getattr(f, add)(*atoms, [])
    f.addGlobalParameter(f"{prefix}_on", float(on))
    for p, v in zip(info["pnames"], defaults):
        f.addGlobalParameter(f"{prefix}_{p}", float(v))
    f.setUsesPeriodicBoundaryConditions(info["pbc"])
    f.setForceGroup(int(group))
    f.setName(f"REMD_{prefix}")
    return f


def _masses(system) -> np.ndarray:
    return np.array(
        [_num(system.getParticleMass(i)) for i in range(system.getNumParticles())]
    )


def _constraints(system) -> list:
    out = []
    for i in range(system.getNumConstraints()):
        a, b, d = system.getConstraintParameters(i)
        out.append((int(a), int(b), round(_num(d), 10)))
    return out


def build_ladder(dirs: list, guest_atoms: list | None = None) -> Ladder:
    """Template System + per-state parameter table from the ladder windows'
    system.xml (see module docstring). `guest_atoms` (the REST2 guest) is
    needed when some windows carry REST2 terms and others do not."""
    dirs = [Path(d) for d in dirs]
    if not dirs:
        raise RemdError("empty ladder")
    systems, metas = [], []
    for d in dirs:
        if not (d / "system.xml").exists():
            raise RemdError(f"{d}: system.xml missing — run init")
        with open(d / "system.xml") as f:
            systems.append(openmm.XmlSerializer.deserialize(f.read()))
        meta = rest2.read_meta(d)
        if (meta is not None) != rest2.has_rest2(systems[-1]):
            raise RemdError(f"{d}: rest2.json and system.xml disagree about REST2")
        metas.append(meta)
    K = len(dirs)
    s = np.array([float(m["s"]) if m else 1.0 for m in metas])
    has_r2 = any(m is not None for m in metas)
    base_i = next((i for i, m in enumerate(metas) if m is not None), 0)

    n = systems[0].getNumParticles()
    masses, cons = _masses(systems[0]), _constraints(systems[0])
    base = systems[base_i]
    ref_nr = {
        k: openmm.XmlSerializer.serialize(f)
        for k, f in _keyed(base).items()
        if k[0] not in RESTRAINT_GROUPS
    }
    for d, sysk, meta in zip(dirs, systems, metas):
        if sysk.getNumParticles() != n:
            raise RemdError(
                f"{d.name}: {sysk.getNumParticles()} particles vs {n} in "
                f"{dirs[0].name} — not a shared topology (init with "
                f"shared_topology / remd on)"
            )
        if not np.array_equal(_masses(sysk), masses) or _constraints(sysk) != cons:
            raise RemdError(f"{d.name}: masses/constraints differ from {dirs[0].name}")
        cmp_sys = sysk
        if has_r2 and meta is None:
            if guest_atoms is None:
                raise RemdError("guest atoms needed to compare non-REST2 windows")
            cmp_sys = _clone(sysk)
            rest2.apply_rest2(cmp_sys, list(guest_atoms))
        nr = {k: f for k, f in _keyed(cmp_sys).items() if k[0] not in RESTRAINT_GROUPS}
        if set(nr) != set(ref_nr):
            raise RemdError(
                f"{d.name}: force set {sorted(nr)} differs from {sorted(ref_nr)}"
            )
        for k, f in nr.items():
            if openmm.XmlSerializer.serialize(f) != ref_nr[k]:
                what = "dummy reference coordinates" if k[0] == 15 else f"force {k}"
                raise RemdError(
                    f"{d.name}: {what} differ(s) from {dirs[base_i].name} — the "
                    f"ladder windows must share one topology and dummy frame"
                )

    # Restraint forces.
    keyed = [_keyed(sk) for sk in systems]
    rkeys = sorted({k for kd in keyed for k in kd if k[0] in RESTRAINT_GROUPS})
    template = _clone(base)
    for i in reversed(range(template.getNumForces())):
        if template.getForce(i).getForceGroup() in RESTRAINT_GROUPS:
            template.removeForce(i)
    params = [dict() for _ in range(K)]
    terms = []
    for key in rkeys:
        infos = [_restraint_info(kd[key]) if key in kd else None for kd in keyed]
        present = [x for x in infos if x is not None]
        sig = _structure_sig(present[0])
        if any(_structure_sig(x) != sig for x in present):
            raise RemdError(
                f"restraint {key} has different atoms or expression across windows"
            )
        if len(present) == K and all(
            x["params"] == present[0]["params"] for x in present
        ):
            template.addForce(_clone(next(kd[key] for kd in keyed)))
            continue
        kind, mode = _classify(present[0])
        prefix = f"remd{len(terms)}"
        default = present[0]["params"]
        on0 = 1.0 if infos[0] is not None else 0.0
        template.addForce(_globalized_force(present[0], key[0], prefix, default, on0))
        k = np.zeros(K)
        t = np.zeros(K)
        on = np.zeros(K)
        for j, x in enumerate(infos):
            p = x["params"] if x is not None else default
            params[j][f"{prefix}_on"] = 1.0 if x is not None else 0.0
            for name, v in zip(present[0]["pnames"], p):
                params[j][f"{prefix}_{name}"] = float(v)
            k[j], t[j], on[j] = p[0], p[1], 1.0 if x is not None else 0.0
        terms.append(
            Term(
                kind=kind,
                mode=mode,
                groups=[np.array(g, dtype=int) for g in present[0]["groups"]],
                weights=[np.array(w, dtype=float) for w in present[0]["weights"]],
                k=k,
                t=t,
                on=on,
                prefix=prefix,
            )
        )
    return Ladder(
        windows=[d.name for d in dirs],
        dirs=[str(d) for d in dirs],
        template_xml=openmm.XmlSerializer.serialize(template),
        params=params,
        s=s,
        rest2_window=[m is not None for m in metas],
        has_rest2=has_r2,
        terms=terms,
        n_particles=n,
    )


def apply_state(context, ladder: Ladder, k: int) -> None:
    for name, v in ladder.params[k].items():
        context.setParameter(name, v)
    if ladder.has_rest2:
        rest2.set_scale(context, float(ladder.s[k]))


# ── CPU restraint evaluator ──────────────────────────────────────────────────


def _centroid(pos: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.tensordot(w, pos[..., idx, :], axes=([0], [-2])) / w.sum()


def dihedral(c1, c2, c3, c4) -> np.ndarray:
    b1, b2, b3 = c2 - c1, c3 - c2, c4 - c3
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    y = np.linalg.norm(b2, axis=-1) * np.sum(b1 * n2, axis=-1)
    x = np.sum(n1 * n2, axis=-1)
    return np.arctan2(y, x)


def term_cvs(terms: list, pos_nm) -> np.ndarray:
    """CV value of every varying restraint for positions (..., N, 3) in nm
    (unwrapped: the restraints are non-periodic). Returns (..., n_terms)."""
    pos = np.asarray(pos_nm, dtype=float)
    out = []
    for t in terms:
        c = [_centroid(pos, g, w) for g, w in zip(t.groups, t.weights)]
        if t.kind == "distance":
            out.append(np.linalg.norm(c[1] - c[0], axis=-1))
        elif t.kind == "angle":
            v1, v2 = c[0] - c[1], c[2] - c[1]
            cos = np.sum(v1 * v2, -1) / (
                np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
            )
            out.append(np.arccos(np.clip(cos, -1.0, 1.0)))
        else:
            out.append(dihedral(*c))
    if not out:
        return np.zeros(pos.shape[:-2] + (0,))
    return np.stack(out, axis=-1)


def restraint_energies(terms: list, cvs) -> np.ndarray:
    """Energy (kJ/mol) of the varying restraints in every state: cvs
    (..., n_terms) → (..., K). Same expressions as apply_dat_restraint:
    k (x - x0)^2 (no 1/2), walls gated by step(), torsions by the nearest
    periodic image of the difference."""
    cvs = np.asarray(cvs, dtype=float)
    if not terms:
        return np.zeros(cvs.shape[:-1] + (0,))
    E = 0.0
    for f, t in enumerate(terms):
        d = cvs[..., f, None] - t.t
        dd = d
        if t.kind == "torsion":
            dd = np.minimum(
                np.minimum(np.abs(d), np.abs(d + 2 * np.pi)), np.abs(d - 2 * np.pi)
            )
        e = t.k * dd**2
        if t.mode == "upper":
            e = e * (d >= 0)
        elif t.mode == "lower":
            e = e * (d <= 0)
        E = E + t.on * e
    return E


def rest2_decompose(probes: list, energies: list) -> tuple[float, float]:
    """(U_gg, U_ge) from potential energies at the probe scales, using
    U(s) = s U_gg + sqrt(s) U_ge + U_rest."""
    A = np.array([[s, math.sqrt(s), 1.0] for s in probes])
    x = np.linalg.solve(A, np.asarray(energies, dtype=float))
    return float(x[0]), float(x[1])


def reduced_potentials(ladder: Ladder, beta: float, pos_nm, ugg=0.0, uge=0.0):
    """u(x, j) for every state j (dimensionless, up to a state-independent
    constant)."""
    E = restraint_energies(ladder.terms, term_cvs(ladder.terms, pos_nm))
    if not ladder.terms:
        E = np.zeros(ladder.n_states)
    if ladder.has_rest2:
        E = E + ladder.s * ugg + np.sqrt(ladder.s) * uge
    return beta * np.asarray(E, dtype=float)


# ── Numerical guard ──────────────────────────────────────────────────────────


def _restraint_only(system, groups=(10, 11, 12, 13, 15)):
    out = openmm.System()
    for i in range(system.getNumParticles()):
        out.addParticle(system.getParticleMass(i))
    for f in system.getForces():
        if f.getForceGroup() in groups:
            out.addForce(_clone(f))
    return out


def _ref_context(system):
    return openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )


def _group_energies(ctx, groups) -> dict:
    return {
        g: ctx.getState(getEnergy=True, groups={g})
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
        for g in groups
    }


def verify_ladder(ladder: Ladder, positions: list, tol: float = 1e-6) -> None:
    """State k of the template reproduces window k's restraint energies
    (groups 10-13 and 15) at the given configurations (nm), and the CPU
    evaluator reproduces the template's varying restraints. RemdError if not."""
    groups = (10, 11, 12, 13, 15)
    tmpl = openmm.XmlSerializer.deserialize(ladder.template_xml)
    t_ctx = _ref_context(_restraint_only(tmpl, groups))
    var = openmm.System()
    for i in range(tmpl.getNumParticles()):
        var.addParticle(tmpl.getParticleMass(i))
    for f in tmpl.getForces():
        if f.getName().startswith("REMD_"):
            g = _clone(f)
            g.setForceGroup(0)
            var.addForce(g)
    v_ctx = _ref_context(var) if var.getNumForces() else None
    for k, d in enumerate(ladder.dirs):
        with open(Path(d) / "system.xml") as f:
            wsys = openmm.XmlSerializer.deserialize(f.read())
        w_ctx = _ref_context(_restraint_only(wsys, groups))
        for name, v in ladder.params[k].items():
            t_ctx.setParameter(name, v)
        if v_ctx is not None:
            for name, v in ladder.params[k].items():
                v_ctx.setParameter(name, v)
        for pos in positions:
            w_ctx.setPositions(pos)
            t_ctx.setPositions(pos)
            ew, et = _group_energies(w_ctx, groups), _group_energies(t_ctx, groups)
            for g in groups:
                if abs(ew[g] - et[g]) > tol * max(1.0, abs(ew[g])):
                    raise RemdError(
                        f"{ladder.windows[k]}: template state energy of group {g} "
                        f"{et[g]:.6f} kJ/mol != window {ew[g]:.6f} kJ/mol"
                    )
            if v_ctx is not None:
                v_ctx.setPositions(pos)
                ev = _group_energies(v_ctx, (0,))[0]
                ec = float(
                    restraint_energies(ladder.terms, term_cvs(ladder.terms, pos))[k]
                )
                if abs(ev - ec) > tol * max(1.0, abs(ev)):
                    raise RemdError(
                        f"{ladder.windows[k]}: CPU restraint energy {ec:.6f} != "
                        f"OpenMM {ev:.6f} kJ/mol"
                    )
        del w_ctx


# ── Acceptance estimate ──────────────────────────────────────────────────────


def analytic_acceptance(
    ladder: Ladder, beta: float, n: int = 4000, seed: int = 0
) -> list:
    """Estimated adjacent-pair acceptance (None where it cannot be estimated):
    each harmonic restraint that differs between the two states is sampled
    from its own Gaussian (variance 1 / (2 β k)) in each state. Walls and the
    REST2 scale are ignored; a pair where a differing restraint is off (k = 0)
    in either state has no estimate."""
    rng = np.random.default_rng(seed)
    out = []
    for a in range(ladder.n_states - 1):
        b = a + 1
        dE = np.zeros(n)
        ok = True
        for t in ladder.terms:
            ka, kb = t.k[a] * t.on[a], t.k[b] * t.on[b]
            if ka == kb and t.t[a] == t.t[b]:
                continue
            if t.mode != "harmonic":
                continue
            if ka <= 0 or kb <= 0:
                ok = False
                break
            xa = rng.normal(t.t[a], math.sqrt(1.0 / (2 * beta * ka)), n)
            xb = rng.normal(t.t[b], math.sqrt(1.0 / (2 * beta * kb)), n)

            def e(x, k, x0):
                d = x - x0
                if t.kind == "torsion":
                    d = np.minimum(
                        np.minimum(np.abs(d), np.abs(d + 2 * np.pi)),
                        np.abs(d - 2 * np.pi),
                    )
                return k * d * d

            dE += (
                e(xa, kb, t.t[b])
                + e(xb, ka, t.t[a])
                - e(xa, ka, t.t[a])
                - e(xb, kb, t.t[b])
            )
        out.append(float(np.mean(np.minimum(1.0, np.exp(-beta * dE)))) if ok else None)
    return out


def empirical_pull_acceptance(windows_dir: Path, temperature_K: float) -> dict:
    """{(p_i, p_i+1): acceptance} from the pull-distance samples cached in
    APR_simulation_data.json (only when the D1-G1 distance is the single
    changing pull restraint). {} if unavailable."""
    try:
        from paprika.io import PaprikaDecoder, load_restraints

        cache = Path(windows_dir) / "APR_simulation_data.json"
        if not cache.exists():
            return {}
        data = json.loads(cache.read_text(), cls=PaprikaDecoder)
        guest = load_restraints(
            filepath=str(Path(windows_dir) / "guest_restraints.json")
        )
        changing = data["changing_restraints"]["pull"]
        if sum(changing) != 1 or not changing[0]:
            return {}
        r = guest[0]
        fcs = r.phase["pull"]["force_constants"]
        tgs = r.phase["pull"]["targets"]
        beta = 1.0 / (0.0019872041 * float(temperature_K))
        samples = []
        for w in data["simulation_data"]["pull"]:
            x = w[0]
            x = np.asarray(getattr(x, "magnitude", x), dtype=float)
            samples.append(x)
        rng = np.random.default_rng(0)
        out = {}
        for i in range(len(samples) - 1):
            k = float(getattr(fcs[i], "magnitude", fcs[i]))
            ra = float(getattr(tgs[i], "magnitude", tgs[i]))
            rb = float(getattr(tgs[i + 1], "magnitude", tgs[i + 1]))
            xa = rng.choice(samples[i], 2000)
            xb = rng.choice(samples[i + 1], 2000)
            d = (
                beta
                * k
                * ((xa - rb) ** 2 + (xb - ra) ** 2 - (xa - ra) ** 2 - (xb - rb) ** 2)
            )
            out[(f"p{i:03d}", f"p{i + 1:03d}")] = float(
                np.mean(np.minimum(1.0, np.exp(-d)))
            )
        return out
    except Exception as exc:  # cache format is paprika's, not ours
        logger.info(f"empirical acceptance estimate unavailable ({exc})")
        return {}


def preflight_acceptance(ladder: Ladder, cfg: Config, windows_dir: Path) -> list:
    beta = 1.0 / (KB_KJ_PER_MOL_K * float(cfg.temperature_K))
    est = analytic_acceptance(ladder, beta)
    emp = empirical_pull_acceptance(windows_dir, cfg.temperature_K)
    rows, low = [], []
    for i, a in enumerate(est):
        pair = (ladder.windows[i], ladder.windows[i + 1])
        src = "analytic"
        if pair in emp:
            a, src = emp[pair], "empirical"
        rows.append({"pair": list(pair), "acceptance": a, "source": src})
        if a is not None and a < ACCEPT_WARN:
            low.append(f"{pair[0]}-{pair[1]} {a:.0%}")
    if low:
        logger.warning(
            f"estimated neighbour acceptance below {ACCEPT_WARN:.0%} for "
            f"{len(low)} pair(s): {', '.join(low[:8])}"
            f"{' …' if len(low) > 8 else ''}. Consider pull_offset <= 0.35 Å "
            f"(or a pull_schedule with ~0.3 Å spacing where the guest leaves "
            f"the host)"
        )
    return rows


# ── Coordinator (pure: no I/O, no MD) ────────────────────────────────────────


class AsyncRE:
    """Replica/state bookkeeping, exchange kernel and scheduler.

    Replica r starts in state r. `u[r]` is replica r's reduced potential in
    every state (set by complete()); replicas that never ran cannot exchange.
    """

    def __init__(
        self,
        targets: list,
        frames: list,
        cycles_per_frame: int,
        chunk_frames: int,
        rng: np.random.Generator,
    ):
        K = len(targets)
        self.K = K
        self.targets = [int(x) for x in targets]
        self.frames = [int(x) for x in frames]
        self.cpf = int(cycles_per_frame)
        self.chunk = max(1, int(chunk_frames))
        self.cycles = [f * self.cpf for f in self.frames]
        self.rng = rng
        self.state_of = list(range(K))
        self.replica_at = list(range(K))
        self.u = [None] * K
        self.running = {}  # replica -> state
        self.parity = 0
        self.pair_att = np.zeros(max(K - 1, 0), dtype=int)
        self.pair_acc = np.zeros(max(K - 1, 0), dtype=int)
        self.rand_att = 0
        self.rand_acc = 0
        self.round_trips = np.zeros(K, dtype=int)
        self.rt_dir = [None] * K
        self.visited_min = list(range(K))
        self.visited_max = list(range(K))
        self.res_sum = np.zeros(K, dtype=float)
        self.res_n = np.zeros(K, dtype=int)
        self.active_res_sum = np.zeros(K, dtype=float)
        self.active_res_n = np.zeros(K, dtype=int)
        self.res_cur = np.zeros(K, dtype=int)
        self.n_cycles = 0
        for r in range(K):
            self._track_ends(r)

    def active(self, k: int) -> bool:
        return self.frames[k] < self.targets[k]

    def done(self) -> bool:
        return not any(self.active(k) for k in range(self.K))

    def idle_states(self) -> list:
        busy = set(self.running.values())
        return [k for k in range(self.K) if self.active(k) and k not in busy]

    def next_task(self) -> dict | None:
        cand = self.idle_states()
        if not cand:
            return None
        k = min(
            cand,
            key=lambda j: (self.cycles[j] / max(1, self.targets[j] * self.cpf), j),
        )
        r = self.replica_at[k]
        write = (self.cycles[k] + 1) % self.cpf == 0
        nf = self.frames[k] + 1
        return {
            "replica": r,
            "state": k,
            "write_frame": write,
            "expected_frame": self.frames[k],
            "checkpoint": write and (nf % self.chunk == 0 or nf >= self.targets[k]),
            "final": write and nf >= self.targets[k],
        }

    def start(self, task: dict) -> None:
        r, k = task["replica"], task["state"]
        if r in self.running or k in self.running.values():
            raise RemdError(f"replica {r} / state {k} dispatched twice")
        if self.replica_at[k] != r or not self.active(k):
            raise RemdError(f"stale task for replica {r}, state {k}")
        self.running[r] = k

    def complete(self, task: dict, u) -> None:
        r, k = task["replica"], task["state"]
        if self.running.get(r) != k or self.state_of[r] != k:
            raise RemdError(f"result for replica {r} / state {k} not running")
        del self.running[r]
        self.u[r] = None if u is None else np.asarray(u, dtype=float)
        self.cycles[k] += 1
        self.n_cycles += 1
        self.res_cur[r] += 1
        if task["write_frame"]:
            if self.frames[k] != task["expected_frame"]:
                raise RemdError(f"state {k}: frame count out of step")
            self.frames[k] += 1

    def _track_ends(self, r: int) -> None:
        k = self.state_of[r]
        if k == 0:
            if self.rt_dir[r] == "down":
                self.round_trips[r] += 1
            self.rt_dir[r] = "up"
        elif k == self.K - 1 and self.rt_dir[r] == "up":
            self.rt_dir[r] = "down"

    def _swap(self, ka: int, kb: int) -> None:
        ra, rb = self.replica_at[ka], self.replica_at[kb]
        for r, k in ((ra, ka), (rb, kb)):
            self.res_sum[k] += self.res_cur[r]
            self.res_n[k] += 1
            if self.res_cur[r] > 0:
                self.active_res_sum[k] += self.res_cur[r]
                self.active_res_n[k] += 1
            self.res_cur[r] = 0
        self.replica_at[ka], self.replica_at[kb] = rb, ra
        self.state_of[ra], self.state_of[rb] = kb, ka
        if kb < self.visited_min[ra]:
            self.visited_min[ra] = kb
        elif kb > self.visited_max[ra]:
            self.visited_max[ra] = kb
        if ka < self.visited_min[rb]:
            self.visited_min[rb] = ka
        elif ka > self.visited_max[rb]:
            self.visited_max[rb] = ka
        self._track_ends(ra)
        self._track_ends(rb)

    def _attempt(self, ka: int, kb: int) -> bool:
        ua, ub = self.u[self.replica_at[ka]], self.u[self.replica_at[kb]]
        delta = ua[kb] + ub[ka] - ua[ka] - ub[kb]
        if delta <= 0 or self.rng.random() < math.exp(-delta):
            self._swap(ka, kb)
            return True
        return False

    def exchange(self) -> int:
        """Exchange attempts among idle replicas: one even/odd adjacent sweep
        (parity alternates per call) then len(idle) random-pair attempts."""
        busy = set(self.running.values())
        idle = [
            k
            for k in range(self.K)
            if self.active(k)
            and k not in busy
            and self.u[self.replica_at[k]] is not None
        ]
        if len(idle) < 2:
            return 0
        iset = set(idle)
        n_acc = 0
        for k in range(self.parity, self.K - 1, 2):
            if k in iset and k + 1 in iset:
                self.pair_att[k] += 1
                if self._attempt(k, k + 1):
                    self.pair_acc[k] += 1
                    n_acc += 1
        self.parity ^= 1
        for _ in range(len(idle)):
            ka, kb = self.rng.choice(idle, 2, replace=False)
            ka, kb = int(ka), int(kb)
            self.rand_att += 1
            if self._attempt(ka, kb):
                self.rand_acc += 1
                n_acc += 1
                lo = min(ka, kb)
                if abs(ka - kb) == 1:
                    self.pair_att[lo] += 1
                    self.pair_acc[lo] += 1
            elif abs(ka - kb) == 1:
                self.pair_att[min(ka, kb)] += 1
        return n_acc

    # stats ------------------------------------------------------------------
    def stats(self) -> dict:
        acc = [
            (float(a) / n if n else None)
            for a, n in zip(self.pair_acc.tolist(), self.pair_att.tolist())
        ]
        res = [
            (float(s) / n if n else None)
            for s, n in zip(self.res_sum.tolist(), self.res_n.tolist())
        ]
        active_res = [
            (float(s) / n if n else None)
            for s, n in zip(self.active_res_sum.tolist(), self.active_res_n.tolist())
        ]
        if self.K > 0:
            dk = np.asarray(self.state_of, dtype=float) - np.arange(self.K, dtype=float)
            spans = np.asarray(self.visited_max, dtype=int) - np.asarray(
                self.visited_min, dtype=int
            )
            rms_disp = float(np.sqrt(np.mean(dk**2)))
            mean_abs_disp = float(np.mean(np.abs(dk)))
            max_disp = int(np.max(np.abs(dk)))
            mean_span = float(np.mean(spans))
            max_span = int(np.max(spans))
            cut_cross = [
                int(sum(1 for r in range(k + 1) if self.state_of[r] > k))
                for k in range(self.K - 1)
            ]
            # Interior cuts exclude the two terminal cuts (0|1 and K-2|K-1).
            interior = cut_cross[1:-1] if len(cut_cross) > 2 else cut_cross
            zero_cross = int(sum(1 for c in interior if c == 0))
        else:
            rms_disp = mean_abs_disp = mean_span = 0.0
            max_disp = max_span = zero_cross = 0
            cut_cross = []
        return {
            "n_cycles": int(self.n_cycles),
            "pair_attempts": self.pair_att.tolist(),
            "pair_accepts": self.pair_acc.tolist(),
            "pair_acceptance": acc,
            "random_attempts": int(self.rand_att),
            "random_accepts": int(self.rand_acc),
            "round_trips": self.round_trips.tolist(),
            "round_trips_total": int(self.round_trips.sum()),
            "mean_residence_cycles": res,
            "mean_active_residence_cycles": active_res,
            "mixing": {
                "rms_displacement": rms_disp,
                "mean_abs_displacement": mean_abs_disp,
                "max_displacement": max_disp,
                "mean_visited_span": mean_span,
                "max_visited_span": max_span,
                "cut_crossings": cut_cross,
                "interior_zero_crossings": zero_cross,
            },
        }

    def load_stats(self, d: dict) -> None:
        """Accumulate counters from a previous run's remd_state.json."""
        try:
            for name, arr in (
                ("pair_attempts", self.pair_att),
                ("pair_accepts", self.pair_acc),
                ("round_trips", self.round_trips),
            ):
                v = np.asarray(d["stats"][name], dtype=int)
                if v.shape == arr.shape:
                    arr += v
            self.rand_att += int(d["stats"]["random_attempts"])
            self.rand_acc += int(d["stats"]["random_accepts"])
        except (KeyError, TypeError, ValueError):
            pass


def drive(coord: AsyncRE, backend, energy_fn, max_concurrent: int, on_result=None):
    """Run the AsyncRE loop until every state reaches its frame target.

    backend.submit(task) starts a cycle; backend.wait() -> (task, result)
    returns one finished cycle. energy_fn(task, result) -> reduced potentials
    of that replica in every state."""
    while True:
        coord.exchange()
        while len(coord.running) < max_concurrent:
            task = coord.next_task()
            if task is None:
                break
            coord.start(task)
            backend.submit(task)
        if not coord.running:
            if coord.done():
                return
            raise RemdError("scheduler stalled: active states but nothing to run")
        task, result = backend.wait()
        coord.complete(task, energy_fn(task, result))
        if on_result is not None:
            on_result(task, result)


# ── Worker ───────────────────────────────────────────────────────────────────


class _NaNError(RuntimeError):
    pass


def _finite(*arrs) -> bool:
    return all(np.all(np.isfinite(a)) for a in arrs)


class CycleRunner:
    """One persistent Context on the template System (+ barostat, engine
    conversion) that runs cycles for any state and writes window files."""

    def __init__(self, cfg: Config, setup: dict, device_index=None):
        import openmm.app as app

        from ..common.openmm_run import platform_properties

        self.cfg = cfg
        self.setup = setup
        self.ladder: Ladder = setup["ladder"]
        self.dt = float(setup["timestep_ps"])
        self.steps = int(setup["cycle_steps"])
        self.report_steps = int(setup["report_steps"])
        self.probes = self.ladder.probes()
        self.device_index = device_index
        self._props = platform_properties(cfg.platform, device_index)
        self.topology = app.PDBFile(setup["topology_pdb"]).topology
        self.context = None
        self.integrator = None
        # cuPotential sizes its cell-list envelope ONCE, at Context creation,
        # from the default box (x DefaultNPTBoxSafety with a barostat): build
        # for the largest replica box and rebuild if a replica outgrows it.
        mb = setup.get("max_box_nm")
        self.env_box = None if mb is None else np.asarray(mb, dtype=float)
        self._build(self.dt)

    def _build(self, dt: float) -> None:
        from ..common.engine import (
            convert_system,
            langevin_integrator,
            monte_carlo_barostat,
        )

        cfg = self.cfg
        self.context = None
        system = openmm.XmlSerializer.deserialize(self.ladder.template_xml)
        if self.env_box is not None and system.usesPeriodicBoundaryConditions():
            system.setDefaultPeriodicBoxVectors(
                *[openmm.Vec3(*(L * e)) for L, e in zip(self.env_box, np.eye(3))]
            )
        temp = float(cfg.temperature_K) * unit.kelvin
        if cfg.engine == "openmm":
            if system.usesPeriodicBoundaryConditions():
                system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, temp))
            integ = openmm.LangevinMiddleIntegrator(
                temp, 1.0 / unit.picoseconds, dt * unit.picoseconds
            )
        else:
            system.addForce(monte_carlo_barostat(cfg.engine, 1.0 * unit.bar, temp))
            system = convert_system(system, cfg.engine)
            integ = langevin_integrator(
                cfg.engine, temp, 1.0 / unit.picoseconds, dt * unit.picoseconds
            )
        plat = openmm.Platform.getPlatformByName(cfg.platform)
        self.periodic = system.usesPeriodicBoundaryConditions()
        self.integrator = integ
        self.context = openmm.Context(system, integ, plat, self._props)

    def _md(self, task: dict, dt: float, n_steps: int):
        box = np.asarray(task["box"], dtype=float)
        if self.periodic and self.cfg.engine == "cupotential":
            diag = np.diag(box)
            if self.env_box is None or np.any(diag > self.env_box * ENVELOPE_REBUILD):
                self.env_box = (
                    diag if self.env_box is None else np.maximum(diag, self.env_box)
                )
                logger.info(f"rebuilding Context for box {np.round(diag, 3)} nm")
                self._build(dt)
        ctx = self.context
        apply_state(ctx, self.ladder, task["state"])
        if self.periodic:
            ctx.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in box])
        ctx.setPositions(np.asarray(task["positions"]) * unit.nanometer)
        ctx.setVelocities(
            np.asarray(task["velocities"]) * unit.nanometer / unit.picosecond
        )
        try:
            self.integrator.step(n_steps)
        except openmm.OpenMMException as exc:
            if "nan" in str(exc).lower():
                raise _NaNError(str(exc)) from exc
            raise
        st = ctx.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        vel = st.getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond
        )
        bv = np.asarray(
            st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        )
        if not _finite(pos, vel, bv):
            raise _NaNError("non-finite positions / velocities / box")
        vmax = float(np.abs(vel).max()) if vel.size else 0.0
        if vmax > MAX_SPEED_NM_PS:
            # a finite blow-up (thermal speeds are ~1 nm/ps)
            raise _NaNError(f"velocity {vmax:.3g} nm/ps — the cycle blew up")
        ugg = uge = 0.0
        if self.probes is not None:
            es = []
            for s in self.probes:
                rest2.set_scale(ctx, s)
                es.append(
                    ctx.getState(getEnergy=True)
                    .getPotentialEnergy()
                    .value_in_unit(unit.kilojoule_per_mole)
                )
            rest2.set_scale(ctx, float(self.ladder.s[task["state"]]))
            if not _finite(np.array(es)):
                raise _NaNError("non-finite potential energy")
            ugg, uge = rest2_decompose(self.probes, es)
        return st, np.asarray(pos), np.asarray(vel), bv, ugg, uge

    def run(self, task: dict) -> dict:
        t0 = time.time()
        half = False
        try:
            st, pos, vel, bv, ugg, uge = self._md(task, self.dt, self.steps)
        except _NaNError as exc:
            # Never reuse a Context that produced NaNs: rebuild it and redo the
            # cycle from the input configuration at half the timestep.
            logger.warning(
                f"state {self.ladder.windows[task['state']]} replica "
                f"{task['replica']}: {exc}; retrying the cycle at "
                f"{self.dt * 500:.1f} fs on a fresh Context"
            )
            self._build(self.dt / 2.0)
            st, pos, vel, bv, ugg, uge = self._md(task, self.dt / 2.0, 2 * self.steps)
            self.integrator.setStepSize(self.dt * unit.picoseconds)
            half = True
        k = task["state"]
        s = float(self.ladder.s[k])
        duds = (ugg + uge / (2.0 * math.sqrt(s))) / KJ_PER_KCAL
        if task["write_frame"]:
            self._write_frame(
                task, st, bv, duds if self.ladder.rest2_window[k] else None
            )
        return {
            "positions": pos,
            "velocities": vel,
            "box": bv,
            "ugg": ugg,
            "uge": uge,
            "duds": duds,
            "half_step": half,
            "seconds": time.time() - t0,
        }

    def _write_frame(self, task: dict, st, bv, duds) -> None:
        import openmm.app as app

        from ..common.openmm_run import atomic_write_text, truncate_dcd
        from .run import _write_checkpoint

        d = Path(self.ladder.dirs[task["state"]])
        f = int(task["expected_frame"])
        dcd = d / "production.dcd"
        # Same frames as the non-REMD DCDReporter: molecules wrapped into the
        # primary cell, unit cell only for periodic systems.
        wrapped = self.context.getState(
            getPositions=True, enforcePeriodicBox=self.periodic
        ).getPositions()
        box_vecs = st.getPeriodicBoxVectors() if self.periodic else None
        self.topology.setPeriodicBoxVectors(box_vecs)
        if f == 0:
            fh = open(dcd, "wb")
        else:
            truncate_dcd(dcd, f)
            fh = open(dcd, "r+b")
        with fh:
            w = app.DCDFile(fh, self.topology, self.dt, 0, self.report_steps, f > 0)
            w.writeModel(wrapped, periodicBoxVectors=box_vecs)
            fh.flush()
            os.fsync(fh.fileno())
        if duds is not None:
            if f == 0:
                mode = "w"
            else:
                if rest2.duds_count(d) != f:
                    rest2.truncate_duds(d, f)
                mode = "a"
            with open(d / rest2.DUDS, mode) as fd:
                fd.write(f"{duds:.8f}\n")
                fd.flush()
                os.fsync(fd.fileno())
        if task["checkpoint"]:
            xml = openmm.XmlSerializer.serialize(st)
            _write_checkpoint(d, f + 1, xml)
            if task["final"]:
                atomic_write_text(d / "production.rst", xml)
                import io

                buf = io.StringIO()
                app.PDBFile.writeFile(
                    self.topology, st.getPositions(), buf, keepIds=True
                )
                atomic_write_text(d / "production.pdb", buf.getvalue())


def _worker_main(wid, gpu, cwd, cfg_dict, setup, task_q, result_q, log_path):
    os.chdir(cwd)
    sys.stdout = open(log_path, "a", buffering=1)
    sys.stderr = sys.stdout
    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s] %(levelname)s w{wid} %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    try:
        cfg = Config.from_dict(cfg_dict)
        runner = CycleRunner(cfg, setup, device_index=gpu)
        result_q.put(("ready", wid, None))
    except BaseException:
        result_q.put(("error", wid, traceback.format_exc()))
        return
    while True:
        task = task_q.get()
        if task is None:
            return
        try:
            res = runner.run(task)
        except BaseException:
            result_q.put(("error", wid, traceback.format_exc()))
            return
        result_q.put(("ok", wid, res))


class PoolBackend:
    """Persistent spawn-context workers (one Context each); replicas' coordinates
    travel with the tasks."""

    def __init__(
        self,
        cfg: Config,
        setup: dict,
        n_workers: int,
        configs: dict,
        log_dir: Path,
        tag: str,
    ):
        import multiprocessing

        self.configs = configs
        ctx = multiprocessing.get_context("spawn")
        self.result_q = ctx.Queue()
        self.task_qs, self.procs = [], []
        gpus = list(cfg.cuda_gpus) or [None]
        log_dir.mkdir(parents=True, exist_ok=True)
        for wid in range(n_workers):
            q = ctx.Queue()
            gpu = gpus[wid % len(gpus)] if cfg.platform in ("CUDA", "OpenCL") else None
            p = ctx.Process(
                target=_worker_main,
                args=(
                    wid,
                    gpu,
                    os.getcwd(),
                    cfg.to_dict(),
                    setup,
                    q,
                    self.result_q,
                    str(log_dir / f"remd_{tag}_w{wid}.log"),
                ),
                daemon=True,
            )
            p.start()
            self.task_qs.append(q)
            self.procs.append(p)
        self.free = []
        self.inflight = {}
        t0 = time.time()
        try:
            while len(self.free) < n_workers:
                msg = self._get(timeout_total=WORKER_START_TIMEOUT_S, t0=t0)
                if msg[0] != "ready":
                    raise RemdError(f"unexpected worker message {msg[0]}")
                self.free.append(msg[1])
        except BaseException:
            # Don't leave the workers that did start holding GPU Contexts.
            self.close(timeout=5)
            raise
        self.free.sort()

    def _get(self, timeout_total=None, t0=None):
        while True:
            try:
                msg = self.result_q.get(timeout=WORKER_POLL_S)
            except queue.Empty:
                dead = [
                    (i, p.exitcode)
                    for i, p in enumerate(self.procs)
                    if not p.is_alive()
                ]
                if dead:
                    raise RemdError(f"REMD worker(s) died: {dead} (see remd_*_w*.log)")
                if timeout_total and time.time() - t0 > timeout_total:
                    raise RemdError("REMD workers did not start in time")
                continue
            if msg[0] == "error":
                raise RemdError(f"REMD worker {msg[1]} failed:\n{msg[2]}")
            return msg

    def submit(self, task: dict) -> None:
        wid = self.free.pop(0)
        pos, vel, box = self.configs[task["replica"]]
        payload = dict(task, positions=pos, velocities=vel, box=box)
        self.task_qs[wid].put(payload)
        self.inflight[wid] = task

    def wait(self):
        msg = self._get()
        wid = msg[1]
        task = self.inflight.pop(wid)
        self.free.append(wid)
        res = msg[2]
        self.configs[task["replica"]] = (
            res["positions"],
            res["velocities"],
            res["box"],
        )
        return task, res

    def close(self, timeout: float = 30) -> None:
        for q in self.task_qs:
            try:
                q.put(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=timeout)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)


class InlineBackend:
    """Single-process backend (tests / CPU smoke runs): runs each cycle in a
    random order among the submitted ones to mimic asynchrony."""

    def __init__(self, runner, configs: dict, rng=None):
        self.runner = runner
        self.configs = configs
        self.pending = []
        self.rng = rng or np.random.default_rng(0)

    def submit(self, task: dict) -> None:
        self.pending.append(task)

    def wait(self):
        task = self.pending.pop(int(self.rng.integers(len(self.pending))))
        pos, vel, box = self.configs[task["replica"]]
        res = self.runner.run(dict(task, positions=pos, velocities=vel, box=box))
        self.configs[task["replica"]] = (
            res["positions"],
            res["velocities"],
            res["box"],
        )
        return task, res


# ── Tag driver ───────────────────────────────────────────────────────────────


def _state_config(state) -> tuple:
    pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    vel = np.asarray(
        state.getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond
        )
    )
    try:
        box = np.asarray(
            state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        )
    except Exception:
        box = np.zeros((0, 3))
    return pos, vel, box


def initial_state(d: Path, target: int) -> tuple:
    """(frames, (pos, vel, box)) to start state `d` from: its production
    checkpoint (DCD / dU/ds truncated to it), else equilibration.rst with any
    orphan production files removed. A complete legacy DCD without a restart
    state keeps its frame count (the state is then not extended)."""
    from ..common.openmm_run import truncate_dcd
    from .run import CHECKPOINT, _legacy_stateless_frames, _resume_point

    d = Path(d)
    frames, state_xml = _resume_point(d)
    if state_xml is None:
        legacy = _legacy_stateless_frames(d)
        if legacy >= target:
            frames = legacy
        else:
            frames = 0
            for stale in ("production.dcd", CHECKPOINT, "production.rst", rest2.DUDS):
                (d / stale).unlink(missing_ok=True)
        if not (d / "equilibration.rst").exists():
            raise RemdError(f"{d.name}: equilibration.rst missing")
        state_xml = (d / "equilibration.rst").read_text()
    elif frames > 0:
        # Always reconcile (a crash mid-frame leaves a bumped header).
        truncate_dcd(d / "production.dcd", frames)
        if rest2.read_meta(d) is not None:
            rest2.truncate_duds(d, frames)
    else:
        (d / "production.dcd").unlink(missing_ok=True)
        (d / rest2.DUDS).unlink(missing_ok=True)
    return frames, _state_config(openmm.XmlSerializer.deserialize(state_xml))


def _host_guest_min_dist(host_idx, guest_idx, pos_nm) -> float:
    from scipy.spatial import cKDTree

    if not len(host_idx) or not len(guest_idx):
        return float("nan")
    d, _ = cKDTree(pos_nm[guest_idx]).query(pos_nm[host_idx], k=1)
    return float(d.min())


def _write_json(path: Path, obj) -> None:
    from ..common.openmm_run import atomic_write_text

    atomic_write_text(path, json.dumps(obj, indent=1) + "\n")


def run_tag_remd(
    cfg: Config, tag: str, ns=None, log_dir: Path | None = None, backend=None
) -> dict:
    """AsyncRE over the attach + pull ladder of `tag` until every state holds
    its target frames (`ns` total per window, default the per-phase lengths).
    Returns the summary dict. Raises RemdError on any worker failure.
    `backend="inline"` runs every cycle in this process (tests, CPU smoke
    runs) instead of the spawn worker pool."""
    import openmm.app as app

    from .run import JAM_MIN_DIST_NM, _target_frames

    if not cfg.remd:
        raise RemdError("run_tag_remd needs remd: true")
    P = paths(cfg)
    T = P.tag(tag)
    windows = ladder_windows(cfg, tag)
    dirs = [T.windows_dir / w for w in windows]
    out_dir = T.windows_dir / REMD_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir or P.root / "logs")

    targets = [
        _target_frames(cfg.phase_ns(w) if ns is None else float(ns)) for w in windows
    ]
    init = [initial_state(d, t) for d, t in zip(dirs, targets)]
    frames = [f for f, _ in init]
    if all(f >= t for f, t in zip(frames, targets)):
        logger.info(f"[{tag}] REMD: every ladder state already at its target")
        return {}

    topo = app.PDBFile(str(dirs[0] / "system.pdb")).topology
    guest = [a.index for a in topo.atoms() if a.residue.name == cfg.guest_resname]
    stationary = (cfg.host_resname,) + cfg.cosolute_resnames()
    host_heavy = [
        a.index
        for a in topo.atoms()
        if a.residue.name in stationary
        and a.element is not None
        and a.element.symbol != "H"
    ]
    guest_heavy = [
        a.index
        for a in topo.atoms()
        if a.residue.name == cfg.guest_resname
        and a.element is not None
        and a.element.symbol != "H"
    ]
    # REST2 hot region (the attach windows get the same terms for the ladder
    # comparison). Needs the bond graph, hence the prmtop, not system.pdb.
    hot = guest
    if cfg.rest2 and cfg.rest2_hot_host != "none":
        hot = rest2.cfg_hot_atoms(
            cfg, app.AmberPrmtopFile(str(T.solvated_top)).topology
        )
        logger.info(
            f"[{tag}] REMD: REST2 hot region = guest + host {cfg.rest2_hot_host} "
            f"({len(hot)} atoms, {len(hot) - len(guest)} host)"
        )
    logger.info(f"[{tag}] REMD: building template from {len(dirs)} system.xml")
    ladder = build_ladder(dirs, hot)
    configs = {r: cfg_ for r, (_, cfg_) in enumerate(init)}
    verify_ladder(ladder, [configs[0][0], configs[len(dirs) - 1][0]])
    (out_dir / TEMPLATE_XML).write_text(ladder.template_xml)
    accept = preflight_acceptance(ladder, cfg, T.windows_dir)

    dt = cfg.timestep_ps()
    cpf = cfg.remd_cycles_per_frame()
    setup = {
        "ladder": ladder,
        "timestep_ps": dt,
        "cycle_steps": int(round(float(cfg.remd_cycle_ps) / dt)),
        "report_steps": int(round(FRAME_PS / dt)),
        "topology_pdb": str(dirs[0] / "system.pdb"),
        "max_box_nm": (
            np.max([np.diag(c[2]) for c in configs.values()], axis=0).tolist()
            if configs[0][2].size
            else None
        ),
    }
    chunk = max(1, int(round(float(cfg.checkpoint_ps) / FRAME_PS)))
    coord = AsyncRE(targets, frames, cpf, chunk, np.random.default_rng())
    state_path = out_dir / STATE_JSON
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text())
            if prev.get("windows") == windows:
                coord.load_stats(prev)
        except ValueError:
            pass

    K = len(windows)
    n_pool = max(1, int(cfg.mps_per_gpu) * max(1, len(cfg.cuda_gpus)))
    n_workers = min(n_pool, max(1, K // 2))
    beta = 1.0 / (KB_KJ_PER_MOL_K * float(cfg.temperature_K))
    min_dist = [float("nan")] * K
    n_half = [0]
    t_start = time.time()
    last_save = [0.0]

    def energy_fn(task, res):
        r = task["replica"]
        min_dist[r] = _host_guest_min_dist(host_heavy, guest_heavy, res["positions"])
        if min_dist[r] < JAM_MIN_DIST_NM:
            logger.warning(
                f"[{tag}] replica {r} in {windows[task['state']]}: host–guest "
                f"min distance {min_dist[r] * 10:.2f} Å (jammed?)"
            )
        if res["half_step"]:
            n_half[0] += 1
        return reduced_potentials(
            ladder, beta, res["positions"], res["ugg"], res["uge"]
        )

    def snapshot(final=False):
        st = {
            "tag": tag,
            "windows": windows,
            "replica_at_state": list(coord.replica_at),
            "frames": list(coord.frames),
            "targets": list(coord.targets),
            "cycles": list(coord.cycles),
            "min_host_guest_nm": [None if math.isnan(x) else x for x in min_dist],
            "half_step_retries": n_half[0],
            "stats": coord.stats(),
            "elapsed_s": time.time() - t_start,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "complete": bool(final),
        }
        _write_json(state_path, st)
        return st

    def on_result(task, res):
        if time.time() - last_save[0] > STATE_SAVE_S:
            last_save[0] = time.time()
            snapshot()
            fr = sum(coord.frames)
            logger.info(
                f"[{tag}] REMD: {fr}/{sum(targets)} frames, "
                f"{coord.n_cycles} cycles, round trips {int(coord.round_trips.sum())}"
            )

    logger.info(
        f"[{tag}] REMD: {K} states ({windows[0]}..{windows[-1]}), {n_workers} "
        f"worker(s), {cfg.remd_cycle_ps} ps cycles ({cpf} per frame), "
        f"rest2={'on' if ladder.has_rest2 else 'off'}"
    )
    own = backend is None
    if own:
        backend = PoolBackend(cfg, setup, n_workers, configs, log_dir, tag)
    elif backend == "inline":
        backend = InlineBackend(CycleRunner(cfg, setup), configs)
    try:
        drive(coord, backend, energy_fn, n_workers, on_result)
    finally:
        if own:
            backend.close()
        snapshot(final=coord.done())
    st = coord.stats()
    mixing = dict(st["mixing"])
    mean_ns = (
        float(np.mean(coord.cycles)) * float(cfg.remd_cycle_ps) / 1000.0
        if K > 0
        else 0.0
    )
    rms_dk = float(mixing["rms_displacement"])
    eff_dk = (rms_dk**2 / (2.0 * mean_ns)) if mean_ns > 0 else None
    est_rt_ns = (
        ((K - 1) ** 2 / eff_dk)
        if (eff_dk is not None and eff_dk > 0 and K > 1)
        else None
    )
    n_att = sum(1 for w in windows if w.startswith("a"))
    att_to_pull = (
        float(sum(1 for r in range(n_att) if coord.state_of[r] >= n_att) / n_att)
        if (0 < n_att < K)
        else None
    )
    mixing.update(
        {
            "mean_ns_per_replica": mean_ns,
            "effective_Dk_states2_per_ns": eff_dk,
            "est_round_trip_ns": est_rt_ns,
            "attach_pull_crossing_frac": att_to_pull,
        }
    )
    summary = {
        "tag": tag,
        "windows": windows,
        "n_workers": n_workers,
        "remd_cycle_ps": float(cfg.remd_cycle_ps),
        "pair_acceptance": [
            {"pair": [windows[i], windows[i + 1]], "acceptance": a, "attempts": n}
            for i, (a, n) in enumerate(zip(st["pair_acceptance"], st["pair_attempts"]))
        ],
        "preflight_acceptance": accept,
        "round_trips_total": st["round_trips_total"],
        "round_trips_per_replica": st["round_trips"],
        "mean_residence_cycles": dict(zip(windows, st["mean_residence_cycles"])),
        "mean_active_residence_cycles": dict(
            zip(windows, st["mean_active_residence_cycles"])
        ),
        "mixing": mixing,
        "random_pair_acceptance": (
            st["random_accepts"] / st["random_attempts"]
            if st["random_attempts"]
            else None
        ),
        "n_cycles": st["n_cycles"],
        "half_step_retries": n_half[0],
        "elapsed_s": time.time() - t_start,
    }
    _write_json(out_dir / SUMMARY_JSON, summary)
    dk_s = f"{eff_dk:.1f} states²/ns" if eff_dk is not None else "n/a"
    rt_s = f"{est_rt_ns:.0f} ns" if est_rt_ns is not None else "n/a"
    logger.info(
        f"[{tag}] REMD done: {st['n_cycles']} cycles, "
        f"{st['round_trips_total']} round trips, "
        f"RMS Δk={rms_dk:.1f} states (D_k={dk_s}, est τ_RT={rt_s}, "
        f"zero-cross cuts={mixing['interior_zero_crossings']}) → {out_dir / SUMMARY_JSON}"
    )
    return summary

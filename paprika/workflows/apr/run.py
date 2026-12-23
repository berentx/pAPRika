"""
Per-(tag, window) production runner.

Each worker: load system.xml + system.pdb → minimize → 100 ps NVT
equilibration → `--ns` ns NPT production. Outputs go to
<tag>/windows/<window>/{minimized.pdb, equilibration.{pdb,rst},
production.{pdb,rst,dcd,log}}. Idempotent — skips if production.pdb exists.
"""

from __future__ import annotations

import contextlib
import fnmatch
import io
import json
import logging
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from ..common.engine import (
    MinimizationError,
    check_cupotential_box,
    check_minimized_state,
    convert_system,
    langevin_integrator,
    minimize_energy,
    monte_carlo_barostat,
)
from ..common.openmm_run import (
    atomic_write_text,
    dcd_frame_count,
    make_simulation,
    truncate_dcd,
)
from . import rest2
from .config import FRAME_PS, Config  # noqa: F401 (FRAME_PS: tests patch it)
from .dispatch import JobsFailed, run_equil_pool, run_window_pool
from .paths import paths
from .restraints import check_phase_sharing

logger = logging.getLogger("run")

# A window whose minimization landed above this is stuck in an LJ singularity —
# healthy solvated windows here sit near -1.3e5 kJ/mol, and a stuck one stays at
# 1e12+ and then NaNs a few hundred steps into equilibration.
STUCK_ENERGY_KJ = 0.0
# Implicit solvent (GB, no water) has no large negative solvent energy: a
# healthy minimized host-guest complex sits at O(1e2-1e3) kJ/mol, so only a
# clearly singular energy counts as stuck there.
STUCK_ENERGY_KJ_IMPLICIT = 1.0e6


def _stuck_threshold(sim) -> float:
    periodic = sim.system.usesPeriodicBoundaryConditions()
    return STUCK_ENERGY_KJ if periodic else STUCK_ENERGY_KJ_IMPLICIT


def _nudge_clashes(positions_nm, topology, cutoff=0.15, target=0.16, passes=20):
    """Push apart non-bonded atom pairs closer than `cutoff` nm.

    Window coordinates come from translating the guest along the pull axis and
    re-solvating, which occasionally leaves a host–guest or solvent–solute pair
    at ~0.03 nm. That is inside the r^-12 singularity, where the L-BFGS
    minimizer cannot recover — the gradient is ~1e15 kJ/mol/nm and it stalls at
    a still-exploding energy. Displacing the offenders to a normal contact
    distance (a few tenths of an Å) puts the structure back in the minimizer's
    basin; the restrained equilibration then relaxes the pose properly.

    Returns (positions, n_passes_used, max_displacement_nm).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    bonded = {frozenset((b[0].index, b[1].index)) for b in topology.bonds()}
    x0 = np.array(positions_nm)
    x = x0.copy()
    used = passes
    for it in range(passes):
        tree = cKDTree(x)
        pairs = [
            (i, j)
            for i, j in tree.query_pairs(cutoff, output_type="ndarray")
            if frozenset((int(i), int(j))) not in bonded
        ]
        if not pairs:
            used = it
            break
        for i, j in pairs:
            v = x[j] - x[i]
            d = float(np.linalg.norm(v))
            if d < 1e-6:
                # Exactly coincident: pick a deterministic direction so a rerun
                # of the same window reproduces the same structure.
                v = np.random.default_rng(int(i) * 7919 + int(j)).normal(size=3)
                d = float(np.linalg.norm(v))
            shift = v / d * ((target - d) / 2.0)
            x[i] -= shift
            x[j] += shift
    return x, used, float(np.abs(x - x0).max())


def _minimize_with_clash_recovery(sim, window_dir: Path) -> None:
    """Minimize; if energy or residual force is still unacceptable, nudge
    steric clashes and retry. Raises :class:`MinimizationError` with clear
    energy/force/atom diagnostics if minimization still fails.
    """
    tol = 1.0 * unit.kilojoules_per_mole / unit.nanometer
    system_xml = window_dir / "system.xml"
    e_limit = _stuck_threshold(sim)

    def _stock_system():
        with open(system_xml) as f:
            return openmm.XmlSerializer.deserialize(f.read())

    stock = _stock_system if system_xml.exists() else None

    minimize_energy(
        sim,
        tolerance=tol,
        max_iterations=10000,
        stock_system=stock,
        where=window_dir.name,
    )
    try:
        check_minimized_state(sim, energy_limit=e_limit, where=window_dir.name)
        return
    except MinimizationError as first_exc:
        logger.warning(f"{first_exc} — nudging steric clashes and retrying")

    positions = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
    nudged, passes, max_disp = _nudge_clashes(
        positions.value_in_unit(unit.nanometer), sim.topology
    )
    sim.context.setPositions(nudged * unit.nanometer)
    minimize_energy(
        sim,
        tolerance=tol,
        max_iterations=10000,
        stock_system=stock,
        where=window_dir.name,
    )
    try:
        e_after, f_after = check_minimized_state(
            sim, energy_limit=e_limit, where=window_dir.name
        )
    except MinimizationError as retry_exc:
        raise MinimizationError(
            f"[{window_dir.name}] minimization failed after clash nudge "
            f"({passes} passes, max displacement {max_disp * 10:.2f} Å): "
            f"{retry_exc}"
        ) from retry_exc
    logger.warning(
        f"[{window_dir.name}] clash nudge recovered: {passes} passes, "
        f"max displacement {max_disp * 10:.2f} Å → E = {e_after:.1f} kJ/mol, "
        f"max|F| = {f_after:.1f} kJ/(mol·nm)"
    )


# A guest whose heavy atoms sit closer than this to the host after minimization is
# mechanically jammed — threaded into the macrocycle wall rather than resting
# against it. Measured separation is bimodal with a wide gap: jammed windows land
# at 2.12–2.19 Å and clean ones at 2.88–5.15 Å, so 2.5 Å discriminates with ~0.3 Å
# margin on both sides. Such a window minimizes to a perfectly finite energy
# (~1250 kcal/mol above its neighbours) and runs to completion without complaint,
# so nothing else in the pipeline notices; its dU/dλ is meaningless.
JAM_MIN_DIST_NM = 0.25

_SOLUTE_RESNAMES = ("DM1", "DM2", "DM3")


def _iter_atoms(topology):
    """Atoms of an OpenMM topology (`.atoms()` is a method) or an mdtraj one
    (`.atoms` is a property) — the diagnostic scripts use mdtraj."""
    atoms = topology.atoms
    return atoms() if callable(atoms) else atoms


def _is_hydrogen(atom) -> bool:
    return atom.element is not None and atom.element.symbol == "H"


def _solute_indices(cfg: Config, topology) -> list:
    """Host + optional co-solute + guest + dummy atom indices. Identical set
    and ordering in every window (solvation appends water after them), which
    is what makes the cross-window solute transplant in `_unjam` valid."""
    keep = (
        (cfg.host_resname,)
        + cfg.cosolute_resnames()
        + (cfg.guest_resname,)
        + _SOLUTE_RESNAMES
    )
    return [a.index for a in _iter_atoms(topology) if a.residue.name in keep]


def _host_guest_min_dist(cfg: Config, positions_nm, topology) -> float:
    """Smallest (host + optional co-solute)↔guest heavy-atom distance (nm)."""
    import numpy as np
    from scipy.spatial import cKDTree

    stationary = (cfg.host_resname,) + cfg.cosolute_resnames()
    host = [
        a.index
        for a in _iter_atoms(topology)
        if a.residue.name in stationary and not _is_hydrogen(a)
    ]
    guest = [
        a.index
        for a in _iter_atoms(topology)
        if a.residue.name == cfg.guest_resname and not _is_hydrogen(a)
    ]
    x = np.asarray(positions_nm)
    d, _ = cKDTree(x[guest]).query(x[host], k=1)
    return float(d.min())


def _load_donor_positions_nm(path: Path) -> np.ndarray:
    """Load atomic positions (nm) from an OpenMM XML state (.rst) or PDB."""
    if path.suffix == ".rst":
        with open(path) as f:
            state = openmm.XmlSerializer.deserialize(f.read())
        return np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=float
        )
    pdb = app.PDBFile(str(path))
    return np.asarray(
        pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=float
    )


# Maximum recursive depth for on-demand neighbour equilibration inside
# `_reseed_from_neighbors` (prevents unbounded cascading across a broken ladder).
_MAX_RESEED_DEPTH = 2


@contextlib.contextmanager
def _window_equil_lock(window_dir: Path, *, blocking: bool = True):
    """Advisory per-window lock around equilibration (`<window>/.equil.lock`).

    Yields ``True`` when the lock is acquired, or ``False`` when ``blocking=False``
    and another worker is currently equilibrating this window. Prevents duplicate
    GPU work and concurrent writes when `_reseed_from_neighbors` checks whether a
    neighbour can be equilibrated on demand.
    """
    if fcntl is None:
        yield True
        return
    lock_path = window_dir / ".equil.lock"
    fd = open(lock_path, "a+")
    mode = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = False
    try:
        try:
            fcntl.flock(fd.fileno(), mode)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fd.close()


def _donor_solute_pose(cfg: Config, window_dir: Path, topology, n_solute: int):
    """Solute coordinates (nm) from the nearest λ-neighbour that is itself clean.

    Searches neighbours (±1, ±2, ±3, ±4) in two passes:
      1. equilibrated coordinates (``equilibration.rst``) — preferred
      2. minimized or initial coordinates (``minimized.pdb``, ``system.pdb``) —
         available even when neighbours have not finished equilibration yet.

    Only the solute (host + guest + dummies) is copied; the target window keeps
    its own solvent box because each pull window is solvated independently.
    Yields ``(donor_label, solute_positions_nm)`` best-neighbour-first.
    """
    name = window_dir.name
    phase, num = name[0], int(name[1:])
    offsets = (-1, 1, -2, 2, -3, 3, -4, 4)

    # Pass 1: equilibrated neighbours; Pass 2: minimized / initial neighbours.
    source_passes = (("equilibration.rst",), ("minimized.pdb", "system.pdb"))
    for sources in source_passes:
        for delta in offsets:
            cand = window_dir.parent / f"{phase}{num + delta:03d}"
            if not cand.is_dir():
                continue
            for src in sources:
                p = cand / src
                if not p.exists():
                    continue
                try:
                    pos = _load_donor_positions_nm(p)
                except Exception as exc:
                    logger.warning(
                        f"[{name}] failed to read donor {cand.name}/{src}: {exc}"
                    )
                    continue
                if len(pos) < n_solute or not np.all(np.isfinite(pos[:n_solute])):
                    continue
                d_min = _host_guest_min_dist(cfg, pos, topology)
                if d_min < JAM_MIN_DIST_NM:
                    logger.warning(
                        f"[{name}] donor {cand.name}/{src} is jammed "
                        f"(host–guest min {d_min * 10:.2f} Å); skipping"
                    )
                    continue
                yield f"{cand.name}/{src}", pos[:n_solute]


def _try_transplant_solute(
    cfg: Config,
    sim,
    window_dir: Path,
    base_positions_nm: np.ndarray,
    n_solute: int,
    donor_label: str,
    donor_solute: np.ndarray,
) -> bool:
    """Apply `donor_solute` onto `base_positions_nm`, re-minimize, and verify
    the guest is no longer jammed. Returns True on success."""
    pos = base_positions_nm.copy()
    pos[:n_solute] = donor_solute
    sim.context.setPositions(pos * unit.nanometer)
    try:
        _minimize_with_clash_recovery(sim, window_dir)
    except MinimizationError as exc:
        logger.warning(
            f"[{window_dir.name}] donor {donor_label} failed minimization: {exc}"
        )
        return False
    cur = np.asarray(
        sim.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer),
        dtype=float,
    )
    d = _host_guest_min_dist(cfg, cur, sim.topology)
    logger.warning(
        f"[{window_dir.name}] reseeded from {donor_label}: "
        f"host–guest min now {d * 10:.2f} Å"
    )
    return d >= JAM_MIN_DIST_NM


def _reseed_from_neighbors(
    cfg: Config,
    sim,
    window_dir: Path,
    *,
    reason: str,
    base_positions_nm: np.ndarray | None = None,
    gpu_index: str | None = None,
    _reseed_depth: int = 0,
) -> None:
    """Copy a clean solute pose from a neighbouring window (equilibrated first,
    then minimized/initial) onto this window's solvent and re-minimize.

    If no clean donor is already on disk and ``gpu_index`` is supplied (within
    ``_MAX_RESEED_DEPTH``), equilibrates the nearest idle neighbour window
    (−1, +1, −2, +2) on demand under a non-blocking per-window lock and copies
    its fresh ``equilibration.rst`` solute pose. Neighbours currently being
    equilibrated by another worker are skipped (not raced) so the pool-level
    retry pass can reseed from them once they finish.
    """
    n_solute = len(_solute_indices(cfg, sim.topology))
    if base_positions_nm is None:
        base_positions_nm = np.asarray(
            sim.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(unit.nanometer),
            dtype=float,
        )

    tried = []
    for donor_label, donor_solute in _donor_solute_pose(
        cfg, window_dir, sim.topology, n_solute
    ):
        tried.append(donor_label)
        if _try_transplant_solute(
            cfg, sim, window_dir, base_positions_nm, n_solute, donor_label, donor_solute
        ):
            return

    if gpu_index is not None and _reseed_depth < _MAX_RESEED_DEPTH:
        name = window_dir.name
        phase, num = name[0], int(name[1:])
        for delta in (-1, 1, -2, 2):
            cand = window_dir.parent / f"{phase}{num + delta:03d}"
            if (
                not cand.is_dir()
                or not (cand / "system.xml").exists()
                or not (cand / "system.pdb").exists()
                or (cand / "equilibration.rst").exists()
            ):
                continue
            with _window_equil_lock(cand, blocking=False) as acquired:
                if not acquired:
                    logger.info(
                        f"[{name}] neighbour {cand.name} is currently equilibrating "
                        f"in another worker; deferring inline equilibration"
                    )
                    continue
                if not (cand / "equilibration.rst").exists():
                    logger.warning(
                        f"[{name}] no clean donor on disk; equilibrating idle "
                        f"neighbour {cand.name} on demand (depth {_reseed_depth + 1})"
                    )
                    try:
                        _run_minimize_and_equil(
                            cfg,
                            cand,
                            gpu_index,
                            _reseed_depth=_reseed_depth + 1,
                            _lock_held=True,
                        )
                    except Exception as exc:
                        logger.warning(
                            f"[{name}] on-demand equilibration of {cand.name} "
                            f"failed: {exc}"
                        )
                        continue
            rst = cand / "equilibration.rst"
            if not rst.exists():
                continue
            try:
                pos = _load_donor_positions_nm(rst)
            except Exception as exc:
                logger.warning(
                    f"[{name}] failed to read {cand.name}/equilibration.rst: {exc}"
                )
                continue
            if len(pos) < n_solute or not np.all(np.isfinite(pos[:n_solute])):
                continue
            d_min = _host_guest_min_dist(cfg, pos, sim.topology)
            if d_min < JAM_MIN_DIST_NM:
                continue
            donor_label = f"{cand.name}/equilibration.rst(on-demand)"
            tried.append(donor_label)
            if _try_transplant_solute(
                cfg,
                sim,
                window_dir,
                base_positions_nm,
                n_solute,
                donor_label,
                pos[:n_solute],
            ):
                return

    donors_str = ", ".join(tried) if tried else "none available"
    raise MinimizationError(
        f"[{window_dir.name}] recovery failed after searching neighbours "
        f"({donors_str}); trigger: {reason}"
    )


def _unjam(
    cfg: Config,
    sim,
    window_dir: Path,
    base_positions_nm: np.ndarray | None = None,
    *,
    gpu_index: str | None = None,
    _reseed_depth: int = 0,
) -> None:
    """Detect a mechanically jammed guest and reseed the solute from a neighbour.

    Runs after minimization. Raises if the jam survives every donor, so the window
    fails loudly instead of contributing a meaningless dU/dλ to the TI integral.
    """
    cur = np.asarray(
        sim.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer),
        dtype=float,
    )
    d = _host_guest_min_dist(cfg, cur, sim.topology)
    if d >= JAM_MIN_DIST_NM:
        return

    reason = (
        f"guest jammed in host wall "
        f"(host–guest min {d * 10:.2f} Å < {JAM_MIN_DIST_NM * 10:.2f} Å)"
    )
    logger.warning(
        f"[{window_dir.name}] {reason} — reseeding solute from a neighbouring window"
    )
    _reseed_from_neighbors(
        cfg,
        sim,
        window_dir,
        reason=reason,
        base_positions_nm=base_positions_nm,
        gpu_index=gpu_index,
        _reseed_depth=_reseed_depth,
    )


def _window_simulation(
    cfg: Config, window_dir: Path, pdb_name: str, timestep_ps_: float, gpu_index: str
) -> app.Simulation:
    """Simulation for one window: system.xml + barostat (1 bar, periodic
    systems only) + Langevin (1/ps) at cfg.temperature_K on cfg.platform,
    positions (and box) from `pdb_name`."""
    temp = float(cfg.temperature_K) * unit.kelvin
    with open(window_dir / "system.xml") as f:
        system = openmm.XmlSerializer.deserialize(f.read())
    coords = app.PDBFile(str(window_dir / pdb_name))
    meta = _rest2_meta(cfg, window_dir, system)
    if cfg.engine == "openmm":
        if system.usesPeriodicBoundaryConditions():
            system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, temp))
        integrator = openmm.LangevinMiddleIntegrator(
            temp, 1.0 / unit.picoseconds, timestep_ps_ * unit.picoseconds
        )
    else:
        system.addForce(monte_carlo_barostat(cfg.engine, 1.0 * unit.bar, temp))
        system = convert_system(system, cfg.engine)
        integrator = langevin_integrator(
            cfg.engine, temp, 1.0 / unit.picoseconds, timestep_ps_ * unit.picoseconds
        )
    sim = make_simulation(
        coords.topology,
        system,
        integrator,
        platform=cfg.platform,
        device_index=gpu_index,
    )
    sim.context.setPositions(coords.positions)
    if meta is not None:
        # Context parameters are not part of the saved States, so the window's
        # scale is (re)applied on every Context from rest2.json.
        rest2.set_scale(sim.context, float(meta["s"]))
    return sim


def _rest2_meta(cfg: Config, window_dir: Path, system) -> dict | None:
    """rest2.json of a REST2 window (None otherwise), after checking that the
    system, the metadata and the config agree."""
    meta = rest2.read_meta(window_dir)
    in_system = rest2.has_rest2(system)
    if (meta is not None) != in_system:
        raise RuntimeError(
            f"[{window_dir.name}] rest2.json and system.xml disagree about REST2 "
            f"— delete system.xml (and rest2.json) and rerun init"
        )
    is_pull = window_dir.name.startswith("p")
    if is_pull and bool(cfg.rest2) != (meta is not None):
        raise RuntimeError(
            f"[{window_dir.name}] config has rest2: {cfg.rest2} but the window "
            f"was built {'with' if meta else 'without'} REST2 — rebuild the "
            f"pull windows' system.xml (init) or restore the config"
        )
    is_attach = window_dir.name.startswith("a")
    if is_attach and cfg.rest2_attach_ramp() != (meta is not None):
        raise RuntimeError(
            f"[{window_dir.name}] config has rest2_ramp_phase: "
            f"{cfg.rest2_ramp_phase} (rest2: {cfg.rest2}) but the attach window "
            f"was built {'with' if meta else 'without'} REST2 — rebuild the "
            f"attach windows' system.xml (init) or restore the config"
        )
    return meta


def _check_box(cfg: Config, window_dir: Path, box_vectors, fresh: bool) -> None:
    if cfg.engine == "cupotential" and box_vectors is not None:
        check_cupotential_box(box_vectors, 0.9, fresh=fresh, where=window_dir.name)


def _write_pdb(sim: app.Simulation, state, path: Path) -> None:
    """PDB of `state` with the state's CURRENT box in CRYST1 (NPT changes it)."""
    if sim.system.usesPeriodicBoundaryConditions():
        sim.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    buf = io.StringIO()
    app.PDBFile.writeFile(sim.topology, state.getPositions(), buf, keepIds=True)
    atomic_write_text(path, buf.getvalue())


def _run_minimize_and_equil(
    cfg: Config,
    window_dir: Path,
    gpu_index: str,
    *,
    _reseed_depth: int = 0,
    _lock_held: bool = False,
) -> None:
    if (window_dir / "equilibration.rst").exists():
        return
    lock_cm = (
        contextlib.nullcontext(True)
        if _lock_held
        else _window_equil_lock(window_dir, blocking=True)
    )
    with lock_cm:
        if (window_dir / "equilibration.rst").exists():
            return
        temp = float(cfg.temperature_K) * unit.kelvin
        sim = _window_simulation(cfg, window_dir, "system.pdb", 0.002, gpu_index)
        if sim.system.usesPeriodicBoundaryConditions():
            _check_box(
                cfg,
                window_dir,
                sim.context.getState().getPeriodicBoxVectors(),
                fresh=not window_dir.name.startswith("a"),
            )

        init_pos_nm = np.asarray(
            sim.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(unit.nanometer),
            dtype=float,
        )
        try:
            _minimize_with_clash_recovery(sim, window_dir)
        except MinimizationError as exc:
            logger.warning(
                f"[{window_dir.name}] initial minimization failed ({exc}); "
                f"searching neighbouring windows for clean coordinates"
            )
            _reseed_from_neighbors(
                cfg,
                sim,
                window_dir,
                reason=str(exc),
                base_positions_nm=init_pos_nm,
                gpu_index=gpu_index,
                _reseed_depth=_reseed_depth,
            )
        _unjam(
            cfg,
            sim,
            window_dir,
            base_positions_nm=init_pos_nm,
            gpu_index=gpu_index,
            _reseed_depth=_reseed_depth,
        )
        _write_pdb(
            sim, sim.context.getState(getPositions=True), window_dir / "minimized.pdb"
        )

        sim.context.setVelocitiesToTemperature(temp)
        sim.reporters.append(
            app.StateDataReporter(
                str(window_dir / "equilibration.log"),
                5000,
                step=True,
                kineticEnergy=True,
                potentialEnergy=True,
                totalEnergy=True,
                temperature=True,
            )
        )
        # Default 500 ps at 2 fs — matches the paprika reference's per-window
        # equilibration (100 ps was too short for the αCD to relax).
        sim.step(int(round(float(cfg.window_equil_ps) / 0.002)))

        # Unwrapped positions: restraint forces are non-periodic, and the
        # host–guest distance check must not see molecules split by the box.
        state = sim.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        d_post = _host_guest_min_dist(
            cfg,
            np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),
            sim.topology,
        )
        if d_post < JAM_MIN_DIST_NM:
            raise RuntimeError(
                f"[{window_dir.name}] guest jammed after equilibration "
                f"(host–guest min {d_post * 10:.2f} Å) — refusing to write "
                f"equilibration.rst; production would sample a wall-threaded pose"
            )
        _write_pdb(sim, state, window_dir / "equilibration.pdb")
        atomic_write_text(
            window_dir / "equilibration.rst", openmm.XmlSerializer.serialize(state)
        )


CHECKPOINT = "production.chk"  # JSON: {"frames": N, "state": <State XML>}


def _report_steps(timestep_ps_: float) -> int:
    """DCD interval that keeps frames FRAME_PS apart at the given timestep, so a
    window rerun at a reduced timestep still yields an analysis-compatible
    trajectory (same frame spacing, same frame count)."""
    return int(round(FRAME_PS / timestep_ps_))


def _target_frames(ns: float) -> int:
    return int(round(ns * 1000.0 / FRAME_PS))


def _write_checkpoint(window_dir: Path, frames: int, state_xml: str) -> None:
    atomic_write_text(
        window_dir / CHECKPOINT, json.dumps({"frames": int(frames), "state": state_xml})
    )


def _resume_point(window_dir: Path) -> tuple[int, str | None]:
    """(frames, state_xml) to resume production from, or (0, None) for a
    fresh start.

    Source of truth is production.chk, which records how many DCD frames its
    state corresponds to. Windows produced before checkpoints existed have
    only production.rst (written at the end of a completed pass); for those
    the DCD frame count is the resume point, as before.
    """
    chk = window_dir / CHECKPOINT
    dcd_frames = dcd_frame_count(window_dir / "production.dcd")
    if chk.exists():
        data = json.loads(chk.read_text())
        frames, state_xml = int(data["frames"]), data["state"]
    elif (window_dir / "production.rst").exists() and dcd_frames > 0:
        frames, state_xml = dcd_frames, (window_dir / "production.rst").read_text()
    else:
        return 0, None
    if dcd_frames < frames:
        raise RuntimeError(
            f"[{window_dir.name}] production.dcd has {dcd_frames} frames but the "
            f"checkpoint is at frame {frames} — trajectory lost data; refusing "
            f"to resume (delete production.* to redo this window)"
        )
    if rest2.read_meta(window_dir) is not None:
        n_duds = rest2.duds_count(window_dir)
        if n_duds < frames:
            raise RuntimeError(
                f"[{window_dir.name}] {rest2.DUDS} has {n_duds} records but the "
                f"checkpoint is at frame {frames} — REST2 dU/ds data lost; "
                f"refusing to resume (delete production.* and {rest2.DUDS} to "
                f"redo this window)"
            )
    return frames, state_xml


def completed_frames(window_dir: Path) -> int:
    """Production frames that are safely on disk (checkpointed)."""
    return _resume_point(window_dir)[0]


def _legacy_stateless_frames(window_dir: Path) -> int:
    """Frames of a DCD with neither checkpoint nor production.rst. The old
    runner treated such a window as done once the DCD reached the target, so
    a complete one must not be deleted; it just cannot be extended."""
    if (window_dir / CHECKPOINT).exists() or (window_dir / "production.rst").exists():
        return 0
    return dcd_frame_count(window_dir / "production.dcd")


def _production_complete(window_dir: Path, ns: float) -> bool:
    """True if production already holds at least `ns` of checkpointed
    trajectory. Used so extension runs (larger --ns) aren't skipped."""
    target = _target_frames(ns)
    return (
        completed_frames(window_dir) >= target
        or _legacy_stateless_frames(window_dir) >= target
    )


def _run_production(cfg: Config, window_dir: Path, ns: float, gpu_index: str) -> None:
    """Run production to `ns`, retrying once at half timestep if it blows up.

    A handful of pull windows NaN a few ps into production at the HMR 4 fs
    timestep even though minimization and the 2 fs equilibration were clean —
    the restrained guest sits in a tight spot in the host and 4 fs is marginal
    there. Rerunning at 2 fs samples the same thermodynamic state, and
    `_report_steps` keeps the frame spacing identical so analysis is
    unaffected. Only the failed pass is rolled back: the DCD is truncated and
    the checkpoint restored to where this pass started, so frames from
    earlier completed passes (e.g. before an extension) are kept.
    """
    chk = window_dir / CHECKPOINT
    start_frames, start_state = _resume_point(window_dir)
    start_chk = chk.read_text() if chk.exists() else None
    try:
        _production_pass(cfg, window_dir, ns, gpu_index, cfg.timestep_ps())
        return
    except openmm.OpenMMException as exc:
        if "nan" not in str(exc).lower():
            raise
        half = cfg.timestep_ps() / 2.0
        logger.warning(
            f"[{window_dir.name}] production diverged at "
            f"{cfg.timestep_ps() * 1000:.1f} fs ({exc}); rolling back to frame "
            f"{start_frames} and retrying this pass at {half * 1000:.1f} fs"
        )

    dcd = window_dir / "production.dcd"
    if start_frames == 0:
        for stale in ("production.dcd", CHECKPOINT, "production.rst", rest2.DUDS):
            (window_dir / stale).unlink(missing_ok=True)
    else:
        truncate_dcd(dcd, start_frames)
        if rest2.read_meta(window_dir) is not None:
            rest2.truncate_duds(window_dir, start_frames)
        if start_chk is not None:
            atomic_write_text(chk, start_chk)
        else:
            _write_checkpoint(window_dir, start_frames, start_state)
    _production_pass(cfg, window_dir, ns, gpu_index, half)


def _production_pass(
    cfg: Config, window_dir: Path, ns: float, gpu_index: str, timestep_ps_: float
) -> None:
    """Run production until the trajectory holds `ns`. EXTENDS an existing run
    rather than redoing it: resumes from the checkpoint, truncating any DCD
    frames written after it (an interrupted pass), and appends. A checkpoint
    (state + frame count) is written every cfg.checkpoint_ps."""
    report_steps = _report_steps(timestep_ps_)
    target = _target_frames(ns)
    dcd = window_dir / "production.dcd"

    frames, state_xml = _resume_point(window_dir)
    if state_xml is None and _legacy_stateless_frames(window_dir) >= target:
        logger.info(
            f"[{window_dir.name}] production.dcd already holds ≥ {ns} ns "
            f"(no restart state; cannot be extended) — skipping"
        )
        return
    if frames >= target:
        logger.info(
            f"[{window_dir.name}] production already "
            f"{frames * FRAME_PS / 1000:.1f} ns ≥ target {ns} ns — skipping"
        )
        return

    sim = _window_simulation(cfg, window_dir, "minimized.pdb", timestep_ps_, gpu_index)
    meta = rest2.read_meta(window_dir)
    if state_xml is not None:
        if dcd_frame_count(dcd) > frames:
            logger.warning(
                f"[{window_dir.name}] truncating production.dcd from "
                f"{dcd_frame_count(dcd)} to checkpointed {frames} frames"
            )
        # Always reconcile, even when the complete-frame count already matches:
        # OpenMM bumps the header before writing a frame, so a crash mid-frame
        # leaves header = N+1 plus a partial record that an append would follow.
        truncate_dcd(dcd, frames)
        if meta is not None:
            rest2.truncate_duds(window_dir, frames)
        sim.context.setState(openmm.XmlSerializer.deserialize(state_xml))
        logger.info(
            f"[{window_dir.name}] extending production "
            f"{frames * FRAME_PS / 1000:.2f} → {ns} ns"
        )
    else:
        # No checkpoint: any DCD on disk is an orphan of a pass that died
        # before its first checkpoint — start over from equilibration.
        dcd.unlink(missing_ok=True)
        (window_dir / rest2.DUDS).unlink(missing_ok=True)
        with open(window_dir / "equilibration.rst") as f:
            sim.context.setState(openmm.XmlSerializer.deserialize(f.read()))
        logger.info(
            f"[{window_dir.name}] production {ns} ns (fresh, "
            f"{timestep_ps_ * 1000:.1f} fs timestep)"
        )
    if sim.system.usesPeriodicBoundaryConditions():
        _check_box(
            cfg,
            window_dir,
            sim.context.getState().getPeriodicBoxVectors(),
            fresh=False,
        )
    if meta is not None:
        # setState must not have moved the scale (States carry no parameters
        # here, but a hand-made one could): production samples the window's s.
        rest2.set_scale(sim.context, float(meta["s"]))
        if abs(rest2.get_scale(sim.context) - float(meta["s"])) > 1e-12:
            raise RuntimeError(f"[{window_dir.name}] REST2 scale not applied")
    # Report schedule is relative to this pass.
    sim.currentStep = 0
    sim.reporters.append(app.DCDReporter(str(dcd), report_steps, append=frames > 0))
    duds_reporter = None
    if meta is not None:
        # Same interval as the DCD → one dU/ds record per frame.
        duds_reporter = rest2.Rest2Reporter(
            window_dir / rest2.DUDS,
            report_steps,
            float(meta["s"]),
            float(meta.get("delta", rest2.DELTA)),
            append=frames > 0,
        )
        sim.reporters.append(duds_reporter)
    sim.reporters.append(
        app.StateDataReporter(
            open(window_dir / "production.log", "a" if frames > 0 else "w"),
            1000,
            step=True,
            kineticEnergy=True,
            potentialEnergy=True,
            totalEnergy=True,
            temperature=True,
            speed=True,
        )
    )

    chunk_frames = max(1, int(round(float(cfg.checkpoint_ps) / FRAME_PS)))
    while frames < target:
        n = min(chunk_frames, target - frames)
        sim.step(n * report_steps)
        frames += n
        if duds_reporter is not None:
            duds_reporter.sync()
        # Unwrapped: restraint forces are non-periodic.
        state = sim.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        _write_checkpoint(window_dir, frames, openmm.XmlSerializer.serialize(state))

    atomic_write_text(
        window_dir / "production.rst", openmm.XmlSerializer.serialize(state)
    )
    _write_pdb(sim, state, window_dir / "production.pdb")
    if duds_reporter is not None:
        duds_reporter.close()


def _is_shared_window(cfg: Config, tag: str, window: str) -> tuple[bool, str]:
    """Check if `(tag, window)` is a shared-phase consumer per config.

    Returns (is_shared, source_tag). The decision is purely config-driven —
    no filesystem state — so it's safe in SLURM job arrays where execution
    order isn't guaranteed.
    """
    phase_prefix = window[:1]
    phase = {"a": "attach", "p": "pull", "r": "release"}.get(phase_prefix)
    if phase is None:
        return False, ""
    mapping = (getattr(cfg, "share_phases", None) or {}).get(phase, {})
    if tag in mapping:
        source = mapping[tag]
        # Only share if the source tag is actually being run; otherwise this
        # tag must run the phase itself (e.g. tags=[ud,dd] with uu/du dropped).
        if source in cfg.tags:
            return True, source
    return False, ""


def run_window(cfg: Config, tag: str, window: str, ns: float, gpu_index: str) -> None:
    """Run minimize → equil → production for one (tag, window). Worker entry."""
    if window.startswith("r") and not cfg.has_conformational():
        logger.info(
            f"[{tag}/{window}] no conformational restraints — release contributes 0; skipping"
        )
        return
    shared, source = _is_shared_window(cfg, tag, window)
    if shared:
        logger.info(f"[{tag}/{window}] phase shared from {source}; skipping run")
        return
    P = paths(cfg)
    T = P.tag(tag)
    d = T.windows_dir / window
    if not (d / "system.xml").exists():
        raise RuntimeError(f"[{tag}/{window}] system.xml missing — run init")
    if _production_complete(d, ns):
        logger.info(f"[{tag}/{window}] production already ≥ {ns} ns, skipping")
        return
    logger.info(f"[{tag}/{window}] minimize + equil + production ({ns} ns)")
    _run_minimize_and_equil(cfg, d, gpu_index)
    _run_production(cfg, d, ns, gpu_index)


# ── Stage entry ──────────────────────────────────────────────────────────────


def _window_patterns(window_filter: str) -> list[str] | None:
    """None for "all", else the comma-separated names / fnmatch patterns."""
    if window_filter == "all":
        return None
    pats = [p.strip() for p in window_filter.split(",") if p.strip()]
    if not pats:
        raise RuntimeError(f"empty --window selection {window_filter!r}")
    return pats


def _enumerate_jobs(cfg: Config, tags: list[str], window_filter: str, ns: float | None):
    """(tag, window, ns) for every selected window not yet at its target.

    `window_filter` is "all" or a comma list of window names / shell-style
    patterns. `ns` None means each window's configured per-phase length
    (cfg.ns_attach / ns_pull / ns_release); a number applies to every
    selected window.
    """
    P = paths(cfg)
    jobs = []
    patterns = _window_patterns(window_filter)
    used = set()
    for tag in tags:
        T = P.tag(tag)
        if not T.windows_dir.exists():
            raise RuntimeError(f"[{tag}] no windows directory — run init first")
        for d in sorted(T.windows_dir.iterdir()):
            if not d.is_dir():
                continue
            w = d.name
            if patterns is not None:
                hits = [p for p in patterns if fnmatch.fnmatchcase(w, p)]
                if not hits:
                    continue
                used.update(hits)
            if not (d / "system.xml").exists():
                if patterns is not None and w in patterns:
                    raise RuntimeError(f"[{tag}/{w}] system.xml missing — run init")
                continue
            w_ns = cfg.phase_ns(w) if ns is None else float(ns)
            if _production_complete(d, w_ns):
                continue
            if w.startswith("r") and not cfg.has_conformational():
                logger.info(
                    f"[{tag}/{w}] no conformational restraints — release contributes 0; "
                    f"not dispatching"
                )
                continue
            shared, source = _is_shared_window(cfg, tag, w)
            if shared:
                logger.info(
                    f"[{tag}/{w}] phase shared from {source}; " f"not dispatching"
                )
                continue
            jobs.append((tag, w, w_ns))
    unused = [p for p in (patterns or []) if p not in used]
    if unused:
        raise RuntimeError(f"window selection {unused} matched nothing in tags {tags}")
    return jobs


def stage_run(cfg: Config, args) -> None:
    """Dispatch every unfinished (tag, window); raises JobsFailed if any
    window fails."""
    P = paths(cfg)
    check_phase_sharing(cfg, P, args.tags)
    if cfg.remd:
        _stage_run_remd(cfg, args)
        return
    jobs = _enumerate_jobs(cfg, args.tags, args.window, args.ns)
    if not jobs:
        logger.info(
            "nothing to run — all windows already ≥ target ns or " "no system.xml found"
        )
        return
    logger.info(f"dispatching {len(jobs)} (tag, window) jobs")
    pending_jobs = list(jobs)
    for run_pass in range(1, 4):
        try:
            run_window_pool(cfg, pending_jobs, log_dir=P.root / "logs")
            break
        except JobsFailed as exc:
            failed_keys = {tuple(lbl.split("/", 1)) for lbl, _, _ in exc.failed}
            retryable = [
                j
                for j in pending_jobs
                if (j[0], j[1]) in failed_keys
                and not (P.tag(j[0]).windows_dir / j[1] / "equilibration.rst").exists()
            ]
            if (
                run_pass < 3
                and retryable
                and len(failed_keys) < len(pending_jobs)
                and len(retryable) == len(failed_keys)
            ):
                logger.warning(
                    f"run pass {run_pass}: {len(retryable)}/{len(pending_jobs)} "
                    f"window(s) failed before equilibration completed — retrying "
                    f"with newly equilibrated neighbours on disk: "
                    f"{[f'{j[0]}/{j[1]}' for j in retryable]}"
                )
                pending_jobs = retryable
                continue
            raise


def _stage_run_remd(cfg: Config, args) -> None:
    """remd: true — equilibrate every attach + pull window, run AsyncRE over
    each tag's attach + pull ladder, then the release windows (if any) on the
    ordinary per-window pool. Raises JobsFailed listing every failure."""
    from . import remd

    if args.window != "all":
        raise RuntimeError(
            f"--window {args.window!r} is not supported with remd: true: the "
            f"attach + pull windows of a tag run as one replica-exchange ladder. "
            f"Run all windows, or set remd: false to run a subset independently"
        )
    P = paths(cfg)
    log_dir = P.root / "logs"
    failed: list = []
    ladders = {}
    eq_jobs = []
    for tag in args.tags:
        T = P.tag(tag)
        if not T.windows_dir.exists():
            raise RuntimeError(f"[{tag}] no windows directory — run init first")
        if not T.pull_done.exists() or _seeding_mode(T) != "shared":
            raise RuntimeError(
                f"[{tag}] remd: true needs shared-topology pull windows; this "
                f"tag was initialised without them — re-run init with remd on "
                f"(see the init error for which files to remove)"
            )
        ladder = remd.ladder_windows(cfg, tag)
        ladders[tag] = ladder
        for w in ladder:
            d = T.windows_dir / w
            if not (d / "system.xml").exists():
                raise RuntimeError(f"[{tag}/{w}] system.xml missing — run init")
            w_ns = cfg.phase_ns(w) if args.ns is None else float(args.ns)
            if _production_complete(d, w_ns):
                continue
            if not (d / "equilibration.rst").exists() and completed_frames(d) == 0:
                eq_jobs.append((tag, w))
    bad_tags = set()
    if eq_jobs:
        logger.info(f"REMD: equilibrating {len(eq_jobs)} ladder window(s)")
        pending_eq = list(eq_jobs)
        for eq_pass in range(1, 4):
            try:
                run_equil_pool(cfg, pending_eq, log_dir)
                break
            except JobsFailed as exc:
                failed_pairs = [tuple(lbl.split("/", 1)) for lbl, _, _ in exc.failed]
                # Retry if at least one window succeeded in this pass, so newly
                # equilibrated neighbours are now on disk as clean reseed donors.
                if eq_pass < 3 and 0 < len(failed_pairs) < len(pending_eq):
                    logger.warning(
                        f"REMD equil pass {eq_pass}: {len(failed_pairs)}/"
                        f"{len(pending_eq)} window(s) failed — retrying with "
                        f"newly equilibrated neighbours on disk: "
                        f"{[f'{t}/{w}' for t, w in failed_pairs]}"
                    )
                    pending_eq = failed_pairs
                    continue
                failed += exc.failed
                bad_tags = {lbl.split("/")[0] for lbl, _, _ in exc.failed}
                break
    for tag in args.tags:
        if tag in bad_tags:
            logger.error(f"[{tag}] REMD skipped: ladder equilibration failed")
            continue
        try:
            remd.run_tag_remd(cfg, tag, ns=args.ns, log_dir=log_dir)
        except Exception as exc:
            logger.exception(f"[{tag}] REMD failed: {exc}")
            failed.append((f"{tag}/remd", 1, str(log_dir / f"remd_{tag}_w*.log")))
    rel = [
        j
        for j in _enumerate_jobs(cfg, args.tags, "all", args.ns)
        if j[1] not in ladders.get(j[0], ())
    ]
    if rel:
        logger.info(f"dispatching {len(rel)} non-ladder (tag, window) jobs")
        try:
            run_window_pool(cfg, rel, log_dir=log_dir)
        except JobsFailed as exc:
            failed += exc.failed
    if failed:
        lines = "\n".join(
            f"  {lbl}: exitcode={c}, log: {log}" for lbl, c, log in failed
        )
        raise JobsFailed(f"[run] {len(failed)} REMD job(s) failed:\n{lines}", failed)


def _seeding_mode(T) -> str:
    from .windows import read_seeding_mode

    return read_seeding_mode(T)

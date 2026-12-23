"""Simulation engines for the explicit-solvent MD stages.

``openmm``      stock OpenMM: NonbondedForce + LangevinMiddleIntegrator +
                MonteCarloBarostat (the behaviour before engines existed).
``cupotential`` NVIDIA's cuPotential OpenMM plugin (``nv_openmm_plugin``): the
                NonbondedForce, integrator and barostat are replaced by the
                plugin's versions when the Simulation is created. system.xml
                files always hold the stock forces, so a project stays readable
                by stock OpenMM and can switch engines between runs.

Plugin constraints checked here (measured on nv-openmm-plugin 0.3.5): PME only
(no implicit solvent / NoCutoff), CUDA only, Ewald tolerance 5e-4 (the
workflow's default), and every box side >= 3 x cutoff — Context creation fails
below that, and a box that shrinks below it during NPT aborts the run.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import openmm

logger = logging.getLogger("engine")

ENGINES = ("openmm", "cupotential")

# Healthy minimized explicit-solvent windows sit at max|F| ~ 1.5e3–3e3 kJ/(mol·nm).
# cuPotential's GPU minimizer can occasionally exit early without raising, leaving
# max|F| ~ 1e5–1e6 kJ/(mol·nm) on a tight contact (which then crashes CUDA on step 1).
MAX_MINIMIZED_FORCE_KJ_PER_MOL_NM = 1.0e4


class EngineError(RuntimeError):
    pass


class MinimizationError(RuntimeError):
    """Raised when energy minimization fails to produce finite, low-force coordinates."""

    pass


# cuPotential's direct-space cell grid needs >= 3 cells per axis of at least
# one cutoff each: Context creation fails for a box side < 3 x cutoff, and a
# run whose box shrinks below it raises "box shrank below the direct-space
# cell-grid minimum".
CUPO_MIN_BOX_CUTOFFS = 3.0
# A freshly solvated (tleap) box compresses during the first NPT ps: on the
# a-but pull windows the box sides went from 34.0 to ~30.2 Å (-11 %). Boxes
# that have not been through NPT yet are therefore checked against
# 3 x cutoff / (1 - CUPO_FRESH_BOX_SHRINK); boxes from an NPT state against
# 3 x cutoff x (1 + CUPO_NPT_MARGIN) for the remaining fluctuation.
CUPO_FRESH_BOX_SHRINK = 0.15
CUPO_NPT_MARGIN = 0.02


def cupotential_import_error() -> str | None:
    """None if nv_openmm_plugin imports and loads, else the reason."""
    try:
        import nv_openmm_plugin as nv

        nv._load()
    except Exception as exc:  # ImportError, missing CUDA libs, ABI mismatch
        return f"{type(exc).__name__}: {exc}"
    return None


def _nv():
    err = cupotential_import_error()
    if err is not None:
        raise EngineError(f"engine 'cupotential' needs nv_openmm_plugin: {err}")
    import nv_openmm_plugin as nv

    return nv


def min_box_side_nm(box_vectors) -> float:
    """Smallest diagonal box length (nm) of rectangular OpenMM box vectors."""
    import openmm.unit as unit

    return min(float(box_vectors[i][i].value_in_unit(unit.nanometer)) for i in range(3))


def check_cupotential_box(box_vectors, cutoff_nm: float, fresh: bool, where: str):
    """Raise EngineError if the box is too small for cuPotential.

    `fresh` = the box has not been through NPT yet (tleap box): allow for the
    initial compression. Otherwise only a small fluctuation margin."""
    side = min_box_side_nm(box_vectors)
    hard = CUPO_MIN_BOX_CUTOFFS * cutoff_nm
    if fresh:
        need = hard / (1.0 - CUPO_FRESH_BOX_SHRINK)
        why = (
            f"a freshly solvated box can shrink by ~{CUPO_FRESH_BOX_SHRINK:.0%} "
            f"in the first NPT ps"
        )
    else:
        need = hard * (1.0 + CUPO_NPT_MARGIN)
        why = f"{CUPO_NPT_MARGIN:.0%} margin for NPT box fluctuations"
    if side < need:
        raise EngineError(
            f"{where}: smallest box side {side * 10:.2f} Å is below "
            f"{need * 10:.2f} Å required by engine 'cupotential' "
            f"({CUPO_MIN_BOX_CUTOFFS:g} x {cutoff_nm * 10:.1f} Å cutoff = "
            f"{hard * 10:.2f} Å hard limit; {why}). Use a larger margin_ang or "
            f"engine: openmm"
        )


def nonbonded_cutoff_nm(system) -> float | None:
    for f in system.getForces():
        if isinstance(f, openmm.NonbondedForce):
            return float(f.getCutoffDistance().value_in_unit(openmm.unit.nanometer))
    return None


def convert_system(system, engine: str):
    """Swap the stock NonbondedForce for cuPotential's (same force group) and
    drop CMMotionRemover (the plugin integrator removes COM motion itself).
    Returns `system` unchanged for engine 'openmm'."""
    if engine == "openmm":
        return system
    if engine != "cupotential":
        raise EngineError(f"unknown engine {engine!r}; valid: {ENGINES}")
    nv = _nv()
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), openmm.CMMotionRemover):
            system.removeForce(i)
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if isinstance(f, openmm.NonbondedForce):
            if f.getNonbondedMethod() != openmm.NonbondedForce.PME:
                raise EngineError("engine 'cupotential' supports PME systems only")
            new = nv.NonbondedForce(f)
            new.setForceGroup(f.getForceGroup())
            # Stock OpenMM evaluates the dispersion correction once from the
            # default parameters and does not follow parameter offsets; the
            # plugin follows them by default. Match stock so both engines run
            # the same Hamiltonian for offset-scaled (REST2) systems. No effect
            # on systems without offsets.
            new.setDispersionCorrectionFollowsParameters(False)
            system.removeForce(i)
            system.addForce(new)
            return system
    raise EngineError("engine 'cupotential': system has no NonbondedForce")


def langevin_integrator(engine: str, temperature, friction, timestep):
    if engine == "cupotential":
        return _nv().LangevinMiddleIntegrator(temperature, friction, timestep)
    return openmm.LangevinMiddleIntegrator(temperature, friction, timestep)


def monte_carlo_barostat(engine: str, pressure, temperature, frequency: int = 25):
    if engine == "cupotential":
        return _nv().MonteCarloBarostat(pressure, temperature, frequency)
    return openmm.MonteCarloBarostat(pressure, temperature, frequency)


def _atom_label(topology, index: int) -> str:
    if topology is None:
        return f"atom#{index}"
    try:
        for i, a in enumerate(topology.atoms()):
            if i == index:
                return f"{a.residue.name}{a.residue.id}:{a.name} (idx {index})"
    except Exception:
        pass
    return f"atom#{index}"


def minimization_diagnostics(sim) -> tuple[float, float, str]:
    """Return ``(energy_kj, max_force_kj_per_mol_nm, worst_atom_label)`` for
    ``sim.context``'s current state."""
    import openmm.unit as unit

    st = sim.context.getState(getEnergy=True, getForces=True)
    energy_kj = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    forces = np.asarray(
        st.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        ),
        dtype=float,
    )
    if forces.size == 0:
        return energy_kj, 0.0, "none"
    mags = np.linalg.norm(forces, axis=1)
    bad = np.where(~np.isfinite(mags))[0]
    if bad.size > 0:
        idx = int(bad[0])
        return energy_kj, float("nan"), _atom_label(getattr(sim, "topology", None), idx)
    idx = int(np.argmax(mags))
    return energy_kj, float(mags[idx]), _atom_label(getattr(sim, "topology", None), idx)


def check_minimized_state(
    sim,
    *,
    energy_limit: float | None = None,
    max_force: float | None = MAX_MINIMIZED_FORCE_KJ_PER_MOL_NM,
    where: str = "",
) -> tuple[float, float]:
    """Verify ``sim`` finished minimization with finite energy and bounded
    forces; raise :class:`MinimizationError` with diagnostic details otherwise."""
    energy_kj, max_f, worst = minimization_diagnostics(sim)
    reasons = []
    if not math.isfinite(energy_kj):
        reasons.append(f"non-finite potential energy ({energy_kj})")
    elif energy_limit is not None and energy_kj >= energy_limit:
        reasons.append(f"E = {energy_kj:.1f} kJ/mol >= limit {energy_limit:.1f}")
    if not math.isfinite(max_f):
        reasons.append(f"non-finite force on {worst}")
    elif max_force is not None and max_f > max_force:
        reasons.append(f"max|F| = {max_f:.1f} kJ/(mol·nm) > {max_force:.0f} on {worst}")
    if reasons:
        prefix = f"[{where}] " if where else ""
        raise MinimizationError(
            f"{prefix}minimization did not converge: {'; '.join(reasons)} "
            f"(E = {energy_kj:.1f} kJ/mol, max|F| = {max_f:.1f} kJ/(mol·nm) on {worst})"
        )
    return energy_kj, max_f


def _stock_minimize_positions(
    sys_stock, pre, params: dict, tol, max_iterations: int, platform_name: str, props
):
    import openmm.unit as unit

    integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    plat = openmm.Platform.getPlatformByName(platform_name)
    ctx = (
        openmm.Context(sys_stock, integ, plat, props)
        if props
        else openmm.Context(sys_stock, integ, plat)
    )
    try:
        if sys_stock.usesPeriodicBoundaryConditions():
            ctx.setPeriodicBoxVectors(*pre.getPeriodicBoxVectors())
        ctx.setPositions(pre.getPositions())
        ctx_params = ctx.getParameters()
        for name, val in params.items():
            if name in ctx_params:
                ctx.setParameter(name, val)
        openmm.LocalEnergyMinimizer.minimize(ctx, tol, max_iterations)
        return ctx.getState(getPositions=True, enforcePeriodicBox=False).getPositions()
    finally:
        del ctx
        del integ


def minimize_energy(
    sim,
    *,
    tolerance=None,
    max_iterations: int = 0,
    stock_system=None,
    where: str = "",
    max_force: float | None = MAX_MINIMIZED_FORCE_KJ_PER_MOL_NM,
) -> bool:
    """Minimize ``sim`` on its current platform; on a missing-kernel error or
    a silent early stall (non-finite energy/force or ``max|F| > max_force``),
    minimize an equivalent stock-OpenMM Context (CUDA on the same device when
    ``sim`` is on CUDA, falling back to CPU) and copy the minimized positions
    back to ``sim.context``.

    ``stock_system`` is an unconverted OpenMM ``System`` or a zero-argument
    callable returning one (invoked only if the fallback is needed). Returns
    True when the stock-OpenMM fallback was used, False otherwise.
    """
    import openmm.unit as unit

    tol = (
        10.0 * unit.kilojoules_per_mole / unit.nanometer
        if tolerance is None
        else tolerance
    )
    plat = sim.context.getPlatform()
    plat_name = plat.getName()
    pre = None
    params = None
    if stock_system is not None:
        pre = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        params = dict(sim.context.getParameters())

    fallback_reason = None
    try:
        sim.minimizeEnergy(tolerance=tol, maxIterations=max_iterations)
    except openmm.OpenMMException as exc:
        if (
            stock_system is None
            or plat_name == "CPU"
            or "does not support all required kernels" not in str(exc).lower()
        ):
            raise
        fallback_reason = str(exc)
    else:
        if stock_system is None or plat_name == "CPU":
            return False
        energy_kj, max_f, worst = minimization_diagnostics(sim)
        if not math.isfinite(energy_kj) or not math.isfinite(max_f):
            fallback_reason = (
                f"non-finite state (E={energy_kj}, max|F|={max_f} on {worst})"
            )
        elif max_force is not None and max_f > max_force:
            fallback_reason = (
                f"stalled at E={energy_kj:.1f} kJ/mol, "
                f"max|F|={max_f:.1f} kJ/(mol·nm) on {worst}"
            )
        else:
            return False

    prefix = f"[{where}] " if where else ""
    attempts = []
    if plat_name == "CUDA":
        props = {}
        try:
            dev = plat.getPropertyValue(sim.context, "DeviceIndex")
            if dev:
                props["DeviceIndex"] = str(dev)
        except Exception:
            pass
        attempts.append(("CUDA", props))
    attempts.append(("CPU", {}))

    last_exc = None
    for fb_plat, fb_props in attempts:
        logger.warning(
            f"{prefix}minimization on {plat_name} did not converge ({fallback_reason}); "
            f"retrying with stock OpenMM on {fb_plat} and restoring positions to {plat_name}"
        )
        try:
            sys_stock = stock_system() if callable(stock_system) else stock_system
            min_pos = _stock_minimize_positions(
                sys_stock, pre, params, tol, max_iterations, fb_plat, fb_props
            )
            sim.context.setPositions(min_pos)
            e_after, f_after, worst_after = minimization_diagnostics(sim)
            if (
                math.isfinite(e_after)
                and math.isfinite(f_after)
                and (max_force is None or f_after <= max_force)
            ):
                logger.info(
                    f"{prefix}stock OpenMM ({fb_plat}) minimization converged: "
                    f"E={e_after:.1f} kJ/mol, max|F|={f_after:.1f} kJ/(mol·nm)"
                )
                return True
            fallback_reason = (
                f"stock {fb_plat} left E={e_after:.1f} kJ/mol, "
                f"max|F|={f_after:.1f} kJ/(mol·nm) on {worst_after}"
            )
        except Exception as exc:
            last_exc = exc
            fallback_reason = f"stock {fb_plat} raised {exc}"
    if last_exc is not None:
        raise last_exc
    return True

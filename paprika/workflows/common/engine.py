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

import openmm

ENGINES = ("openmm", "cupotential")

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


class EngineError(RuntimeError):
    pass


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

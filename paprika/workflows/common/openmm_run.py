"""OpenMM helpers shared by the workflows: platform selection and
checkpoint/state I/O."""

from __future__ import annotations

import os
from pathlib import Path

import openmm
import openmm.app as app

PLATFORMS = ("CUDA", "OpenCL", "CPU", "Reference")


def platform_properties(name: str, device_index: str | None) -> dict:
    """Platform-specific properties: device index + mixed precision for GPU
    platforms; none for CPU/Reference."""
    if name == "CUDA":
        props = {"CudaPrecision": "mixed"}
        if device_index is not None:
            props["CudaDeviceIndex"] = str(device_index)
        return props
    if name == "OpenCL":
        props = {"OpenCLPrecision": "mixed"}
        if device_index is not None:
            props["OpenCLDeviceIndex"] = str(device_index)
        return props
    return {}


def make_simulation(
    topology,
    system,
    integrator,
    platform: str = "CUDA",
    device_index: str | None = None,
) -> app.Simulation:
    """app.Simulation on the named platform (device index ignored on CPU /
    Reference)."""
    if platform not in PLATFORMS:
        raise ValueError(f"unknown OpenMM platform {platform!r}; valid: {PLATFORMS}")
    plat = openmm.Platform.getPlatformByName(platform)
    return app.Simulation(
        topology, system, integrator, plat, platform_properties(platform, device_index)
    )


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` via a temp file + rename, so a crash never leaves
    a truncated file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_state(sim: app.Simulation, path: Path, enforce_periodic_box: bool) -> None:
    """Serialize positions + velocities (+ box) atomically to `path`."""
    state = sim.context.getState(
        getPositions=True, getVelocities=True, enforcePeriodicBox=enforce_periodic_box
    )
    atomic_write_text(path, openmm.XmlSerializer.serialize(state))


def load_state(path: Path):
    with open(path) as f:
        return openmm.XmlSerializer.deserialize(f.read())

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


# ── DCD bookkeeping ──────────────────────────────────────────────────────────
#
# OpenMM's DCDFile layout: 92-byte first block (frame count at offset 8, last
# step at offset 20, unit-cell flag at offset 48), 172-byte title block,
# 12-byte atom-count block (atom count at offset 268) → 276-byte header.
# Each frame: optional 56-byte unit-cell record + 3 × (4 + 4N + 4) bytes.
# OpenMM appends by trusting the header's frame count, so truncation must
# rewrite the header too.

_DCD_HEADER_BYTES = 276


def _dcd_layout(path: Path):
    import struct

    with open(path, "rb") as f:
        head = f.read(_DCD_HEADER_BYTES)
    if len(head) < _DCD_HEADER_BYTES or head[4:8] != b"CORD":
        raise RuntimeError(f"{path} is not a readable DCD file")
    (n_header,) = struct.unpack("<i", head[8:12])
    (first_step, interval) = struct.unpack("<ii", head[12:20])
    (has_box,) = struct.unpack("<i", head[48:52])
    (n_atoms,) = struct.unpack("<i", head[268:272])
    if n_atoms <= 0 or n_header < 0:
        raise RuntimeError(f"{path}: corrupt DCD header")
    frame_bytes = (56 if has_box else 0) + 3 * (8 + 4 * n_atoms)
    return n_header, first_step, interval, frame_bytes


def dcd_frame_count(path: Path) -> int:
    """Complete frames in a DCD (0 if absent). Raises if the file exists but
    is not a readable DCD — an unreadable trajectory must never be mistaken
    for an empty one."""
    path = Path(path)
    if not path.exists():
        return 0
    n_header, _, _, frame_bytes = _dcd_layout(path)
    on_disk = (path.stat().st_size - _DCD_HEADER_BYTES) // frame_bytes
    return int(min(n_header, on_disk))


def truncate_dcd(path: Path, n_frames: int) -> None:
    """Keep only the first `n_frames` frames of `path` (header updated so an
    OpenMM append continues after frame n_frames)."""
    import struct

    path = Path(path)
    n_have = dcd_frame_count(path)
    if n_frames > n_have:
        raise RuntimeError(f"{path}: cannot truncate to {n_frames} > {n_have} frames")
    _, first_step, interval, frame_bytes = _dcd_layout(path)
    with open(path, "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<i", n_frames))
        f.seek(20)
        f.write(struct.pack("<i", first_step + n_frames * interval))
        f.truncate(_DCD_HEADER_BYTES + n_frames * frame_bytes)

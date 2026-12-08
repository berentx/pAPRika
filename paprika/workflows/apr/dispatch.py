"""
Spawn-based GPU pool helper.

Two pool patterns are supported:
  - run_tag_pool(): N tags × 1 worker each, used by `init`.
  - run_window_pool(): per-(tag, window) workers, used by `run`.

Both use multiprocessing.spawn so CUDA contexts in the parent aren't
inherited. Concurrency cap = mps_per_gpu × len(cuda_gpus).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path

from .config import Config

logger = logging.getLogger("dispatch")


def _entry_init(
    tag: str, gpu_index: str, cwd_str: str, config_dict: dict, log_path_str: str
) -> None:
    """Subprocess entry: run the per-tag init pipeline."""
    os.chdir(cwd_str)
    sys.stdout = open(log_path_str, "w", buffering=1)
    sys.stderr = sys.stdout

    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    cfg = Config.from_dict(config_dict)
    # Restrict GPU to the assigned slot
    cfg.cuda_gpus = [str(gpu_index)]

    # Imports defer until in the spawned process to avoid CUDA context issues
    # in the parent.
    from .build import stage_build, stage_solvate
    from .equil import stage_equil
    from .paths import paths
    from .system import stage_build_systems
    from .windows import stage_windows

    # Param outputs are shared at top level — caller already ran stage_param.
    # Reconstruct the params dict from the standard layout.
    P = paths(cfg)
    params = {
        "host_mol2": P.host_par_dir / "host.mol2",
        "host_frcmod": P.host_par_dir / "host.frcmod",
        "guest_mol2": P.guest_par_dir / "guest.mol2",
        "guest_frcmod": P.guest_par_dir / "guest.frcmod",
        "complex_matched": P.root / "complex_matched.pdb",
    }

    print(f"=== tag={tag} on GPU {gpu_index} ===")
    stage_build(cfg, tag, params)
    stage_solvate(cfg, tag)
    stage_equil(cfg, tag, gpu_index=gpu_index)
    stage_windows(cfg, tag)
    stage_build_systems(cfg, tag)
    print(f"=== tag={tag} init complete ===")


def _entry_run(
    tag: str,
    window: str,
    ns: float,
    gpu_index: str,
    cwd_str: str,
    config_dict: dict,
    log_path_str: str,
) -> None:
    """Subprocess entry: run minimize+equil+production for one (tag, window)."""
    os.chdir(cwd_str)
    sys.stdout = open(log_path_str, "w", buffering=1)
    sys.stderr = sys.stdout

    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    cfg = Config.from_dict(config_dict)

    from .run import run_window

    run_window(cfg, tag, window, ns, gpu_index)


def _entry_equil(
    tag: str,
    window: str,
    gpu_index: str,
    cwd_str: str,
    config_dict: dict,
    log_path_str: str,
) -> None:
    """Subprocess entry: minimize + restrained equilibration of one window
    (no production) — the REMD ladder is equilibrated before exchange starts."""
    os.chdir(cwd_str)
    sys.stdout = open(log_path_str, "w", buffering=1)
    sys.stderr = sys.stdout

    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    cfg = Config.from_dict(config_dict)

    from .paths import paths
    from .run import _run_minimize_and_equil

    d = paths(cfg).tag(tag).windows_dir / window
    if not (d / "system.xml").exists():
        raise RuntimeError(f"[{tag}/{window}] system.xml missing — run init")
    _run_minimize_and_equil(cfg, d, gpu_index)


class JobsFailed(RuntimeError):
    """Raised by the pools when at least one worker exited non-zero."""

    def __init__(self, msg, failed):
        super().__init__(msg)
        self.failed = failed


def _dispatch_loop(cfg: Config, jobs: list, entry_fn, label: str) -> None:
    """Generic spawn-pool loop. `jobs` is a list of (args_tuple, log_path).
    entry_fn is called in each subprocess with (*args, log_path).

    Progress is shown via tqdm with live `running=N, queued=M` postfix.
    GPU assignment is least-loaded (count concurrent workers per GPU) so
    job-time variance doesn't bias GPU occupancy.
    """
    cuda_gpus = list(cfg.cuda_gpus)
    n_gpus = max(1, len(cuda_gpus))
    mps_per_gpu = max(1, int(cfg.mps_per_gpu))
    max_concurrent = mps_per_gpu * n_gpus

    n = len(jobs)
    if n == 0:
        logger.info(f"[{label}] nothing to do")
        return
    failed: list = []

    logger.info(
        f"[{label}] {n} job(s), {n_gpus} GPU(s) {cuda_gpus}, "
        f"mps_per_gpu={mps_per_gpu}, max_concurrent={max_concurrent}"
    )

    cwd_str = os.getcwd()
    cfg_dict = cfg.to_dict()
    ctx = multiprocessing.get_context("spawn")

    try:
        from tqdm import tqdm

        bar = tqdm(total=n, desc=f"apr {label}", unit="job", dynamic_ncols=True)
    except ImportError:
        bar = None

    def _emit(msg: str) -> None:
        if bar is not None:
            bar.write(f"[{label}] {msg}")
        else:
            print(f"[{label}] {msg}")

    def _refresh_postfix(running, pending) -> None:
        if bar is not None:
            bar.set_postfix_str(f"running={len(running)}, queued={len(pending)}")

    pending = list(enumerate(jobs))  # [(launch_idx, (args, log_path)), ...]
    running: list = []  # [(proc, label_str, gpu, log_path), ...]

    while pending or running:
        # Reap finished
        for entry in list(running):
            proc, lbl, gpu, log_path = entry
            if not proc.is_alive():
                proc.join()
                if proc.exitcode == 0:
                    msg = f"{lbl}: done (GPU {gpu})"
                else:
                    failed.append((lbl, proc.exitcode, str(log_path)))
                    msg = (
                        f"{lbl}: FAILED (exitcode={proc.exitcode}, "
                        f"GPU {gpu}); log: {log_path}"
                    )
                running.remove(entry)
                if bar is not None:
                    bar.update(1)
                _emit(msg)

        # Launch new — least-loaded GPU each time so job-time variance
        # doesn't pile work on one card.
        while pending and len(running) < max_concurrent:
            launch_idx, (args, log_path) = pending.pop(0)
            gpu_load = {g: 0 for g in cuda_gpus}
            for _, _, g, _ in running:
                if g in gpu_load:
                    gpu_load[g] += 1
            gpu = min(cuda_gpus, key=lambda g: gpu_load[g])
            proc = ctx.Process(
                target=entry_fn,
                args=(*args, gpu, cwd_str, cfg_dict, str(log_path)),
                daemon=False,
            )
            proc.start()
            lbl_str = f"job#{launch_idx}"
            if isinstance(args, tuple) and args:
                lbl_str = "/".join(str(a) for a in args[:2])
            running.append((proc, lbl_str, gpu, log_path))
            _emit(f"launched {lbl_str} on GPU {gpu}")

        # Refresh postfix after BOTH reap and launch — otherwise the
        # running/queued counts lag by one cycle.
        _refresh_postfix(running, pending)

        if running:
            time.sleep(2)

    if bar is not None:
        bar.close()
    if failed:
        lines = "\n".join(
            f"  {lbl}: exitcode={code}, log: {log}" for lbl, code, log in failed
        )
        raise JobsFailed(f"[{label}] {len(failed)}/{n} job(s) failed:\n{lines}", failed)
    logger.info(f"[{label}] all jobs complete")


def run_tag_pool(cfg: Config, tags: list[str], log_dir: Path) -> None:
    """Dispatch one worker per tag through the GPU pool."""
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [((t,), log_dir / f"init_{t}.log") for t in tags]
    _dispatch_loop(cfg, jobs, _entry_init, label="init")


def run_window_pool(cfg: Config, jobs_specs: list[tuple], log_dir: Path) -> None:
    """jobs_specs: list of (tag, window, ns) tuples."""
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(spec, log_dir / f"run_{spec[0]}_{spec[1]}.log") for spec in jobs_specs]
    _dispatch_loop(cfg, jobs, _entry_run, label="run")


def run_equil_pool(cfg: Config, jobs_specs: list[tuple], log_dir: Path) -> None:
    """jobs_specs: list of (tag, window) tuples — minimize + equilibrate only."""
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(spec, log_dir / f"equil_{spec[0]}_{spec[1]}.log") for spec in jobs_specs]
    _dispatch_loop(cfg, jobs, _entry_equil, label="equil")

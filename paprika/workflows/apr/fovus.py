"""Fovus cloud job staging, submission, and download for the APR workflow.

Stages one or more APR project directories (each with a ``config.yml``) into a
self-contained Fovus job layout::

    <out_dir>/
      fovus_config.json        # rendered from spot or on-demand template
      job/
        <task_1>/
          host.sdf, guest.sdf, complex.pdb [, *.mol2, *.frcmod]
          config.yml           # validated, portable relative paths
          run.sh               # executable Docker + NVIDIA MPS runner
        <task_2>/
          ...

Templates live in ``paprika/workflows/apr/data/fovus/`` and match the
``Beren APR REMD GPU`` benchmarking profile.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import yaml

from ..common.leap import WATER_MODELS
from ..common.openff_param import GLYCAM04_DAT
from ..common.param import OPENFF_FORCEFIELDS, q4md_cd_leap_lines, resolve_guest_route
from .config import FF_DEFAULTS, INTERNAL_FIELDS, Config

logger = logging.getLogger("fovus")

FOVUS_DATA_DIR = Path(__file__).resolve().parent / "data" / "fovus"
SPOT_TEMPLATE = FOVUS_DATA_DIR / "async-remd-spot.json"
ONDEMAND_TEMPLATE = FOVUS_DATA_DIR / "async-remd-on-demand.json"
RUN_SCRIPT_TEMPLATE = FOVUS_DATA_DIR / "run.sh"

# Fovus loads the image from a `docker save` tar in Fovus Storage (no registry pull, no
# credentials, no Docker Hub per-IP pull limits; see
# https://help.fovus.co/docs/job/advanced/docker-image-sources). DEFAULT_IMAGE is the tag
# inside that tar, which run.sh passes to `docker run`.
DEFAULT_IMAGE = "sunhwan/beren-paprika-remd:20261214-b9b8bf8"
DEFAULT_IMAGE_PATH = (
    "/fovus-storage/files/images/beren-paprika-remd/"
    "beren-paprika-remd_20261214-b9b8bf8.tar"
)
DEFAULT_PROFILE = "Beren APR REMD GPU"
DEFAULT_WALLTIME_HOURS = 72
DEFAULT_PRIORITY_RATIO = "0.5/0.5"
DEFAULT_MPS_PER_GPU = "auto"

INPUT_FIELDS = (
    "host",
    "guest",
    "complex",
    "host_mol2",
    "host_frcmod",
    "guest_mol2",
    "guest_frcmod",
    "cosolute",
    "cosolute_mol2",
    "cosolute_frcmod",
)

LIGHT_DOWNLOAD_PATTERNS = (
    "*/analysis*",
    "*/fovus-std.out",
    "*/*/breakdown.json",
    "*/*/*.png",
    "*/*/windows/remd/remd_summary.json",
    "*/*/windows/remd/remd_state.json",
    "*/logs/*",
    "*/config.yml",
)

_IMAGE_LINE_RE = re.compile(r'^IMAGE="\$\{IMAGE:-[^"]*\}"$', re.MULTILINE)
_MPS_LINE_RE = re.compile(r'^MPS_PER_GPU="\$\{MPS_PER_GPU:-[^"]*\}"$', re.MULTILINE)
_LAST_JOB_TASK_RE = re.compile(
    r'^LAST_JOB_TASK="\$\{LAST_JOB_TASK:-[^"]*\}"$', re.MULTILINE
)
_APR_RUN_ARGS_RE = re.compile(
    r'^APR_RUN_ARGS="\$\{APR_RUN_ARGS:-[^"]*\}"$', re.MULTILINE
)

META_JSON = "fovus_meta.json"


class FovusError(RuntimeError):
    """Raised when Fovus staging, CLI detection, or submission fails."""


def _validate_mps_per_gpu(value: Union[str, int]) -> str:
    text = str(value).strip()
    if text == "auto":
        return "auto"
    try:
        n = int(text)
    except ValueError as exc:
        raise FovusError(
            f"mps_per_gpu must be 'auto' or a positive integer (got {value!r})"
        ) from exc
    if n < 1:
        raise FovusError(
            f"mps_per_gpu must be 'auto' or a positive integer (got {value!r})"
        )
    return str(n)


def resolve_image_path(image: str, image_path: Optional[str] = None) -> str:
    """Return the Fovus ``imagePath`` for a job.

    An explicit ``image_path`` (registry reference or ``/fovus-storage/...tar``) wins.
    Otherwise the default image uses the tar in Fovus Storage, and any other ``image``
    is pulled from its registry under the same reference.
    """
    if image_path:
        return str(image_path)
    return DEFAULT_IMAGE_PATH if str(image) == DEFAULT_IMAGE else str(image)


def render_job_config(
    *,
    spot: bool = True,
    image: Optional[str] = None,
    profile: Optional[str] = None,
    walltime_hours: Optional[int] = None,
    priority_ratio: Optional[str] = None,
) -> dict:
    """Load the bundled spot or on-demand Fovus job JSON and apply overrides."""
    template = SPOT_TEMPLATE if spot else ONDEMAND_TEMPLATE
    data = json.loads(template.read_text())
    if image is not None:
        data["environment"]["containerized"]["imagePath"] = str(image)
    if profile is not None:
        data["constraints"]["jobConstraints"]["benchmarkingProfileName"] = str(profile)
    if walltime_hours is not None:
        if isinstance(walltime_hours, bool) or int(walltime_hours) < 1:
            raise FovusError(
                f"walltime_hours must be a positive integer (got {walltime_hours!r})"
            )
        data["constraints"]["taskConstraints"]["walltimeHours"] = int(walltime_hours)
    if priority_ratio is not None:
        data["objective"]["timeToCostPriorityRatio"] = str(priority_ratio)
    return data


def _validate_shell_safe(name: str, value: str) -> str:
    if any(ch in value for ch in ('"', "$", "`", "\\", "\n", "\r")):
        raise FovusError(f"{name} contains unsupported shell character(s): {value!r}")
    return value


def render_run_script(
    *,
    image: str = DEFAULT_IMAGE,
    mps_per_gpu: Union[str, int] = DEFAULT_MPS_PER_GPU,
    last_job_task: Optional[str] = None,
    apr_run_args: Optional[str] = None,
    template_path: Optional[Path] = None,
) -> str:
    """Render ``run.sh`` from the bundled (or custom) template."""
    mps_val = _validate_mps_per_gpu(mps_per_gpu)
    image_val = _validate_shell_safe("image", str(image))
    task_val = (
        _validate_shell_safe("last_job_task", str(last_job_task))
        if last_job_task
        else ""
    )
    run_args_val = (
        _validate_shell_safe("apr_run_args", str(apr_run_args).strip())
        if apr_run_args
        else ""
    )
    src = Path(template_path) if template_path is not None else RUN_SCRIPT_TEMPLATE
    if not src.exists():
        raise FileNotFoundError(f"run.sh template not found: {src}")
    text = src.read_text()
    text = _IMAGE_LINE_RE.sub(
        lambda _: f'IMAGE="${{IMAGE:-{image_val}}}"', text, count=1
    )
    text = _MPS_LINE_RE.sub(
        lambda _: f'MPS_PER_GPU="${{MPS_PER_GPU:-{mps_val}}}"', text, count=1
    )
    text = _LAST_JOB_TASK_RE.sub(
        lambda _: f'LAST_JOB_TASK="${{LAST_JOB_TASK:-{task_val}}}"', text, count=1
    )
    text = _APR_RUN_ARGS_RE.sub(
        lambda _: f'APR_RUN_ARGS="${{APR_RUN_ARGS:-{run_args_val}}}"', text, count=1
    )
    return text


def _resolve_task_spec(source: Union[str, Path]) -> Tuple[str, Path, Path]:
    """Return ``(task_name, source_dir, config_path)`` for a project dir or YAML."""
    p = Path(source).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"APR task source not found: {source}")
    if p.is_dir():
        cfg_path = p / "config.yml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.yml not found in directory: {p}")
        return p.name, p, cfg_path
    if p.is_file():
        name = p.parent.name if p.name == "config.yml" else p.stem
        return name, p.parent, p
    raise FovusError(f"unsupported APR task source: {source}")


# Path of the task directory inside the container (run.sh: -v "$PWD":/run).
CONTAINER_TASK_DIR = "/run"


def _pin_ff_routes(
    cfg: Config, data: dict, task_dir: Path, project_dir: Optional[Path]
) -> None:
    """Make a config with non-default FF/charge routes runnable by container
    images that predate those keys (and need no QM / OpenFF in the cloud).

    The locally parametrized ``host/`` and ``guest/`` mol2 + frcmod become
    explicit ``*_mol2`` / ``*_frcmod`` overrides, the tleap lines the routes
    need are prepended to ``extra_leap_lines`` (q4md-CD: atom types,
    parm99.dat, ``/run/glycam04.dat`` and a re-sourced water model; OpenFF:
    the guest's addAtomTypes), and every FF-choice key is dropped. Raises
    FovusError if the local parameters do not exist yet."""
    custom = {k for k, v in FF_DEFAULTS.items() if data.get(k, v) != v}
    for k in FF_DEFAULTS:
        data.pop(k, None)
    if not custom:
        return
    base = Path(project_dir or cfg.config_dir or Path.cwd())
    lines: list = []

    def pin(which: str) -> None:
        if getattr(cfg, f"{which}_mol2") and getattr(cfg, f"{which}_frcmod"):
            return  # explicit overrides are copied as inputs already
        par = base / which
        mol2, frcmod = par / f"{which}.mol2", par / f"{which}.frcmod"
        if not (mol2.is_file() and frcmod.is_file()):
            raise FovusError(
                f"[{task_dir.name}] {sorted(custom)} need the locally "
                f"parametrized {mol2} and {frcmod}; run `python -m "
                f"paprika.workflows.apr.cli param` in {base} first"
            )
        for src, field in ((mol2, f"{which}_mol2"), (frcmod, f"{which}_frcmod")):
            dest = f"{which}.param{src.suffix}"
            shutil.copy2(src, task_dir / dest)
            data[field] = dest

    if custom & {"host_ff", "host_charge"}:
        pin("host")  # no-op for q4md_cd (explicit host_mol2/frcmod)
        if cfg.host_ff in OPENFF_FORCEFIELDS and not (
            cfg.host_mol2 and cfg.host_frcmod
        ):
            f = base / "host" / "leap_lines.json"
            if not f.is_file():
                raise FovusError(
                    f"[{task_dir.name}] {f} not found; run `param` in {base} first"
                )
            lines += json.loads(f.read_text())
    if cfg.host_ff == "q4md_cd":
        lines += q4md_cd_leap_lines(f"{CONTAINER_TASK_DIR}/{GLYCAM04_DAT.name}")
        if not cfg.implicit:
            # images without common/leap.py's automatic water protection
            leaprc = WATER_MODELS[cfg.water_model.lower()][0]
            lines.append(f"source {leaprc}")
    if custom & {"guest_ff", "guest_charge"}:
        pin("guest")
        if resolve_guest_route(cfg)[0] == "openff":
            f = base / "guest" / "leap_lines.json"
            if not f.is_file():
                raise FovusError(
                    f"[{task_dir.name}] {f} not found; run `param` in {base} first"
                )
            lines += json.loads(f.read_text())
    data["extra_leap_lines"] = lines + list(data.get("extra_leap_lines") or [])
    logger.info(
        f"[{task_dir.name}] pinned FF routes {sorted(custom)} as explicit "
        f"parameter overrides"
    )


def _copy_inputs_and_rewrite(
    cfg: Config, task_dir: Path, project_dir: Optional[Path] = None
) -> dict:
    """Copy all input files referenced by ``cfg`` into ``task_dir`` and return
    a portable YAML-ready config dict with relative filenames."""
    data = {k: v for k, v in cfg.to_dict().items() if k not in INTERNAL_FIELDS}
    # Omit default-valued post-b9b8bf8 fields so staged configs remain
    # compatible with DEFAULT_IMAGE (20261214-b9b8bf8) when those features are
    # unused; non-default values stay in config.yml so older images fail loudly
    # rather than silently ignoring them.
    if not data.get("pool_release"):
        data.pop("pool_release", None)
    if not data.get("cosolute"):
        for k in (
            "cosolute",
            "cosolute_resname",
            "cosolute_mol2",
            "cosolute_frcmod",
            "cosolute_wall_enabled",
            "cosolute_wall_distance_ang",
            "cosolute_wall_k",
        ):
            data.pop(k, None)
    if not data.get("guest_conformational"):
        data.pop("guest_conformational", None)
        data.pop("guest_fc", None)
    if data.get("rest2_hot_host", "none") == "none":
        data.pop("rest2_hot_host", None)
    if data.get("rest2_ramp_phase", "pull") == "pull":
        data.pop("rest2_ramp_phase", None)
    used_names: dict[str, Path] = {}

    for field in INPUT_FIELDS:
        raw = data.get(field)
        if not raw:
            continue
        src = cfg.input_path(raw)
        if not src.exists():
            raise FileNotFoundError(
                f"input file for '{field}' not found: {src} (from {raw!r})"
            )
        dest_name = src.name
        if dest_name in used_names and used_names[dest_name] != src:
            dest_name = f"{field}_{src.name}"
        used_names[dest_name] = src
        shutil.copy2(src, task_dir / dest_name)
        data[field] = dest_name

    # after the inputs: pinned parameter files are not config-relative inputs
    _pin_ff_routes(cfg, data, task_dir, project_dir)
    # q4md-CD lines (here or from an earlier staging, e.g. `fovus extend`)
    glycam = f"{CONTAINER_TASK_DIR}/{GLYCAM04_DAT.name}"
    if any(glycam in str(x) for x in data.get("extra_leap_lines") or []):
        shutil.copy2(GLYCAM04_DAT, task_dir / GLYCAM04_DAT.name)

    if cfg.extra_leap_lines:
        logger.warning(
            f"[{task_dir.name}] config defines extra_leap_lines; ensure any "
            "referenced paths exist inside the Fovus container image"
        )
    return data


def _copy_existing_state(src_dir: Path, task_dir: Path, cfg: Config) -> None:
    """Copy existing local parametrization/simulation state for resuming on Fovus."""
    for name in ("host", "guest", "cosolute", "logs", *cfg.tags):
        src = src_dir / name
        if src.is_dir():
            shutil.copytree(src, task_dir / name, dirs_exist_ok=True)
    matched = src_dir / "complex_matched.pdb"
    if matched.is_file():
        shutil.copy2(matched, task_dir / matched.name)


def prepare_job(
    sources: Sequence[Union[str, Path]],
    out_dir: Union[str, Path],
    *,
    spot: bool = True,
    image: str = DEFAULT_IMAGE,
    image_path: Optional[str] = None,
    profile: str = DEFAULT_PROFILE,
    walltime_hours: int = DEFAULT_WALLTIME_HOURS,
    priority_ratio: str = DEFAULT_PRIORITY_RATIO,
    mps_per_gpu: Union[str, int] = DEFAULT_MPS_PER_GPU,
    engine: Optional[str] = "cupotential",
    checkpoint_ps: Optional[float] = None,
    run_script: Optional[Union[str, Path]] = None,
    include_state: bool = False,
    force: bool = False,
) -> Path:
    """Stage a self-contained Fovus job directory from APR project directories.

    Parameters
    ----------
    sources
        One or more APR project directories (containing ``config.yml``) or paths
        to ``config.yml`` files.
    out_dir
        Destination directory where ``fovus_config.json`` and ``job/<task>/``
        will be written.
    spot
        Use the spot/preemptible resumable template (True) or on-demand (False).
    image
        Docker image reference that ``run.sh`` runs (``docker run <image>``).
    image_path
        Fovus ``imagePath`` written to ``fovus_config.json``: a registry reference or a
        ``/fovus-storage/...tar`` file. Default: the Fovus Storage tar for the default
        image, else ``image`` itself (pulled from its registry).
    profile
        Fovus benchmarking profile name.
    walltime_hours
        Per-task walltime limit in hours.
    priority_ratio
        Fovus ``timeToCostPriorityRatio`` string (e.g. ``"0.5/0.5"``).
    mps_per_gpu
        ``"auto"`` (default, scales with ``nproc / N_GPU`` capped at 30) or a
        positive integer.
    engine
        Engine override applied to every staged ``config.yml`` (default
        ``"cupotential"``; pass ``None`` to keep each task's configured engine).
    checkpoint_ps
        Optional ``checkpoint_ps`` override applied to every staged task.
    run_script
        Optional path to a custom ``run.sh`` template overriding the bundled one.
    include_state
        If True, copy existing local ``host/``, ``guest/``, tag dirs, and logs
        so an in-progress local run can resume on Fovus.
    force
        Overwrite an existing staged job directory.

    Returns
    -------
    Path
        Resolved path to ``out_dir``.
    """
    if not sources:
        raise FovusError("at least one APR project directory or config.yml is required")

    if checkpoint_ps is not None:
        if (
            isinstance(checkpoint_ps, bool)
            or not isinstance(checkpoint_ps, (int, float))
            or checkpoint_ps <= 0
        ):
            raise FovusError(
                f"checkpoint_ps must be a positive number (got {checkpoint_ps!r})"
            )

    # Validate all templates, task names, configs, and inputs BEFORE touching out_dir.
    job_cfg = render_job_config(
        spot=spot,
        image=resolve_image_path(image, image_path),
        profile=profile,
        walltime_hours=walltime_hours,
        priority_ratio=priority_ratio,
    )
    script_text = render_run_script(
        image=image,
        mps_per_gpu=mps_per_gpu,
        template_path=Path(run_script) if run_script is not None else None,
    )

    specs: List[Tuple[str, Path, Config]] = []
    seen_names: dict[str, Path] = {}
    for src in sources:
        task_name, src_dir, cfg_path = _resolve_task_spec(src)
        if task_name in seen_names:
            raise FovusError(
                f"duplicate task name {task_name!r} from {seen_names[task_name]} "
                f"and {cfg_path}"
            )
        seen_names[task_name] = cfg_path

        cfg = Config.from_yaml(cfg_path)
        if engine is not None:
            cfg.engine = engine
        if checkpoint_ps is not None:
            cfg.checkpoint_ps = float(checkpoint_ps)
        cfg.validate()

        for field in INPUT_FIELDS:
            raw = getattr(cfg, field)
            if raw:
                resolved = cfg.input_path(raw)
                if not resolved.exists():
                    raise FileNotFoundError(
                        f"[{task_name}] input file for '{field}' not found: "
                        f"{resolved} (from {raw!r})"
                    )
        if not cfg.remd and profile == DEFAULT_PROFILE:
            logger.warning(
                f"[{task_name}] remd is false, but benchmarking profile is "
                f"{profile!r}"
            )
        specs.append((task_name, src_dir, cfg))

    out = Path(out_dir).expanduser().resolve()
    cfg_out = out / "fovus_config.json"
    job_dir = out / "job"

    if (
        cfg_out.exists() or (job_dir.exists() and any(job_dir.iterdir()))
    ) and not force:
        raise FileExistsError(
            f"Fovus job directory already populated: {out} (pass --force to overwrite)"
        )

    out.mkdir(parents=True, exist_ok=True)
    if job_dir.exists() and force:
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    cfg_out.write_text(json.dumps(job_cfg, indent=2) + "\n")

    for task_name, src_dir, cfg in specs:
        task_dir = job_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        portable = _copy_inputs_and_rewrite(cfg, task_dir, src_dir)
        (task_dir / "config.yml").write_text(yaml.safe_dump(portable, sort_keys=False))
        run_path = task_dir / "run.sh"
        run_path.write_text(script_text)
        run_path.chmod(
            run_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        if include_state:
            _copy_existing_state(src_dir, task_dir, cfg)
        logger.info(
            f"staged task [{task_name}] → {task_dir} "
            f"(engine={cfg.engine}, tags={cfg.tags}, remd={cfg.remd})"
        )

    logger.info(
        f"staged {len(specs)} task(s) in {out} "
        f"({'spot' if spot else 'on-demand'}, profile={profile!r})"
    )
    return out


def read_job_id(job_root: Union[str, Path]) -> str:
    """Read ``job_id`` from ``.fovus/job_data.json`` in a Fovus job directory."""
    root = Path(job_root).expanduser().resolve()
    candidates = [
        root / "job" / ".fovus" / "job_data.json",
        root / ".fovus" / "job_data.json",
    ]
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text())
            job_id = str(data.get("job_id") or "").strip()
            if job_id:
                return job_id
            raise FovusError(f"{path} does not contain a non-empty 'job_id'")
    raise FileNotFoundError(
        f"no .fovus/job_data.json found under {root}; pass --last-job-id explicitly"
    )


def _read_meta(job_root: Path) -> dict:
    meta_path = job_root / META_JSON
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    return {}


def extend_job(
    prev_job_root: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    last_job_id: Optional[str] = None,
    tasks: Optional[Sequence[str]] = None,
    ns_attach: Optional[float] = None,
    ns_pull: Optional[float] = None,
    ns_release: Optional[float] = None,
    ns: Optional[float] = None,
    window: Optional[str] = None,
    tag: Optional[str] = None,
    spot: bool = True,
    image: str = DEFAULT_IMAGE,
    image_path: Optional[str] = None,
    profile: str = DEFAULT_PROFILE,
    walltime_hours: int = DEFAULT_WALLTIME_HOURS,
    priority_ratio: str = DEFAULT_PRIORITY_RATIO,
    mps_per_gpu: Union[str, int] = DEFAULT_MPS_PER_GPU,
    checkpoint_ps: Optional[float] = None,
    run_script: Optional[Union[str, Path]] = None,
    force: bool = False,
) -> Path:
    """Stage a cloud-to-cloud Fovus continuation job using ``--last-job-id``.

    The previous completed job's outputs are mounted by Fovus at
    ``/fovus-last-job/<task>`` on the cloud node, so trajectories do not need
    to be downloaded and re-uploaded locally.

    Parameters
    ----------
    prev_job_root
        Previous staged Fovus job directory (containing ``job/``) or its
        ``job/`` subdirectory.
    out_dir
        Destination directory for the continuation job.
    last_job_id
        Explicit Fovus Job ID of the completed parent job. If omitted, read
        from ``<prev_job_root>/job/.fovus/job_data.json``.
    tasks
        Optional subset of task folder names to extend (default: all tasks in
        ``prev_job_root``).
    ns_attach, ns_pull, ns_release
        Updated per-phase production targets (ns) written into ``config.yml``.
    ns
        Total production target (ns) passed via ``apr run --ns`` to every
        selected window (typically paired with ``window``).
    window
        Optional window filter (e.g. ``"p010,p011"`` or ``"p01?"``) passed via
        ``apr run --window``. Automatically sets ``remd: false`` while keeping
        ``shared_topology: true`` so selected windows resume from the REMD
        checkpoints.
    tag
        Optional tag filter passed via ``apr run --tag``.
    """
    if all(v is None for v in (ns_attach, ns_pull, ns_release, ns)):
        raise FovusError(
            "extend requires at least one target length: --ns-attach, "
            "--ns-pull, --ns-release, or --ns"
        )
    for opt_name, opt_val in (
        ("ns_attach", ns_attach),
        ("ns_pull", ns_pull),
        ("ns_release", ns_release),
        ("ns", ns),
        ("checkpoint_ps", checkpoint_ps),
    ):
        if opt_val is not None and (
            isinstance(opt_val, bool)
            or not isinstance(opt_val, (int, float))
            or opt_val <= 0
        ):
            raise FovusError(f"{opt_name} must be a positive number (got {opt_val!r})")

    prev_root = Path(prev_job_root).expanduser().resolve()
    prev_job_dir = prev_root / "job" if (prev_root / "job").is_dir() else prev_root
    if not prev_job_dir.is_dir():
        raise FileNotFoundError(f"previous Fovus job directory not found: {prev_root}")

    parent_id = str(last_job_id).strip() if last_job_id else read_job_id(prev_root)
    if not parent_id:
        raise FovusError("last_job_id must be non-empty")

    available = {
        d.name: d
        for d in sorted(prev_job_dir.iterdir())
        if d.is_dir() and (d / "config.yml").is_file()
    }
    if not available:
        raise FovusError(f"no task folders with config.yml found under {prev_job_dir}")

    if tasks:
        missing = [t for t in tasks if t not in available]
        if missing:
            raise FovusError(
                f"unknown task(s) {missing}; available in {prev_job_dir}: "
                f"{sorted(available)}"
            )
        selected_names = list(dict.fromkeys(tasks))
    else:
        selected_names = list(available)

    job_cfg = render_job_config(
        spot=spot,
        image=resolve_image_path(image, image_path),
        profile=profile,
        walltime_hours=walltime_hours,
        priority_ratio=priority_ratio,
    )

    run_args_parts: List[str] = []
    if tag:
        run_args_parts.extend(["--tag", str(tag)])
    if window:
        run_args_parts.extend(["--window", str(window)])
    if ns is not None:
        run_args_parts.extend(["--ns", f"{float(ns):g}"])
    apr_run_args = " ".join(run_args_parts)

    specs: List[Tuple[str, Config, str]] = []
    for task_name in selected_names:
        cfg_path = available[task_name] / "config.yml"
        cfg = Config.from_yaml(cfg_path)
        if ns_attach is not None:
            cfg.ns_attach = float(ns_attach)
        if ns_pull is not None:
            cfg.ns_pull = float(ns_pull)
        if ns_release is not None:
            cfg.ns_release = float(ns_release)
        if checkpoint_ps is not None:
            cfg.checkpoint_ps = float(checkpoint_ps)
        if window:
            if cfg.remd:
                logger.info(
                    f"[{task_name}] --window specified: setting remd=false "
                    "(keeping shared_topology=true to resume from REMD checkpoints)"
                )
            cfg.shared_topology = True
            cfg.remd = False
        cfg.validate()
        for field in INPUT_FIELDS:
            raw = getattr(cfg, field)
            if raw:
                resolved = cfg.input_path(raw)
                if not resolved.exists():
                    raise FileNotFoundError(
                        f"[{task_name}] input file for '{field}' not found: "
                        f"{resolved} (from {raw!r})"
                    )
        script_text = render_run_script(
            image=image,
            mps_per_gpu=mps_per_gpu,
            last_job_task=task_name,
            apr_run_args=apr_run_args,
            template_path=Path(run_script) if run_script is not None else None,
        )
        specs.append((task_name, cfg, script_text))

    out = Path(out_dir).expanduser().resolve()
    cfg_out = out / "fovus_config.json"
    job_dir = out / "job"

    if (
        cfg_out.exists() or (job_dir.exists() and any(job_dir.iterdir()))
    ) and not force:
        raise FileExistsError(
            f"Fovus job directory already populated: {out} (pass --force to overwrite)"
        )

    out.mkdir(parents=True, exist_ok=True)
    if job_dir.exists() and force:
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    cfg_out.write_text(json.dumps(job_cfg, indent=2) + "\n")
    (out / META_JSON).write_text(
        json.dumps({"last_job_id": parent_id}, indent=2) + "\n"
    )

    for task_name, cfg, script_text in specs:
        task_dir = job_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        portable = _copy_inputs_and_rewrite(cfg, task_dir)
        (task_dir / "config.yml").write_text(yaml.safe_dump(portable, sort_keys=False))
        run_path = task_dir / "run.sh"
        run_path.write_text(script_text)
        run_path.chmod(
            run_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        logger.info(
            f"staged continuation task [{task_name}] ← job {parent_id} "
            f"(remd={cfg.remd}, ns={cfg.ns_attach}/{cfg.ns_pull}/{cfg.ns_release}"
            f"{', args=' + repr(apr_run_args) if apr_run_args else ''})"
        )

    logger.info(
        f"staged {len(specs)} continuation task(s) in {out} "
        f"(last_job_id={parent_id}, {'spot' if spot else 'on-demand'})"
    )
    return out


def _find_fovus_v2() -> str:
    """Locate the ``fovus`` CLI and verify it supports v2 ``job`` subcommands."""
    exe = shutil.which("fovus")
    if not exe:
        raise FovusError(
            "fovus CLI not found on PATH. Install or activate an environment "
            "with fovus >= 2.0 (e.g. `conda activate paprika`)."
        )
    probe = subprocess.run(
        [exe, "job", "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if probe.returncode != 0:
        raise FovusError(
            f"found fovus at {exe}, but it does not support v2 subcommands "
            f"(`fovus job --help` exited {probe.returncode}). Upgrade to "
            "fovus >= 2.0 or activate an environment with fovus v2."
        )
    return exe


def _resolve_job_dir(job_root: Union[str, Path]) -> Tuple[Path, Path]:
    """Return ``(config_json_path, job_dir_path)`` for a staged Fovus root."""
    root = Path(job_root).expanduser().resolve()
    cfg_path = root / "fovus_config.json"
    job_dir = root / "job"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"fovus_config.json not found in {root}")
    if not job_dir.is_dir():
        raise FileNotFoundError(f"job/ directory not found in {root}")
    return cfg_path, job_dir


def submit_job(
    job_root: Union[str, Path],
    job_name: str,
    *,
    last_job_id: Optional[str] = None,
    dry_run: bool = False,
    override: bool = False,
    silence: bool = False,
    extra_args: Optional[Iterable[str]] = None,
) -> subprocess.CompletedProcess:
    """Submit a staged Fovus job directory via ``fovus job create``.

    If ``last_job_id`` is omitted and ``<job_root>/fovus_meta.json`` records a
    ``last_job_id`` (written by :func:`extend_job`), it is automatically passed
    as ``--last-job-id``.
    """
    cfg_path, job_dir = _resolve_job_dir(job_root)
    if not job_name or not job_name.strip():
        raise FovusError("job_name must be non-empty")
    parent_id = (
        str(last_job_id).strip()
        if last_job_id
        else _read_meta(cfg_path.parent).get("last_job_id")
    )
    exe = _find_fovus_v2()
    cmd = [exe]
    if silence:
        cmd.append("--silence")
    cmd.extend(["job", "create", str(cfg_path), str(job_dir), "--job-name", job_name])
    if parent_id:
        cmd.extend(["--last-job-id", str(parent_id)])
    if dry_run:
        cmd.append("--dry-run")
    if override:
        cmd.append("--override")
    if extra_args:
        cmd.extend(list(extra_args))
    logger.info("running: " + " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise FovusError(f"fovus job create failed with exit code {res.returncode}")
    return res


def download_job(
    job_root: Union[str, Path],
    *,
    light: bool = False,
    job_id: Optional[str] = None,
    extra_args: Optional[Iterable[str]] = None,
) -> subprocess.CompletedProcess:
    """Download results for a Fovus job via ``fovus job download``.

    Accepts either the staged job root (containing ``job/``) or the ``job/``
    directory itself. When ``light=True``, downloads only analysis outputs,
    plots, REMD summaries, configs, and logs (skipping ``.dcd`` trajectories).
    """
    root = Path(job_root).expanduser().resolve()
    job_dir = root / "job" if (root / "job").is_dir() else root
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Fovus job directory not found: {job_dir}")
    exe = _find_fovus_v2()
    cmd = [exe, "job", "download"]
    if job_id:
        cmd.extend(["--job-id", str(job_id)])
    if light:
        for pat in LIGHT_DOWNLOAD_PATTERNS:
            cmd.extend(["--include-paths", pat])
    if extra_args:
        cmd.extend(list(extra_args))
    cmd.append(str(job_dir))
    logger.info("running: " + " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise FovusError(f"fovus job download failed with exit code {res.returncode}")
    return res

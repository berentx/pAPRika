"""APR workflow CLI: init / run / analysis.

Run as ``python -m paprika.workflows.apr.cli <subcommand>`` (or through the
``apr/cli.py`` shim) from the project directory.
"""

import argparse
import logging
import sys
from pathlib import Path

from ..common.param import GUEST_CHARGES, GUEST_FFS, HOST_CHARGES, HOST_FFS
from .config import TAGS, Config, ConfigError, load_config
from .dispatch import JobsFailed
from .fovus import (
    DEFAULT_IMAGE,
    DEFAULT_IMAGE_PATH,
    DEFAULT_MPS_PER_GPU,
    DEFAULT_PRIORITY_RATIO,
    DEFAULT_PROFILE,
    DEFAULT_WALLTIME_HOURS,
    FovusError,
)

logger = logging.getLogger("apr")


def _parse_tags(cfg: Config, s: str):
    """Resolve the --tag argument.

    'all' → cfg.tags from config (defaults to all 4 if config doesn't set it)
    'uu' or 'uu,du' → those exact tags (must be in TAGS)
    """
    if s == "all":
        enabled = list(getattr(cfg, "tags", None) or TAGS.keys())
        for t in enabled:
            if t not in TAGS:
                raise SystemExit(
                    f"config.tags has unknown tag: {t!r}; " f"valid: {list(TAGS)}"
                )
        return enabled
    tags = s.split(",")
    for t in tags:
        if t not in TAGS:
            raise SystemExit(f'unknown tag: {t!r}; valid: {list(TAGS)} or "all"')
    return tags


def stage_init(cfg: Config, args) -> None:
    """Run shared param once, then dispatch per-tag workers
    (build → solvate → equil → windows → build_systems) across the GPU pool."""
    from ..common.param import stage_param
    from .dispatch import run_tag_pool
    from .paths import paths

    P = paths(cfg)
    P.root.mkdir(parents=True, exist_ok=True)

    # Shared parametrization (CPU, ~hours for big hosts but cached after).
    logger.info("=== shared param ===")
    stage_param(cfg, P)

    # Per-tag init across the GPU pool.
    tags = args.tags
    log_dir = P.root / "logs"
    logger.info(f"=== per-tag init (tags={tags}) ===")
    run_tag_pool(cfg, tags, log_dir)

    # Final summary
    for t in tags:
        T = P.tag(t)
        ok = T.pull_done.exists()
        n_xml = (
            len(list(T.windows_dir.glob("*/system.xml")))
            if T.windows_dir.exists()
            else 0
        )
        logger.info(f"  [{t}] pull.done={ok}, system.xml={n_xml}")


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="APR free-energy workflow")
    parser.add_argument(
        "--config",
        default="config.yml",
        help="path to config.yml (default: ./config.yml)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser(
        "init",
        help="build, solvate, equil, seed windows " "and build system.xml for each tag",
    )
    p_init.add_argument(
        "--tag", default="all", help='comma list of tags or "all" (default: all)'
    )
    p_init.add_argument("--gpu", help="comma list of GPU indices (overrides cuda_gpus)")
    p_init.add_argument(
        "--mps-per-gpu", type=int, help="MPS slots per GPU (overrides config)"
    )

    p_run = sub.add_parser(
        "run", help="run minimize+equil+production for each " "(tag, window)"
    )
    p_run.add_argument("--tag", default="all")
    p_run.add_argument(
        "--window",
        default="all",
        help='"all", or a comma list of window names / shell-style patterns, '
        "e.g. p005 or 'r*' or 'p010,p011,a00?'",
    )
    p_run.add_argument(
        "--ns",
        type=float,
        default=None,
        help="total ns of production for every selected window. Default: the "
        "per-phase ns_attach / ns_pull / ns_release from the config",
    )
    p_run.add_argument("--gpu", help="comma list of GPU indices")
    p_run.add_argument("--mps-per-gpu", type=int)
    p_run.add_argument(
        "--no-share",
        action="store_true",
        help="disable phase sharing — dispatch all (tag, "
        "window) jobs even if they would normally be "
        "shared from another tag",
    )

    p_par = sub.add_parser(
        "param",
        help="host + guest parametrization only (FF / charge routes of the "
        "config; RESP and OpenFF run here) — e.g. before `fovus prep`",
    )
    p_par.add_argument("--gpu", help="comma list of GPU indices for RESP (QUICK)")

    p_ana = sub.add_parser("analysis", help="per-tag ΔG + orientation-averaged")
    p_ana.add_argument("--tag", default="all")
    p_ana.add_argument(
        "--no-share",
        action="store_true",
        help="disable phase sharing — compute attach/release "
        "independently per tag (requires that all tags "
        "have their own production data on disk)",
    )

    p_cfg = sub.add_parser(
        "config",
        help="write config.yml: the commented template (--template) or one "
        "composed from --host/--guest",
    )
    p_cfg.add_argument(
        "--template",
        action="store_true",
        help="write the fully commented template with defaults",
    )
    p_cfg.add_argument("--host", help="host molecule (.sdf/.mol2)")
    p_cfg.add_argument("--guest", help="guest molecule (.sdf/.mol2)")
    p_cfg.add_argument("--complex", help="bound complex PDB (residue names)")
    p_cfg.add_argument("--host-resname")
    p_cfg.add_argument("--guest-resname")
    p_cfg.add_argument("--host-mol2", help="explicit host parameters (mol2)")
    p_cfg.add_argument("--host-frcmod", help="explicit host parameters (frcmod)")
    p_cfg.add_argument("--guest-mol2", help="explicit guest parameters (mol2)")
    p_cfg.add_argument("--guest-frcmod", help="explicit guest parameters (frcmod)")
    p_cfg.add_argument("--host-ff", choices=HOST_FFS, help="host force field")
    p_cfg.add_argument(
        "--host-charge", choices=HOST_CHARGES, help="host partial-charge model"
    )
    p_cfg.add_argument("--guest-ff", choices=GUEST_FFS, help="guest force field")
    p_cfg.add_argument(
        "--guest-charge", choices=GUEST_CHARGES, help="guest partial-charge model"
    )
    p_cfg.add_argument(
        "-o",
        "--output",
        default="config.yml",
        help="output path (default: ./config.yml)",
    )
    p_cfg.add_argument(
        "--force", action="store_true", help="overwrite an existing output file"
    )

    p_fov = sub.add_parser(
        "fovus",
        help="stage, submit, or download Fovus cloud AsyncRE jobs",
    )
    fov_sub = p_fov.add_subparsers(dest="fovus_cmd", required=True)

    p_fprep = fov_sub.add_parser(
        "prep",
        help="stage one or more APR project directories into a Fovus job",
    )
    p_fprep.add_argument(
        "sources",
        nargs="+",
        help="APR project directories (with config.yml) or config.yml paths",
    )
    p_fprep.add_argument(
        "-o",
        "--output",
        required=True,
        help="destination Fovus job directory (writes fovus_config.json + job/)",
    )
    cap_grp = p_fprep.add_mutually_exclusive_group()
    cap_grp.add_argument(
        "--spot",
        dest="spot",
        action="store_true",
        default=True,
        help="use spot/preemptible resumable config (default)",
    )
    cap_grp.add_argument(
        "--on-demand",
        dest="spot",
        action="store_false",
        help="use on-demand (non-preemptible) config",
    )
    p_fprep.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image run by run.sh (default: {DEFAULT_IMAGE})",
    )
    p_fprep.add_argument(
        "--image-path",
        default=None,
        help="Fovus imagePath: registry reference or /fovus-storage/...tar "
        f"(default: {DEFAULT_IMAGE_PATH} for the default image, else --image)",
    )
    p_fprep.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Fovus benchmarking profile (default: {DEFAULT_PROFILE!r})",
    )
    p_fprep.add_argument(
        "--walltime",
        type=int,
        default=DEFAULT_WALLTIME_HOURS,
        help=f"per-task walltimeHours (default: {DEFAULT_WALLTIME_HOURS})",
    )
    p_fprep.add_argument(
        "--priority-ratio",
        default=DEFAULT_PRIORITY_RATIO,
        help=f"timeToCostPriorityRatio (default: {DEFAULT_PRIORITY_RATIO})",
    )
    p_fprep.add_argument(
        "--mps-per-gpu",
        default=DEFAULT_MPS_PER_GPU,
        help="MPS workers per GPU: 'auto' (default) or positive integer",
    )
    p_fprep.add_argument(
        "--engine",
        default="cupotential",
        help="engine written to staged config.yml ('cupotential', 'openmm', or "
        "'keep' to preserve each task's setting; default: cupotential)",
    )
    p_fprep.add_argument(
        "--checkpoint-ps",
        type=float,
        default=None,
        help="override checkpoint_ps in every staged config.yml",
    )
    p_fprep.add_argument(
        "--run-script",
        default=None,
        help="custom run.sh template path overriding the bundled template",
    )
    p_fprep.add_argument(
        "--include-state",
        action="store_true",
        help="copy existing local parametrization/simulation state to resume on Fovus",
    )
    p_fprep.add_argument(
        "--force", action="store_true", help="overwrite an existing job directory"
    )
    p_fprep.add_argument(
        "--submit",
        action="store_true",
        help="submit immediately with `fovus job create` after staging",
    )
    p_fprep.add_argument(
        "--job-name",
        default=None,
        help="Fovus job name (used with --submit; defaults to output dir name)",
    )
    p_fprep.add_argument(
        "--dry-run",
        action="store_true",
        help="pass --dry-run to `fovus job create` (used with --submit)",
    )
    p_fprep.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="pass --silence to `fovus` to skip interactive prompts (with --submit)",
    )

    p_fsub = fov_sub.add_parser(
        "submit",
        help="submit an already-staged Fovus job directory",
    )
    p_fsub.add_argument("job_dir", help="staged Fovus directory (from `fovus prep`)")
    p_fsub.add_argument("--job-name", required=True, help="Fovus job name")
    p_fsub.add_argument(
        "--last-job-id",
        default=None,
        help="parent Fovus job ID (mounts its outputs at /fovus-last-job/; "
        "auto-read from fovus_meta.json when staged via `fovus extend`)",
    )
    p_fsub.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and preview without creating or uploading the job",
    )
    p_fsub.add_argument(
        "--override",
        action="store_true",
        help="overwrite an existing .fovus folder without prompting",
    )
    p_fsub.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="pass --silence to `fovus` to skip interactive prompts",
    )

    p_fext = fov_sub.add_parser(
        "extend",
        help="stage a cloud-to-cloud continuation job via Fovus --last-job-id",
    )
    p_fext.add_argument(
        "prev_job_dir",
        help="previous staged Fovus directory (containing job/.fovus/job_data.json)",
    )
    p_fext.add_argument(
        "-o",
        "--output",
        required=True,
        help="destination directory for the continuation Fovus job",
    )
    p_fext.add_argument(
        "--last-job-id",
        default=None,
        help="explicit completed parent Fovus job ID (default: read from "
        "prev_job_dir/job/.fovus/job_data.json)",
    )
    p_fext.add_argument(
        "--tasks",
        default=None,
        help="comma list of task names to extend (default: all tasks)",
    )
    p_fext.add_argument("--ns-attach", type=float, default=None)
    p_fext.add_argument("--ns-pull", type=float, default=None)
    p_fext.add_argument("--ns-release", type=float, default=None)
    p_fext.add_argument(
        "--ns",
        type=float,
        default=None,
        help="total production target (ns) passed via `apr run --ns`",
    )
    p_fext.add_argument(
        "--window",
        default=None,
        help="window filter (e.g. 'p010,p011' or 'p01?'); automatically sets "
        "remd: false while keeping shared_topology: true",
    )
    p_fext.add_argument(
        "--tag",
        default=None,
        help="optional tag filter passed to `apr run --tag`",
    )
    ext_cap = p_fext.add_mutually_exclusive_group()
    ext_cap.add_argument(
        "--spot",
        dest="spot",
        action="store_true",
        default=True,
        help="use spot/preemptible resumable config (default)",
    )
    ext_cap.add_argument(
        "--on-demand",
        dest="spot",
        action="store_false",
        help="use on-demand (non-preemptible) config",
    )
    p_fext.add_argument("--image", default=DEFAULT_IMAGE)
    p_fext.add_argument("--image-path", default=None)
    p_fext.add_argument("--profile", default=DEFAULT_PROFILE)
    p_fext.add_argument("--walltime", type=int, default=DEFAULT_WALLTIME_HOURS)
    p_fext.add_argument("--priority-ratio", default=DEFAULT_PRIORITY_RATIO)
    p_fext.add_argument("--mps-per-gpu", default=DEFAULT_MPS_PER_GPU)
    p_fext.add_argument("--checkpoint-ps", type=float, default=None)
    p_fext.add_argument("--run-script", default=None)
    p_fext.add_argument("--force", action="store_true")
    p_fext.add_argument(
        "--submit",
        action="store_true",
        help="submit immediately with `fovus job create --last-job-id ...`",
    )
    p_fext.add_argument("--job-name", default=None)
    p_fext.add_argument("--dry-run", action="store_true")
    p_fext.add_argument("-y", "--yes", action="store_true")

    p_fdl = fov_sub.add_parser(
        "download",
        help="download outputs for a Fovus job",
    )
    p_fdl.add_argument("job_dir", help="staged Fovus directory (or its job/ subdir)")
    p_fdl.add_argument(
        "--light",
        action="store_true",
        help="download only analysis outputs, plots, REMD summaries, configs, and logs "
        "(skip .dcd trajectories)",
    )
    p_fdl.add_argument("--job-id", default=None, help="explicit Fovus job ID")

    args = parser.parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        _dispatch_command(args)
    except (
        ConfigError,
        FovusError,
        JobsFailed,
        FileExistsError,
        FileNotFoundError,
    ) as e:
        logger.error(str(e))
        return 1
    except Exception as e:  # keep the traceback, but exit non-zero
        logger.exception(f"{args.cmd} failed: {e}")
        return 1
    return 0


def _cmd_config(args) -> None:
    from .compose import compose, write_template

    out = Path(args.output)
    if args.template:
        if args.host or args.guest:
            raise ConfigError("--template does not take --host/--guest")
        write_template(out, force=args.force)
        logger.info(f"wrote template {out}")
        return
    if not (args.host and args.guest):
        raise ConfigError("config needs --template, or --host and --guest")

    def opt(x):
        return Path(x) if x else None

    det = compose(
        Path(args.host),
        Path(args.guest),
        out,
        complex_pdb=opt(args.complex),
        host_resname=args.host_resname,
        guest_resname=args.guest_resname,
        host_mol2=opt(args.host_mol2),
        host_frcmod=opt(args.host_frcmod),
        guest_mol2=opt(args.guest_mol2),
        guest_frcmod=opt(args.guest_frcmod),
        host_ff=args.host_ff,
        host_charge=args.host_charge,
        guest_ff=args.guest_ff,
        guest_charge=args.guest_charge,
        force=args.force,
    )
    print(
        f"host:  route={det['host_route']}  monomers={det['n_monomers']}  "
        f"resname={det['host_resname']}  net charge={det['host_charge']:+d}"
    )
    print(f"       h1/h2/h3 = {det['h1']} / {det['h2']} / {det['h3']}")
    print(
        f"guest: route={det['guest_route']}  resname={det['guest_resname']}  "
        f"net charge={det['guest_charge']:+d}"
    )
    print(f"       g1/g2 = {det['g1']} / {det['g2']}")
    print(f"wrote {out}")


def _cmd_fovus(args) -> None:
    from .fovus import download_job, extend_job, prepare_job, submit_job

    if args.fovus_cmd == "prep":
        engine = None if args.engine == "keep" else args.engine
        out = prepare_job(
            args.sources,
            args.output,
            spot=args.spot,
            image=args.image,
            image_path=args.image_path,
            profile=args.profile,
            walltime_hours=args.walltime,
            priority_ratio=args.priority_ratio,
            mps_per_gpu=args.mps_per_gpu,
            engine=engine,
            checkpoint_ps=args.checkpoint_ps,
            run_script=args.run_script,
            include_state=args.include_state,
            force=args.force,
        )
        if args.submit:
            job_name = args.job_name or out.name
            submit_job(out, job_name, dry_run=args.dry_run, silence=args.yes)
        else:
            print(
                f"staged Fovus job in {out}\n"
                f"submit with:\n"
                f"  python -m paprika.workflows.apr.cli fovus submit {out} "
                f"--job-name {out.name}"
            )
    elif args.fovus_cmd == "extend":
        task_list = (
            [t.strip() for t in args.tasks.split(",") if t.strip()]
            if args.tasks
            else None
        )
        out = extend_job(
            args.prev_job_dir,
            args.output,
            last_job_id=args.last_job_id,
            tasks=task_list,
            ns_attach=args.ns_attach,
            ns_pull=args.ns_pull,
            ns_release=args.ns_release,
            ns=args.ns,
            window=args.window,
            tag=args.tag,
            spot=args.spot,
            image=args.image,
            image_path=args.image_path,
            profile=args.profile,
            walltime_hours=args.walltime,
            priority_ratio=args.priority_ratio,
            mps_per_gpu=args.mps_per_gpu,
            checkpoint_ps=args.checkpoint_ps,
            run_script=args.run_script,
            force=args.force,
        )
        if args.submit:
            job_name = args.job_name or out.name
            submit_job(out, job_name, dry_run=args.dry_run, silence=args.yes)
        else:
            print(
                f"staged Fovus continuation job in {out}\n"
                f"submit with:\n"
                f"  python -m paprika.workflows.apr.cli fovus submit {out} "
                f"--job-name {out.name}"
            )
    elif args.fovus_cmd == "submit":
        submit_job(
            args.job_dir,
            args.job_name,
            last_job_id=args.last_job_id,
            dry_run=args.dry_run,
            override=args.override,
            silence=args.yes,
        )
    elif args.fovus_cmd == "download":
        download_job(args.job_dir, light=args.light, job_id=args.job_id)


def _dispatch_command(args) -> None:
    if args.cmd == "config":
        _cmd_config(args)
        return
    if args.cmd == "fovus":
        _cmd_fovus(args)
        return
    cfg = load_config(Path(args.config))

    # Apply CLI overrides
    if getattr(args, "gpu", None):
        cfg.cuda_gpus = args.gpu.split(",")
    if getattr(args, "mps_per_gpu", None):
        cfg.mps_per_gpu = args.mps_per_gpu
    if getattr(args, "no_share", False):
        cfg.share_phases = {}

    if args.cmd == "param":
        from ..common.param import stage_param
        from .paths import paths

        P = paths(cfg)
        P.root.mkdir(parents=True, exist_ok=True)
        stage_param(cfg, P)
        return

    args.tags = _parse_tags(cfg, args.tag)

    if args.cmd in ("init", "run"):
        cfg.require_engine()

    if args.cmd == "init":
        stage_init(cfg, args)
    elif args.cmd == "run":
        from .run import stage_run

        stage_run(cfg, args)
    elif args.cmd == "analysis":
        from .analysis import stage_analysis

        stage_analysis(cfg, args)


if __name__ == "__main__":
    sys.exit(main())

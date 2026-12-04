"""
Top-level `init` orchestrator: runs shared param once, then dispatches
4 per-tag workers (build → solvate → equil → SMD → build_systems) across
the configured GPU pool.

Pipeline: build → solvate → equil → smd → build_systems.
(settle and reinit stages have been removed.)
"""
from __future__ import annotations

import logging
from pathlib import Path

from _config import C, TAGS, paths
from _dispatch import run_tag_pool


logger = logging.getLogger('init')


def stage_init(args) -> None:
    P = paths()
    P.root.mkdir(parents=True, exist_ok=True)

    # Shared parametrization (CPU, ~hours for big hosts but cached after).
    from param import stage_param
    logger.info('=== shared param ===')
    stage_param()

    # Per-tag init: 4 workers across the GPU pool.
    tags = args.tags
    log_dir = P.root / 'logs'
    logger.info(f'=== per-tag init (tags={tags}) ===')
    run_tag_pool(tags, log_dir)

    # Final summary
    for t in tags:
        T = P.tag(t)
        ok = T.pull_done.exists()
        n_xml = len(list(T.windows_dir.glob('*/system.xml'))) \
                if T.windows_dir.exists() else 0
        logger.info(f'  [{t}] pull.done={ok}, system.xml={n_xml}')

"""apr_cd CLI: init / run / analysis."""
import argparse
import logging
from pathlib import Path

from _config import load_config, TAGS


logger = logging.getLogger('apr_cd')
logging.basicConfig(level=logging.INFO,
                    format='[%(asctime)s] %(levelname)s %(name)s: %(message)s',
                    datefmt='%H:%M:%S')


def _parse_tags(s: str):
    """Resolve the --tag argument.

      'all' → C.tags from config (defaults to all 4 if config doesn't set it)
      'uu' or 'uu,du' → those exact tags (must be in TAGS)
    """
    from _config import C
    if s == 'all':
        enabled = list(getattr(C, 'tags', None) or TAGS.keys())
        for t in enabled:
            if t not in TAGS:
                raise SystemExit(f'config.tags has unknown tag: {t!r}; '
                                 f'valid: {list(TAGS)}')
        return enabled
    tags = s.split(',')
    for t in tags:
        if t not in TAGS:
            raise SystemExit(f'unknown tag: {t!r}; valid: {list(TAGS)} or "all"')
    return tags


def main():
    parser = argparse.ArgumentParser(description='apr_cd: two-orientation APR')
    parser.add_argument('--config', default='config.yml',
                        help='path to config.yml (default: ./config.yml)')
    parser.add_argument('-v', '--verbose', action='store_true')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_init = sub.add_parser('init', help='build, solvate, equil, SMD, extract '
                                          'snapshots for each tag')
    p_init.add_argument('--tag', default='all',
                        help='comma list of tags or "all" (default: all)')
    p_init.add_argument('--gpu', help='comma list of GPU indices (overrides cuda_gpus)')
    p_init.add_argument('--mps-per-gpu', type=int,
                        help='MPS slots per GPU (overrides config)')

    p_run = sub.add_parser('run', help='run minimize+equil+production for each '
                                        '(tag, window)')
    p_run.add_argument('--tag', default='all')
    p_run.add_argument('--window', default='all',
                       help='single window name (e.g., p005) or "all"')
    p_run.add_argument('--ns', type=float, default=10.0,
                       help='ns of production per window (default: 10, '
                            'matches slochower SMIRNOFF arm)')
    p_run.add_argument('--gpu', help='comma list of GPU indices')
    p_run.add_argument('--mps-per-gpu', type=int)
    p_run.add_argument('--no-share', action='store_true',
                       help='disable phase sharing — dispatch all (tag, '
                            'window) jobs even if they would normally be '
                            'shared from another tag')

    p_ana = sub.add_parser('analysis', help='per-tag ΔG + orientation-averaged')
    p_ana.add_argument('--tag', default='all')
    p_ana.add_argument('--no-share', action='store_true',
                       help='disable phase sharing — compute attach/release '
                            'independently per tag (requires that all tags '
                            'have their own production data on disk)')

    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    load_config(Path(args.config))

    # Apply CLI overrides
    from _config import C
    if getattr(args, 'gpu', None):
        C.cuda_gpus = args.gpu.split(',')
    if getattr(args, 'mps_per_gpu', None):
        C.mps_per_gpu = args.mps_per_gpu
    if getattr(args, 'no_share', False):
        C.share_phases = {}

    args.tags = _parse_tags(args.tag)

    if args.cmd == 'init':
        from init import stage_init
        stage_init(args)
    elif args.cmd == 'run':
        from run import stage_run
        stage_run(args)
    elif args.cmd == 'analysis':
        from analysis import stage_analysis
        stage_analysis(args)


if __name__ == '__main__':
    main()

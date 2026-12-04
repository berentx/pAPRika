"""Thin shim for the APR workflow CLI.

    python apr/cli.py <config|init|run|analysis> ...

is equivalent to

    python -m paprika.workflows.apr.cli <config|init|run|analysis> ...

Run it from the project directory (outputs go to the current directory).
"""
import sys

from paprika.workflows.apr.cli import main

if __name__ == "__main__":
    sys.exit(main())

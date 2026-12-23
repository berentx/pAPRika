"""Project directory layout for the APR workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import Config

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class Paths:
    root: Path  # project root (cwd at CLI invocation)
    data_dir: Path  # bundled mol2/frcmod (package data)
    config_yml: Path
    complex_pdb: Path

    # Shared params (top level)
    host_par_dir: Path
    guest_par_dir: Path
    cosolute_par_dir: Optional[Path] = None

    def tag(self, tag: str) -> "TagPaths":
        return TagPaths(self.root / tag)


@dataclass
class TagPaths:
    base: Path

    @property
    def complex_dir(self):
        return self.base / "complex"

    @property
    def vac_top(self):
        return self.complex_dir / "apr.prmtop"

    @property
    def vac_rst7(self):
        return self.complex_dir / "apr.rst7"

    @property
    def vac_pdb(self):
        return self.complex_dir / "apr.pdb"

    @property
    def solvated_top(self):
        return self.complex_dir / "solvated.prmtop"

    @property
    def solvated_rst7(self):
        return self.complex_dir / "solvated.rst7"

    @property
    def solvated_pdb(self):
        return self.complex_dir / "solvated.pdb"

    @property
    def equil_pdb(self):
        return self.base / "equil.pdb"

    @property
    def equil_rst7(self):
        return self.base / "equil.rst7"

    @property
    def pull_done(self):
        return self.base / "pull.done"

    @property
    def windows_dir(self):
        return self.base / "windows"

    @property
    def restraints_json(self):
        return self.windows_dir / "restraints.json"

    @property
    def host_restraints_json(self):
        return self.windows_dir / "host_restraints.json"

    @property
    def guest_restraints_json(self):
        return self.windows_dir / "guest_restraints.json"


def paths(cfg: Config, root: Optional[Path] = None) -> Paths:
    root = Path(root or ".").resolve()
    return Paths(
        root=root,
        data_dir=DATA_DIR,
        config_yml=root / "config.yml",
        complex_pdb=cfg.input_path(cfg.complex),
        host_par_dir=root / "host",
        guest_par_dir=root / "guest",
        cosolute_par_dir=root / "cosolute",
    )

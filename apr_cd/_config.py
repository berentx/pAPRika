"""
Singleton config + paths for apr_cd.

Loads config.yml at import time when called via the CLI; subprocess workers
re-populate C from a serialized dict (see _dispatch.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import yaml
try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader


# 4 orientation tags. Each tag maps to (flip_guest, d0_sign).
# d0 magnitude is C.d0_ang; sign comes from the table.
TAGS = {
    'uu': {'flip_guest': False, 'd0_sign': -1},   # guest up,   pull up   (default)
    'ud': {'flip_guest': False, 'd0_sign': +1},   # guest up,   pull down
    'du': {'flip_guest': True,  'd0_sign': -1},   # guest down, pull up
    'dd': {'flip_guest': True,  'd0_sign': +1},   # guest down, pull down
}


@dataclass
class Config:
    # Inputs
    name: str = 'apr_cd'
    host: str = 'host.sdf'
    guest: str = 'guest.sdf'
    complex: str = 'complex.pdb'

    # Resnames in the complex PDB
    host_resname: str = 'MOL'
    guest_resname: str = 'LIG'

    # Anchor atom names
    h1: Optional[str] = None
    h2: Optional[str] = None
    h3: Optional[str] = None
    g1: str = 'O1'
    g2: str = 'C4'

    # APR window schedule
    attach_fractions: str = ('0.00 0.40 0.80 1.60 2.40 4.00 5.50 8.65 11.80 '
                             '18.10 24.40 37.00 49.60 74.80 100.00')
    release_fractions: str = ('0.00 0.40 0.80 2.40 5.50 11.80 24.40 49.60 '
                              '74.80 100.00')
    r0: float = 6.0          # initial D1↔G1 distance (Å) — used by reinit to
                             # place G1 exactly at r0 from D1 before SMD.
    r1: float = 12.0         # final D1↔G1 distance (Å)
    r0_auto: bool = False    # legacy; unused when reinit is the r0-placement step
    pull_offset: float = 0.5 # pull window spacing (Å) — ignored when pull_schedule is set

    # Adaptive pull-window schedule (overrides r0/r1/pull_offset/k_dist for
    # pull windows when set). List of zone dicts, each with:
    #   r_start (Å), r_end (Å), delta (Å spacing), k_dist (kcal/mol/Å²)
    # Zones must be contiguous and in ascending r order. The last r_end
    # becomes r1.  Example config.yml entry:
    #
    #   pull_schedule:
    #     - {r_start: 6.0, r_end: 8.0,  delta: 0.2, k_dist: 15.0}
    #     - {r_start: 8.0, r_end: 14.0, delta: 0.4, k_dist:  6.0}
    #     - {r_start: 14.0,r_end: 20.0, delta: 1.0, k_dist:  5.0}
    #     - {r_start: 20.0,r_end: 24.0, delta: 2.0, k_dist:  5.0}
    pull_schedule: Optional[List] = None

    # Force constants
    k_dist: float = 6.0          # kcal/mol/Å² — distance pull force constant (uniform fallback)
    k_angle: float = 100.0       # kcal/mol/rad² — guest angle restraints
    k_host_static: float = 20.0  # kcal/mol/Å² — D1↔H1 host-anchor distance
    host_fc: float = 6.0              # kcal/mol/rad² — glycosidic dihedral force constant;
                                     # 0.0 disables conformational restraints entirely
    host_fc_flat_width: float = 0.0  # half-width (°) of flat-bottom region for glycosidic
                                     # dihedrals; 0 = pure harmonic (legacy behaviour)

    # Dummy geometry
    d0_ang: float = 6.0      # |z| of D1 from origin

    # Solvation
    margin_ang: float = 15.0
    guest_extent_ang: Optional[float] = None  # null = auto-compute
    ion_conc_m: float = 0.01

    # Equilibration
    equil_minimize_iter: int = 10000
    equil_nvt_ps: float = 100.0
    equil_npt_ps: float = 500.0
    equil_restraint_k: float = 5.0   # kcal/mol/Å² on heavy atoms

    # SMD
    smd_velocity_nm_per_ns: float = 0.5
    smd_dcd_interval_ps: float = 10.0
    smd_extract_window_ps: float = 200.0  # ±window for snapshot match

    # Production
    # HMR (hydrogen mass repartitioning) allows a 4 fs timestep by
    # transferring mass from bonded heavy atoms onto hydrogens (typical
    # H mass: 3.024 amu). Without HMR, the timestep falls back to 2 fs
    # (limited by hydrogen vibrations). The actual timestep is derived
    # via `timestep_ps()` — don't set it manually.
    use_hmr: bool = True
    temperature_K: float = 300.0

    # GPU dispatch
    cuda_gpus: List[str] = field(default_factory=lambda: ['0'])
    mps_per_gpu: int = 1

    # Which orientations to actually run. The two-orientation protocol
    # (Slochower-style -p/-s) is the default. ud/dd reproduce slochower's
    # -p/-s anchor+exit choices exactly (verified by geometry):
    #   ud = unflipped pose, G1=head (carboxyl), exit secondary  (≈ -p)
    #   dd = flipped pose,   G1=tail,            exit secondary   (≈ -s)
    # These are the two physically-distinct bound poses; their ΔG values are
    # Boltzmann-combined in analysis. Pull windows are translation-seeded and
    # solvated per-window (see smd.py) — no SMD.
    #   [uu]          — single natural orientation only
    #   [ud, dd]      — two-orientation protocol (default)
    tags: List[str] = field(default_factory=lambda: ['ud', 'dd'])

    # Whether the suspicious-binding-mode heuristic in analysis may *exclude*
    # a tag from the orientation average. With translation-seeded pulls the
    # pull-work sign is reliable, so by default flagged tags are reported as
    # warnings only and still contribute to the Boltzmann average (a real
    # orientation should never be silently dropped). Set True to restore the
    # old auto-exclusion behaviour.
    exclude_flagged_tags: bool = False

    # Force field
    gaff: str = 'gaff2'

    # Extra tleap lines injected into EVERY tleap script (vacuum build,
    # dummy build, shared solvation and per-window solvation), right after
    # the `source leaprc.*` block and BEFORE any loadamberparams/loadmol2 —
    # so custom atom types exist before the host/guest templates load.
    # Used for non-GAFF host force fields; e.g. Q4MD-CD needs an
    # `addAtomTypes { ... }` block plus parm99.dat + glycam04.dat.
    # Paths inside these lines must be ABSOLUTE (tleap's cwd varies per
    # window). Default [] → existing projects are unaffected.
    extra_leap_lines: List[str] = field(default_factory=list)

    # Per-phase result sharing across tags. Each {consumer: source} entry
    # makes the consumer reuse the source's per-phase fe/sem in the final
    # fe_bind, rather than its own. Justification (only enable where the
    # physics holds — same restraint masks, same equilibrium target):
    #   - 'release': only host conformational restraints contribute to the
    #     release TI integral (guest restraints have constant target/fc and
    #     thus ∂U/∂λ = 0). Host masks and targets are identical across all
    #     4 tags, and the unbound state is host-far-from-guest, so release
    #     is genuinely tag-independent.
    #   - 'attach' within a u-pair (uu↔ud) or d-pair (du↔dd): same G1 mask
    #     (C4 within u, O1 within d), mirror-image dummy frame. Bound state
    #     thermodynamics is mirror-equivalent.
    # Attach across u/d-pairs (uu↔du, ud↔dd) is NOT sharable because G1
    # mask differs (C4 vs O1).
    # This is analysis-side substitution only — all tags still run their
    # own simulations. Set to {} to disable.
    share_phases: dict = field(default_factory=lambda: {
        'release': {'ud': 'uu', 'du': 'uu', 'dd': 'uu'},
        'attach':  {'ud': 'uu', 'dd': 'du'},
    })

    # Optional attach-phase guest wall restraint. When `wall_enabled`, an
    # upper-walls (host_COM ↔ G1) distance restraint is applied during ALL
    # attach windows at constant full force (NOT λ-scaled), and not at all
    # during pull/release. Purpose: keep the flipped guest from wandering
    # out of the cavity at low attach λ — directly measures G1's distance
    # from the host's geometric center (catches lateral excursions that
    # a D1↔G1 wall would miss). Force is constant across all attach
    # windows so ∂U/∂λ = 0 → contributes nothing to the TI integral.
    wall_enabled: bool = False
    wall_distance_ang: float = 4.0    # host_COM↔G1 threshold; U=0 below
    wall_k: float = 10.0              # kcal/mol/Å² (rk2 == rk3 → upper_walls)

    # Settle: free-axis MD to find true bound-state depth (D1↔G1 unconstrained).
    # Output: settle.{pdb,rst7} (solvated snapshot at equilibrium depth) and
    # settle_r0.json (measured mean D1↔G1 distance, informational).
    settle_ns: float = 1.0
    settle_lower_wall: float = 4.0    # D1↔G1 lower-wall threshold (Å) — prevents collapse
    settle_upper_wall: float = 14.0   # D1↔G1 upper-wall threshold (Å) — prevents exit
    settle_cavity_k: float = 10.0     # kcal/mol/Å² for both axis walls

    # Reinit: translate guest along pull axis to configured r0, re-solvate,
    # then short solvent-relaxation equil. Output goes to <tag>/reinit/.
    reinit_nvt_ps: float = 50.0
    reinit_npt_ps: float = 200.0

    # Optional explicit parameter overrides — when set, skip antechamber /
    # fragmenter / bundled q4md and copy these files directly. Use to
    # reproduce a published setup with its exact charges and bonded params.
    # Paths are relative to the project root (config.yml's directory).
    host_mol2: 'Optional[str]' = None
    host_frcmod: 'Optional[str]' = None
    guest_mol2: 'Optional[str]' = None
    guest_frcmod: 'Optional[str]' = None

    @classmethod
    def from_yaml(cls, path: Path) -> 'Config':
        with open(path) as f:
            data = yaml.load(f, Loader=Loader) or {}
        # Filter to known fields so unknown keys don't crash
        known = {f.name for f in cls.__dataclass_fields__.values()}
        data = {k: v for k, v in data.items() if k in known}
        return cls(**data)


# Module-level singleton. Populated by load_config() at CLI entry; subprocess
# workers re-populate via dict (avoids re-reading config.yml).
C = Config()


def timestep_ps() -> float:
    """Return the integration timestep (ps) implied by `use_hmr`.

    4 fs with HMR (hydrogen mass repartitioned to ~3 amu);
    2 fs without (standard masses + HBond constraints + rigid water).
    """
    return 0.004 if C.use_hmr else 0.002


@dataclass
class Paths:
    root: Path           # project root (cwd at CLI invocation)
    data_dir: Path       # apr_cd/data/ (bundled mol2/frcmod)
    config_yml: Path
    complex_pdb: Path

    # Shared params (top level)
    host_par_dir: Path
    guest_par_dir: Path

    def tag(self, tag: str) -> 'TagPaths':
        return TagPaths(self.root / tag)


@dataclass
class TagPaths:
    base: Path

    @property
    def complex_dir(self): return self.base / 'complex'
    @property
    def vac_top(self):     return self.complex_dir / 'apr.prmtop'
    @property
    def vac_rst7(self):    return self.complex_dir / 'apr.rst7'
    @property
    def vac_pdb(self):     return self.complex_dir / 'apr.pdb'
    @property
    def solvated_top(self):  return self.complex_dir / 'solvated.prmtop'
    @property
    def solvated_rst7(self): return self.complex_dir / 'solvated.rst7'
    @property
    def solvated_pdb(self):  return self.complex_dir / 'solvated.pdb'
    @property
    def equil_pdb(self):  return self.base / 'equil.pdb'
    @property
    def equil_rst7(self): return self.base / 'equil.rst7'
    @property
    def settle_pdb(self):     return self.base / 'settle.pdb'
    @property
    def settle_rst7(self):    return self.base / 'settle.rst7'
    @property
    def settle_r0_json(self): return self.base / 'settle_r0.json'
    @property
    def settle_dcd(self):     return self.base / 'settle.dcd'
    @property
    def reinit_dir(self):            return self.base / 'reinit'
    @property
    def reinit_complex_dir(self):    return self.reinit_dir / 'complex'
    @property
    def reinit_solvated_top(self):   return self.reinit_complex_dir / 'solvated.prmtop'
    @property
    def reinit_solvated_rst7(self):  return self.reinit_complex_dir / 'solvated.rst7'
    @property
    def reinit_solvated_pdb(self):   return self.reinit_complex_dir / 'solvated.pdb'
    @property
    def reinit_equil_pdb(self):      return self.reinit_dir / 'equil.pdb'
    @property
    def reinit_equil_rst7(self):     return self.reinit_dir / 'equil.rst7'
    @property
    def pull_dcd(self):   return self.base / 'pull.dcd'
    @property
    def pull_done(self):  return self.base / 'pull.done'
    @property
    def windows_dir(self): return self.base / 'windows'
    @property
    def restraints_json(self): return self.windows_dir / 'restraints.json'
    @property
    def host_restraints_json(self):  return self.windows_dir / 'host_restraints.json'
    @property
    def guest_restraints_json(self): return self.windows_dir / 'guest_restraints.json'


def paths(root: Optional[Path] = None) -> Paths:
    root = Path(root or '.').resolve()
    return Paths(
        root=root,
        data_dir=Path(__file__).resolve().parent / 'data',
        config_yml=root / 'config.yml',
        complex_pdb=root / C.complex,
        host_par_dir=root / 'host',
        guest_par_dir=root / 'guest',
    )


def load_config(path: Path = Path('config.yml')) -> None:
    """Populate the module-level singleton C from a YAML file."""
    if not path.exists():
        raise SystemExit(f'config.yml not found at {path.resolve()}')
    cfg = Config.from_yaml(path)
    C.__dict__.update(asdict(cfg))


def load_config_from_dict(d: dict) -> None:
    """Subprocess worker entrypoint: populate C from a parent's dict."""
    C.__dict__.update(d)

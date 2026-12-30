"""
Configuration for the APR workflow.

A :class:`Config` is loaded once from ``config.yml`` by the CLI and passed
explicitly to every stage; dispatch workers receive it as a plain dict
(:meth:`Config.to_dict`) and rebuild it with :meth:`Config.from_dict`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import yaml

from ..common.engine import ENGINES, cupotential_import_error
from ..common.leap import WATER_MODELS
from ..common.openmm_run import PLATFORMS
from ..common.param import (
    GUEST_FF_CHARGES,
    GUEST_FFS,
    HOST_CHARGES,
    HOST_FF_CHARGES,
    HOST_FFS,
)
from ..common.resp import RESP_BACKENDS

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader


# 4 orientation tags. Each tag maps to (flip_guest, d0_sign).
# d0 magnitude is cfg.d0_ang; sign comes from the table.
TAGS = {
    "uu": {"flip_guest": False, "d0_sign": -1},  # guest up,   pull up   (default)
    "ud": {"flip_guest": False, "d0_sign": +1},  # guest up,   pull down
    "du": {"flip_guest": True, "d0_sign": -1},  # guest down, pull up
    "dd": {"flip_guest": True, "d0_sign": +1},  # guest down, pull down
    # Single-orientation mode (old apr/ behaviour): g1/g2 used exactly as
    # given, no guest flip, dummies on the g1 side (d0 < 0).
    "single": {"flip_guest": False, "d0_sign": -1},
}

# DCD frame spacing (ps) of production trajectories (and REST2 dU/ds records).
# The step interval follows the timestep, so frames stay FRAME_PS apart.
FRAME_PS = 10.0

# REST2 ramp spacing modes and two-ceiling auto-T_max defaults (Tier-1 BALANCED
# from the RBFE rest2-ladder study): Fisher–Rao geodesic spacing linear-sqrt-s
# (constant Δ√s across rungs), whole-guest pose-stability cap T_phys = 580 K,
# per-atom hot–environment coupling c_atom = 7.7 (kT)^2/atom, and per-rung
# residual REST2 exchange variance budget dV_budget = 1.0 (kT)^2.
REST2_SPACINGS = ("linear-sqrt-s", "geom-T")
REST2_RAMP_PHASES = ("pull", "attach")
REST2_T_PHYS_K = 580.0
REST2_C_ATOM = 7.7
REST2_DV_BUDGET = 1.0


@dataclass
class Config:
    # Inputs
    host: str = "host.sdf"
    guest: str = "guest.sdf"
    complex: str = "complex.pdb"

    # Resnames in the complex PDB
    host_resname: str = "MOL"
    guest_resname: str = "LIG"

    # Optional co-solute molecule that stays bound to the host while the guest
    # is pulled (e.g. pre-bound cholesterol in a 2:1 CD:CHL capping APR,
    # HG + H -> H2G, where host=CD1, cosolute=CHL, guest=CD2).
    cosolute: Optional[str] = None
    cosolute_resname: Optional[str] = None
    cosolute_mol2: Optional[str] = None
    cosolute_frcmod: Optional[str] = None
    # Constant (λ-independent) upper-walls distance restraint between host COM
    # and cosolute COM across attach/pull/release so the co-solute stays inside
    # the host cavity when the pulled guest leaves. Choose cosolute_wall_distance_ang
    # wide enough that U_wall == 0 in both bound (H2G) and unbound (HG + H) states.
    cosolute_wall_enabled: bool = False
    cosolute_wall_distance_ang: float = 7.0
    cosolute_wall_k: float = 10.0

    # Anchor atom names (g1/g2 also accept comma-separated atom names for
    # geometric-centroid anchors, e.g. 7 ring carbons of a pulled cyclodextrin).
    h1: Optional[str] = None
    h2: Optional[str] = None
    h3: Optional[str] = None
    g1: str = "O1"
    g2: str = "C4"

    # APR window schedule (equal-variance / thermodynamic-length spaced from
    # 43-run AsyncRE+REST2 empirical metrics + B0036_up A/B validation:
    # low-end-tuned 10-window attach for low TI bias and >=33% worst-host
    # acceptance; k_dist=2.5 kcal/mol/A^2 with 0.40/0.50/0.45 A pull spacing
    # for flat 25–38% pull acceptance and ~20% fewer windows; equal-SEM
    # ascending release spacing across the 12–75% band).
    attach_fractions: str = "0.00 0.70 2.20 5.20 10.50 18.50 30.00 46.50 69.50 100.00"
    release_fractions: str = (
        "0.00 5.80 12.00 19.30 27.30 36.60 46.00 59.20 74.90 100.00"
    )
    r0: float = 6.0  # initial D1↔G1 distance (Å) — first pull target
    r1: float = 24.0  # final D1↔G1 distance (Å) — clears 9 Å cutoff in bulk
    pull_offset: float = (
        0.5  # pull window spacing (Å) — ignored when pull_schedule is set
    )

    # Adaptive pull-window schedule (overrides r1/pull_offset for pull
    # windows when set; set to null to use uniform r0..r1 at pull_offset).
    # List of zone dicts, each with:
    #   r_start (Å), r_end (Å), delta (Å spacing), optional k_dist
    # Zones must be contiguous, ascending, and start at r0. Window targets
    # are arange(r_start, r_end, delta) per zone, so the last target is the
    # last zone's r_end - delta. A per-zone k_dist must equal the global
    # k_dist (non-uniform pull force constants are rejected: attach ends at
    # k_dist and the TI analysis assumes one pull force constant).
    #
    # Default (calibrated for k_dist=2.5 kcal/mol/Å²): 0.40 Å in the bound
    # cavity (6–8 Å), 0.50 Å across the flat harmonic metric zone (8–22 Å,
    # ~30% AsyncRE acceptance), and 0.45 Å over the final REST2 ramp-down tail
    # (22–24.25 Å, ~25–30% acc).
    pull_schedule: Optional[List] = field(
        default_factory=lambda: [
            {"r_start": 6.0, "r_end": 8.0, "delta": 0.40},
            {"r_start": 8.0, "r_end": 22.0, "delta": 0.50},
            {"r_start": 22.0, "r_end": 24.50, "delta": 0.45},
        ]
    )

    # Force constants
    k_dist: float = 2.5  # kcal/mol/Å² — distance pull force constant (uniform fallback)
    k_angle: float = 100.0  # kcal/mol/rad² — D2-D1-G1 (θ, pull-axis) angle
    # Guest orientation angle β = D1-G1-G2. beta_target: "auto" (measured in
    # the aligned build pose; >= 170° snaps to 180°), a constant angle in
    # (0, 180] degrees, or "none"/null to omit the restraint. The target is
    # constant across attach, pull and release (never ramped).
    k_beta: float = 25.0  # kcal/mol/rad² — D1-G1-G2 (β) angle
    beta_target: Optional[Union[str, float]] = "auto"
    k_host_static: float = 20.0  # kcal/mol/Å² — D1↔H1 host-anchor distance
    # kcal/mol/rad² — the 5 static host angle/dihedral (orientation) restraints
    k_host_angle: float = 250.0
    # Host conformational (glycosidic dihedral) restraints. On by default
    # (prevents slow macrocycle conformational drift for bulky guests).
    # Switched on during attach, held through pull and removed in release.
    host_conformational: bool = True
    host_fc: float = 6.0  # kcal/mol/rad² — used only if host_conformational
    # Must be 0: flat-bottom host dihedrals are not implemented correctly
    # (validation rejects > 0).
    host_fc_flat_width: float = 0.0
    # Optional guest conformational (glycosidic dihedral) restraints for a
    # macrocycle guest (e.g. a 2nd cyclodextrin pulled in a 2:1 APR). Ramped on
    # during attach, held through pull, and released in bulk during release.
    guest_conformational: bool = False
    guest_fc: float = 6.0  # kcal/mol/rad² — used only if guest_conformational

    # Dummy geometry
    d0_ang: float = 6.0  # |z| of D1 from origin
    # How the bound complex is oriented before the dummies are placed:
    # "principal" aligns the host's least-variance principal axis (the ring
    # normal of a macrocycle) with +Z, sign chosen so g1 → g2 points along
    # +Z; "guest" aligns the g1 → g2 vector with +Z (legacy). "principal"
    # falls back to "guest" for hosts without a well-separated ring axis.
    host_axis: str = "principal"

    # Solvation. implicit: true → no water box / ions / barostat; systems use
    # GB (HCT) with no cutoff, as the old apr/ --implicit. In implicit mode
    # <tag>/complex/solvated.* hold the UNSOLVATED complex (HMR applied if
    # use_hmr) so every later stage reads the same file names.
    implicit: bool = False
    water_model: str = "tip3p"  # explicit solvent model: tip3p | opc | opc3 | tip4pew
    margin_ang: float = 15.0
    ion_conc_m: float = 0.01

    # Equilibration
    equil_minimize_iter: int = 10000
    equil_nvt_ps: float = 100.0
    equil_npt_ps: float = 500.0
    equil_restraint_k: float = 5.0  # kcal/mol/Å² on heavy atoms

    # Production
    # HMR (hydrogen mass repartitioning) allows a 4 fs timestep by
    # transferring mass from bonded heavy atoms onto hydrogens (typical
    # H mass: 3.024 amu). Without HMR, the timestep falls back to 2 fs
    # (limited by hydrogen vibrations). The actual timestep is derived
    # via `timestep_ps()` — don't set it manually.
    use_hmr: bool = True
    temperature_K: float = 300.0
    # Production length per window (ns), by phase. `run` uses these unless
    # `--ns` is given. Sized for ~0.8–1.0 kcal/mol total ΔG SEM (pull carries
    # ~85% of the variance; attach and release converge well by 2 ns).
    ns_attach: float = 2.0
    ns_pull: float = 5.0
    ns_release: float = 2.0
    # Per-window restrained equilibration before production (ps, 2 fs step).
    window_equil_ps: float = 500.0
    # Production checkpoint interval (ps). The checkpoint records how many
    # DCD frames it corresponds to, so a resumed/extended run truncates the
    # DCD back to the checkpoint and never duplicates frames.
    checkpoint_ps: float = 1000.0

    # OpenMM platform for equilibration and production. CPU / Reference are
    # for tests and tiny smoke runs.
    platform: str = "CUDA"
    # MD engine for equilibration and production: "openmm" (stock) or
    # "cupotential" (NVIDIA nv_openmm_plugin: replaces NonbondedForce,
    # integrator and barostat at Simulation creation; system.xml stays stock).
    # cupotential needs explicit solvent, platform CUDA, the plugin installed
    # and every box side >= 3 x the 9 Å cutoff (checked at build and run).
    engine: str = "openmm"

    # REST2 ramp along the pull: guest-only solute tempering. Pull windows run
    # at an effective guest temperature that ramps from temperature_K (p000) up
    # to rest2_max_temp_K over rest2_ramp_windows windows, plateaus, and ramps
    # back down so the last pull window is at temperature_K again. Attach and
    # release windows are unscaled.
    #   rest2_spacing: "linear-sqrt-s" (default, constant Δ√s Fisher–Rao
    #     geodesic) or "geom-T" (legacy geometric temperature ramp).
    #   rest2_max_temp_K: "auto" (two-ceiling min(T_exch(N_hot, R), 580 K)
    #     from the guest atom count at build time) or an explicit float > T0.
    # The free-energy cost of changing the scaling is integrated from dU/ds
    # recorded during production (analysis reports it as fe_rest2). Explicit
    # solvent only.
    rest2: bool = True
    rest2_max_temp_K: Union[float, str] = "auto"
    rest2_ramp_windows: int = 5
    rest2_spacing: str = "linear-sqrt-s"
    # REST2 hot region beyond the guest: "none" (default, guest only) or
    # "substituents" (also every host atom outside the glucopyranose units:
    # the substituent groups beyond the glucose oxygen/carbon they are
    # attached to, which stays cold; see rest2.host_substituent_atoms).
    # Hot-cold terms across the covalent boundary (1-4 pairs, torsions) are
    # scaled by sqrt(s). "all": the whole host (cfg.host_resname) is hot
    # together with the guest (host-host x s, host-solvent x sqrt(s); no
    # covalent boundary). rest2_max_temp_K: auto uses the enlarged atom count.
    rest2_hot_host: str = "none"
    # Where the up-ramp happens. "pull" (default): as described above.
    # "attach": a000 (restraints off) is at s = 1 and s ramps down over the
    # attach windows of the REMD ladder (same spacing rule, spread evenly over
    # the attach intervals) so p000 — the attach lambda = 1 endpoint — is
    # already at s_min; the pull plateaus from p000 and ramps back to s = 1
    # over the last rest2_ramp_windows pull windows as before. Attach windows
    # then record dU/ds too and fe_rest2 integrates over attach + pull.
    # rest2_max_temp_K: auto still keys T_max to rest2_ramp_windows, so s_min
    # is the same in both modes.
    rest2_ramp_phase: str = "pull"

    # Shared topology: every pull window gets exactly the atoms (same water
    # count, ions and residue order) of <tag>/complex/solvated.prmtop and the
    # same dummy reference coordinates, so all attach + pull windows are one
    # Hamiltonian family that differs only in restraint parameters (and REST2
    # scale). Needed by replica exchange; implied by remd: true. Pull windows
    # are still seeded by translating the guest and solvated per window
    # (then trimmed to the reference water count). No effect with implicit.
    shared_topology: bool = True
    # Asynchronous Hamiltonian replica exchange over the attach + pull
    # windows of each tag (release windows still run independently). Needs
    # explicit solvent; implies shared_topology. remd_cycle_ps is the MD
    # length between exchange attempts and must divide the 10 ps DCD frame
    # spacing (1, 2, 2.5, 5 or 10 ps).
    remd: bool = True
    remd_cycle_ps: float = 2.0

    # Random seed for analysis bootstrapping and orientation-averaging MC,
    # so repeated analysis is reproducible.
    analysis_seed: int = 42

    # GPU dispatch
    cuda_gpus: List[str] = field(default_factory=lambda: ["0"])
    mps_per_gpu: int = 1

    # Which orientations to actually run. The two-orientation protocol
    # (Slochower-style -p/-s) is the default. ud/dd reproduce slochower's
    # -p/-s anchor+exit choices exactly (verified by geometry):
    #   ud = unflipped pose, G1=head (carboxyl), exit secondary  (≈ -p)
    #   dd = flipped pose,   G1=tail,            exit secondary   (≈ -s)
    # These are the two physically-distinct bound poses; their ΔG values are
    # Boltzmann-combined in analysis. Pull windows are translation-seeded and
    # solvated per-window (see windows.py) — no SMD.
    #   [uu]          — single natural orientation only
    #   [ud, dd]      — two-orientation protocol (default)
    tags: List[str] = field(default_factory=lambda: ["ud", "dd"])

    # Whether the suspicious-binding-mode heuristic in analysis may *exclude*
    # a tag from the orientation average. With translation-seeded pulls the
    # pull-work sign is reliable, so by default flagged tags are reported as
    # warnings only and still contribute to the Boltzmann average (a real
    # orientation should never be silently dropped). Set True to restore the
    # old auto-exclusion behaviour.
    exclude_flagged_tags: bool = False

    # Force field
    gaff: str = "gaff2"

    # Host / guest force-field and partial-charge routes (ignored for a
    # molecule whose *_mol2 / *_frcmod overrides are set — those win).
    #   host_ff: gaff2 | q4md_cd
    #     q4md_cd: GLYCAM04-typed q4md-CD files passed as host_mol2 /
    #       host_frcmod; adds their atom types + parm99.dat + the bundled
    #       glycam04.dat to tleap (the water model is re-asserted after them).
    #   host_charge (gaff2): auto | am1bcc | frag_resp | joint_resp
    #     auto: bundled q4md charges for native β-CD, AM1-BCC otherwise
    #       (fragment-based for cyclodextrins) — the historical behaviour.
    #     frag_resp / joint_resp: HF/6-31G* two-stage RESP of the capped
    #       glucopyranose monomers over resp_conformers conformers, fitted
    #       per conformer and averaged (frag_resp) or jointly (joint_resp).
    #   guest_ff: auto | lipid21 | gaff2 | openff-2.2.1
    #     auto: bundled Lipid21 for resname CHL, GAFF2 + AM1-BCC otherwise.
    #   guest_charge: auto | am1bcc | resp (gaff2); auto | elf10 | resp
    #     (openff-2.2.1, elf10 = NAGL AM1-BCC-ELF10); auto (auto, lipid21).
    # RESP needs QUICK >= 26.03 (GPU; $PAPRIKA_QUICK_BIN) or psi4
    # (resp_backend: auto | quick | psi4); OpenFF needs openff-toolkit,
    # openff-interchange and openff-nagl in this environment or in the one
    # whose python $PAPRIKA_OPENFF_PYTHON names.
    host_ff: str = "gaff2"
    host_charge: str = "auto"
    guest_ff: str = "auto"
    guest_charge: str = "auto"
    resp_conformers: int = 5
    resp_backend: str = "auto"

    # Extra tleap lines injected into EVERY tleap script (vacuum build,
    # dummy build, shared solvation and per-window solvation), right after
    # the `source leaprc.*` block and BEFORE any loadamberparams/loadmol2 —
    # so custom atom types exist before the host/guest templates load.
    # Used for non-GAFF host force fields; e.g. Q4MD-CD needs an
    # `addAtomTypes { ... }` block plus parm99.dat + glycam04.dat.
    # Paths inside these lines must be ABSOLUTE (tleap's cwd varies per
    # window). Default [] → existing projects are unaffected.
    extra_leap_lines: List[str] = field(default_factory=list)

    # Per-phase result sharing across tags: {phase: {consumer: source}} with
    # phase in {attach, release}. A consumer does not run that phase's
    # windows and reuses the source's per-phase data/fe/sem. Before sharing,
    # the restraints that change within the phase (the only ones that
    # contribute to its TI integral) must have identical atom indices,
    # targets and force constants in source and consumer — otherwise run /
    # analysis stop with an error. Default {} (no sharing): the old default
    # paired tags whose G1 anchors differ (e.g. uu/ud attach).
    share_phases: dict = field(default_factory=dict)

    # Pool orientation-independent release free energies across tags during
    # analysis (inverse-variance weighted mean with empirical between-tag SEM
    # inflation). Ignored when release is already shared via share_phases.
    pool_release: bool = False

    # Optional attach-phase guest wall restraint. When `wall_enabled`, an
    # upper-walls (host_COM ↔ G1) distance restraint is applied during ALL
    # attach windows at constant full force (NOT λ-scaled), and not at all
    # during pull/release. Purpose: keep the flipped guest from wandering
    # out of the cavity at low attach λ — directly measures G1's distance
    # from the host's geometric center (catches lateral excursions that
    # a D1↔G1 wall would miss). Force is constant across all attach
    # windows so ∂U/∂λ = 0 → contributes nothing to the TI integral.
    wall_enabled: bool = False
    wall_distance_ang: float = 4.0  # host_COM↔G1 threshold; U=0 below
    wall_k: float = 10.0  # kcal/mol/Å² (rk2 == rk3 → upper_walls)

    # Optional explicit parameter overrides — when set, skip antechamber /
    # fragmenter / bundled q4md and copy these files directly. Use to
    # reproduce a published setup with its exact charges and bonded params.
    # Relative paths (like host/guest/complex) resolve against the directory
    # of config.yml.
    host_mol2: Optional[str] = None
    host_frcmod: Optional[str] = None
    guest_mol2: Optional[str] = None
    guest_frcmod: Optional[str] = None

    # Internal (not a YAML key): directory of the loaded config file, used to
    # resolve relative input paths. Carried to dispatch workers by to_dict().
    config_dir: Optional[str] = None

    @classmethod
    def yaml_keys(cls) -> list[str]:
        return [f for f in cls.__dataclass_fields__ if f not in INTERNAL_FIELDS]

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        path = Path(path)
        with open(path) as f:
            data = yaml.load(f, Loader=Loader) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: expected a mapping of config keys")
        unknown = sorted(set(data) - set(cls.yaml_keys()))
        if unknown:
            raise ConfigError(
                f"{path}: unknown config key(s): {', '.join(unknown)}. "
                f"Run `config --template` for the list of valid keys."
            )
        cfg = cls(**data)
        cfg.config_dir = str(path.resolve().parent)
        return cfg

    def input_path(self, value: str | Path) -> Path:
        """Resolve an input file path from the config: absolute paths as-is,
        relative ones against the config file's directory (cwd if the
        config was not loaded from a file)."""
        p = Path(value)
        if p.is_absolute():
            return p
        base = Path(self.config_dir) if self.config_dir else Path.cwd()
        return (base / p).resolve()

    def validate(self) -> None:
        """Raise ConfigError for missing or unsupported settings."""
        errors = []
        missing = [k for k in ("h1", "h2", "h3") if not getattr(self, k)]
        if missing:
            errors.append(
                f"host anchors {', '.join(missing)} not set: h1, h2 and h3 must "
                f"all be host atom names (run `config --host ... --guest ...` "
                f"to detect them)"
            )
        if not self.tags:
            errors.append("tags must list at least one orientation tag")
        bad_tags = [t for t in self.tags if t not in TAGS]
        if bad_tags:
            errors.append(f"unknown tag(s) {bad_tags}; valid: {list(TAGS)}")
        if self.platform not in PLATFORMS:
            errors.append(f"platform {self.platform!r} not in {list(PLATFORMS)}")
        if self.host_fc_flat_width > 0:
            errors.append(
                "host_fc_flat_width > 0 is not supported (flat-bottom host "
                "dihedral restraints are not implemented correctly); use 0"
            )
        for k in ("ns_attach", "ns_pull", "ns_release"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                errors.append(f"{k} must be a positive number of ns")
        if not isinstance(self.host_conformational, bool):
            errors.append("host_conformational must be true or false")
        elif self.host_conformational and not self.host_fc > 0:
            errors.append("host_conformational: true needs host_fc > 0")
        if not isinstance(self.guest_conformational, bool):
            errors.append("guest_conformational must be true or false")
        elif self.guest_conformational and not self.guest_fc > 0:
            errors.append("guest_conformational: true needs guest_fc > 0")
        if self.host_resname == self.guest_resname:
            errors.append(
                f"host_resname and guest_resname must be distinct (both are "
                f"{self.host_resname!r})"
            )
        errors += self._cosolute_errors()
        if self.host_axis not in HOST_AXES:
            errors.append(f"host_axis {self.host_axis!r} not in {list(HOST_AXES)}")
        if (
            not isinstance(self.water_model, str)
            or self.water_model.lower() not in WATER_MODELS
        ):
            errors.append(
                f"water_model {self.water_model!r} not in {sorted(WATER_MODELS)}"
            )
        for k in ("k_beta", "k_host_angle", "k_angle"):
            if not _is_positive_number(getattr(self, k)):
                errors.append(f"{k} must be a positive number (kcal/mol/rad²)")
        errors += self._beta_target_errors()
        errors += self._pull_schedule_errors()
        errors += self._share_phases_errors()
        errors += self._engine_errors()
        errors += self._rest2_errors()
        errors += self._remd_errors()
        errors += self._ff_errors()
        if errors:
            raise ConfigError("invalid config:\n  - " + "\n  - ".join(errors))

    def _cosolute_errors(self) -> list[str]:
        errs = []
        has_file = bool(self.cosolute)
        has_rn = bool(self.cosolute_resname)
        if has_file != has_rn:
            errs.append("cosolute and cosolute_resname must be set together")
        if (self.cosolute_mol2 is None) != (self.cosolute_frcmod is None):
            errs.append("cosolute_mol2 and cosolute_frcmod must be set together")
        if has_rn:
            reserved = {self.host_resname, self.guest_resname, "DM1", "DM2", "DM3"}
            if self.cosolute_resname in reserved:
                errs.append(
                    f"cosolute_resname {self.cosolute_resname!r} collides with "
                    f"{sorted(reserved)}"
                )
        if not isinstance(self.cosolute_wall_enabled, bool):
            errs.append("cosolute_wall_enabled must be true or false")
        elif self.cosolute_wall_enabled:
            if not has_rn:
                errs.append("cosolute_wall_enabled: true requires cosolute_resname")
            if not _is_positive_number(self.cosolute_wall_distance_ang):
                errs.append("cosolute_wall_distance_ang must be a positive number (Å)")
            if not _is_positive_number(self.cosolute_wall_k):
                errs.append("cosolute_wall_k must be a positive number (kcal/mol/Å²)")
        return errs

    def _beta_target_errors(self) -> list[str]:
        try:
            normalize_beta_target(self.beta_target)
        except ValueError as e:
            return [str(e)]
        return []

    def beta_target_value(self) -> Union[str, float, None]:
        """beta_target normalized: "auto", a float (degrees) or None (omit)."""
        return normalize_beta_target(self.beta_target)

    def _pull_schedule_errors(self) -> list[str]:
        if not self.pull_schedule:
            return []
        errs = []
        prev_end = None
        for i, z in enumerate(self.pull_schedule):
            if not isinstance(z, dict) or not {"r_start", "r_end", "delta"} <= set(z):
                errs.append(f"pull_schedule[{i}] needs r_start, r_end, delta")
                continue
            extra = set(z) - {"r_start", "r_end", "delta", "k_dist"}
            if extra:
                errs.append(f"pull_schedule[{i}] has unknown key(s) {sorted(extra)}")
            if "k_dist" in z and float(z["k_dist"]) != float(self.k_dist):
                errs.append(
                    f"pull_schedule[{i}].k_dist={z['k_dist']} differs from "
                    f"k_dist={self.k_dist}: non-uniform pull force constants "
                    f"are not supported"
                )
            if not (float(z["delta"]) > 0 and float(z["r_end"]) > float(z["r_start"])):
                errs.append(f"pull_schedule[{i}] needs delta > 0 and r_end > r_start")
            if prev_end is None and abs(float(z["r_start"]) - float(self.r0)) > 1e-9:
                errs.append(
                    f"pull_schedule must start at r0={self.r0} (attach target); "
                    f"got r_start={z['r_start']}"
                )
            if prev_end is not None and abs(float(z["r_start"]) - prev_end) > 1e-9:
                errs.append(f"pull_schedule[{i}] is not contiguous with zone {i - 1}")
            prev_end = float(z["r_end"])
        return errs

    def _share_phases_errors(self) -> list[str]:
        errs = []
        if not isinstance(self.share_phases, dict):
            return ["share_phases must be a mapping {phase: {consumer: source}}"]
        for phase, mapping in self.share_phases.items():
            if phase not in ("attach", "release"):
                errs.append(f"share_phases: phase {phase!r} cannot be shared")
                continue
            for consumer, source in (mapping or {}).items():
                for t in (consumer, source):
                    if t not in TAGS:
                        errs.append(f"share_phases.{phase}: unknown tag {t!r}")
        return errs

    def _ff_errors(self) -> list[str]:
        errs = []
        if self.host_ff not in HOST_FFS:
            errs.append(f"host_ff {self.host_ff!r} not in {list(HOST_FFS)}")
        if self.host_charge not in HOST_CHARGES:
            errs.append(f"host_charge {self.host_charge!r} not in {list(HOST_CHARGES)}")
        elif self.host_ff == "q4md_cd":
            if not (self.host_mol2 and self.host_frcmod):
                errs.append(
                    "host_ff: q4md_cd needs the GLYCAM-typed q4md-CD host files "
                    "as host_mol2 and host_frcmod"
                )
            if self.host_charge != "auto":
                errs.append(
                    "host_ff: q4md_cd takes its charges from host_mol2; "
                    "host_charge must be auto"
                )
        elif (
            self.host_ff in HOST_FF_CHARGES
            and self.host_charge not in HOST_FF_CHARGES[self.host_ff]
        ):
            errs.append(
                f"host_charge {self.host_charge!r} is not valid with host_ff "
                f"{self.host_ff}; valid: {list(HOST_FF_CHARGES[self.host_ff])}"
            )
        if self.guest_ff not in GUEST_FFS:
            errs.append(f"guest_ff {self.guest_ff!r} not in {list(GUEST_FFS)}")
        elif self.guest_charge not in GUEST_FF_CHARGES[self.guest_ff]:
            errs.append(
                f"guest_charge {self.guest_charge!r} is not valid with guest_ff "
                f"{self.guest_ff}; valid: {list(GUEST_FF_CHARGES[self.guest_ff])}"
            )
        n = self.resp_conformers
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            errs.append("resp_conformers must be an integer >= 1")
        if self.resp_backend not in RESP_BACKENDS:
            errs.append(
                f"resp_backend {self.resp_backend!r} not in {list(RESP_BACKENDS)}"
            )
        return errs

    def has_custom_ff(self) -> bool:
        """True if any FF/charge choice differs from the historical routes."""
        return any(getattr(self, k) != FF_DEFAULTS[k] for k in FF_DEFAULTS)

    def _engine_errors(self) -> list[str]:
        if self.engine not in ENGINES:
            return [f"engine {self.engine!r} not in {list(ENGINES)}"]
        if self.engine != "cupotential":
            return []
        errs = []
        if self.implicit:
            errs.append(
                "engine: cupotential supports explicit solvent (PME) only; "
                "use engine: openmm with implicit: true"
            )
        if self.platform != "CUDA":
            errs.append(
                f"engine: cupotential needs platform: CUDA (got {self.platform!r})"
            )
        return errs

    def require_engine(self) -> None:
        """Raise ConfigError if the configured engine cannot run in this
        environment. Called by the stages that simulate (init, run), not by
        validate(), so `analysis` works in an environment without the plugin."""
        if self.engine != "cupotential":
            return
        reason = cupotential_import_error()
        if reason is not None:
            raise ConfigError(
                f"engine: cupotential but nv_openmm_plugin is not usable "
                f"in this environment ({reason})"
            )

    def _rest2_errors(self) -> list[str]:
        if not isinstance(self.rest2, bool):
            return ["rest2 must be true or false"]
        if not self.rest2:
            return []
        errs = []
        if self.implicit:
            errs.append(
                "rest2: true is not supported with implicit: true (GB "
                "charges/radii are not scaled); use explicit solvent"
            )
        n = self.rest2_ramp_windows
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            errs.append("rest2_ramp_windows must be an integer >= 1")
            return errs
        if (
            not isinstance(self.rest2_spacing, str)
            or self.rest2_spacing not in REST2_SPACINGS
        ):
            errs.append(
                f"rest2_spacing must be one of {REST2_SPACINGS}, "
                f"got {self.rest2_spacing!r}"
            )
        if self.rest2_hot_host not in ("none", "substituents", "all"):
            errs.append(
                f"rest2_hot_host must be 'none', 'substituents' or 'all', "
                f"got {self.rest2_hot_host!r}"
            )
        t_max = self.rest2_max_temp_K
        if isinstance(t_max, str):
            if t_max.strip().lower() != "auto":
                errs.append(
                    f"rest2_max_temp_K ({t_max!r}) must be 'auto' or a "
                    f"number > temperature_K ({self.temperature_K})"
                )
            elif not REST2_T_PHYS_K > self.temperature_K:
                errs.append(
                    f"rest2_max_temp_K='auto' requires temperature_K "
                    f"({self.temperature_K}) < {REST2_T_PHYS_K}"
                )
        elif (
            isinstance(t_max, bool)
            or not isinstance(t_max, (int, float))
            or not math.isfinite(t_max)
            or not t_max > self.temperature_K
        ):
            errs.append(
                f"rest2_max_temp_K ({t_max}) must be > temperature_K "
                f"({self.temperature_K})"
            )
        n_pull = len(self.pull_distances())
        phase = self.rest2_ramp_phase
        if not isinstance(phase, str) or phase not in REST2_RAMP_PHASES:
            errs.append(
                f"rest2_ramp_phase must be one of {REST2_RAMP_PHASES}, "
                f"got {phase!r}"
            )
            return errs
        if phase == "attach":
            if n_pull < n + 1:
                errs.append(
                    f"rest2_ramp_phase: attach with rest2_ramp_windows={n} needs "
                    f">= {n + 1} pull windows (p000 at T_max, {n} down to T0 at "
                    f"the last); the pull schedule has {n_pull}"
                )
            if len(str(self.attach_fractions).split()) < 2:
                errs.append("rest2_ramp_phase: attach needs >= 2 attach fractions")
            if isinstance(self.share_phases, dict) and "attach" in self.share_phases:
                errs.append(
                    "rest2_ramp_phase: attach cannot be combined with a shared "
                    "attach phase (share_phases.attach): the REST2 work over "
                    "the attach windows would come from another tag"
                )
            return errs
        need = 2 * n + 3
        if n_pull < need:
            errs.append(
                f"rest2 with rest2_ramp_windows={n} needs >= {need} pull "
                f"windows (p000 at T0, {n} up, >= 1 plateau window between "
                f"the two T_max windows, {n} down to T0 at the last); the pull "
                f"schedule has {n_pull}"
            )
        return errs

    def _remd_errors(self) -> list[str]:
        errs = []
        for k in ("shared_topology", "remd"):
            if not isinstance(getattr(self, k), bool):
                errs.append(f"{k} must be true or false")
        if errs or not self.remd:
            return errs
        if self.implicit:
            errs.append(
                "remd: true is not supported with implicit: true; use explicit "
                "solvent"
            )
        c = self.remd_cycle_ps
        if not _is_positive_number(c):
            return errs + ["remd_cycle_ps must be a positive number of ps"]
        n = FRAME_PS / float(c)
        if abs(n - round(n)) > 1e-9:
            errs.append(
                f"remd_cycle_ps ({c}) must divide the {FRAME_PS:g} ps frame "
                f"spacing evenly (e.g. 1, 2, 2.5, 5 or 10)"
            )
        for dt in (self.timestep_ps(), self.timestep_ps() / 2.0):
            steps = float(c) / dt
            if abs(steps - round(steps)) > 1e-6:
                errs.append(
                    f"remd_cycle_ps ({c}) is not a whole number of "
                    f"{dt * 1000:g} fs steps"
                )
                break
        return errs

    def uses_shared_topology(self) -> bool:
        """Pull windows share complex/solvated.prmtop (and the dummy
        reference): shared_topology: true or remd: true, explicit solvent
        only (implicit windows already share one topology)."""
        return bool(self.shared_topology or self.remd) and not self.implicit

    def remd_cycles_per_frame(self) -> int:
        return int(round(FRAME_PS / float(self.remd_cycle_ps)))

    def rest2_t_max(self, n_hot: Optional[int] = None) -> float:
        """Resolved peak effective guest temperature (K) for REST2.

        When ``rest2_max_temp_K`` is ``"auto"``, applies the two-ceiling rule
        ``min(T_exch(n_hot, R), T_phys)`` with ``T_phys = 580 K``,
        ``c_atom = 7.7 (kT)^2/atom``, and ``dV_budget = 1.0 (kT)^2`` (falling
        back to ``T_phys`` if ``n_hot`` is not supplied). Otherwise returns
        the explicit numeric ``rest2_max_temp_K``.
        """
        t_max = self.rest2_max_temp_K
        if isinstance(t_max, str):
            t_phys = REST2_T_PHYS_K
            if n_hot is None:
                return t_phys
            if n_hot <= 0:
                raise ValueError(f"n_hot must be > 0, got {n_hot}")
            t0 = float(self.temperature_K)
            n = int(self.rest2_ramp_windows)
            dsqrt = math.sqrt(REST2_DV_BUDGET / (REST2_C_ATOM * float(n_hot)))
            sqrt_s_exch = 1.0 - n * dsqrt
            sqrt_s_phys = math.sqrt(t0 / t_phys)
            sqrt_s = max(sqrt_s_exch, sqrt_s_phys)
            return t0 / (sqrt_s * sqrt_s)
        return float(t_max)

    def rest2_scales(self, n_hot: Optional[int] = None) -> list[float] | None:
        """REST2 scaling factor s = T0 / T_eff for every pull window (in
        pull order), or None when rest2 is off. p000 and the last window are
        at s = 1; ramp spacing follows ``rest2_spacing`` (``linear-sqrt-s``
        default or legacy ``geom-T``)."""
        if not self.rest2:
            return None
        n_pull = len(self.pull_distances())
        n = int(self.rest2_ramp_windows)
        t0 = float(self.temperature_K)
        t_max = self.rest2_t_max(n_hot=n_hot)
        attach_ramp = self.rest2_ramp_phase == "attach"
        if self.rest2_spacing == "linear-sqrt-s":
            sqrt_s_min = math.sqrt(t0 / t_max)
            scales = []
            for i in range(n_pull):
                k = min(n, n_pull - 1 - i) if attach_ramp else min(i, n, n_pull - 1 - i)
                sqrt_s = 1.0 - (k / n) * (1.0 - sqrt_s_min)
                scales.append(sqrt_s * sqrt_s)
            return scales
        temps = []
        for i in range(n_pull):
            k = min(n, n_pull - 1 - i) if attach_ramp else min(i, n, n_pull - 1 - i)
            temps.append(t0 * (t_max / t0) ** (k / n))
        return [t0 / t for t in temps]

    def rest2_attach_ramp(self) -> bool:
        """REST2 on and ramped up over the attach windows."""
        return bool(self.rest2) and self.rest2_ramp_phase == "attach"

    def rest2_attach_scales(
        self, n_attach: int, n_hot: Optional[int] = None
    ) -> list[float] | None:
        """REST2 s of the `n_attach` attach windows of the REMD ladder
        (a000 .. a{n_attach-1}; with continuous APR the last attach fraction
        is p000), or None unless ``rest2_ramp_phase: attach``. a000 is at
        s = 1 and the ramp continues evenly to p000 at s_min (index
        n_attach), with the same spacing rule as the pull ramp: constant
        Δ√s (``linear-sqrt-s``) or geometric T (``geom-T``)."""
        if not self.rest2_attach_ramp():
            return None
        n_attach = int(n_attach)
        if n_attach < 1:
            raise ValueError(f"n_attach must be >= 1, got {n_attach}")
        t0 = float(self.temperature_K)
        t_max = self.rest2_t_max(n_hot=n_hot)
        if self.rest2_spacing == "linear-sqrt-s":
            sqrt_s_min = math.sqrt(t0 / t_max)
            return [
                (1.0 - (i / n_attach) * (1.0 - sqrt_s_min)) ** 2
                for i in range(n_attach)
            ]
        return [t0 / (t0 * (t_max / t0) ** (i / n_attach)) for i in range(n_attach)]

    def pull_distances(self) -> np.ndarray:
        """Pull-window D1↔G1 targets (Å): pull_schedule zones if set, else
        arange(r0, r1 + pull_offset, pull_offset)."""
        if self.pull_schedule:
            dists = []
            for zone in self.pull_schedule:
                rs = np.round(
                    np.arange(zone["r_start"], zone["r_end"], zone["delta"]), 6
                )
                dists.extend(rs.tolist())
            return np.array(dists)
        return np.arange(self.r0, self.r1 + self.pull_offset, self.pull_offset)

    def max_pull_distance(self) -> float:
        """Largest pull target, used to size the solvent box: r1, or the last
        pull_schedule target when a schedule is set (r1 is ignored then)."""
        if self.pull_schedule:
            return float(self.pull_distances()[-1])
        return float(self.r1)

    def phase_ns(self, window: str) -> float:
        """Configured production length (ns) for a window name (a###/p###/r###)."""
        key = {"a": "ns_attach", "p": "ns_pull", "r": "ns_release"}.get(window[:1])
        if key is None:
            raise ValueError(f"cannot tell the phase of window {window!r}")
        return float(getattr(self, key))

    def cosolute_resnames(self) -> tuple[str, ...]:
        """Tuple containing `cosolute_resname` if configured, else ()."""
        return (self.cosolute_resname,) if self.cosolute_resname else ()

    def has_host_conformational(self) -> bool:
        """Whether host conformational restraints are active."""
        return bool(self.host_conformational)

    def has_conformational(self) -> bool:
        """THE gate for conformational restraints and release windows:
        release windows exist iff host_conformational or guest_conformational."""
        return bool(self.host_conformational or self.guest_conformational)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def timestep_ps(self) -> float:
        """Return the integration timestep (ps) implied by `use_hmr`.

        4 fs with HMR (hydrogen mass repartitioned to ~3 amu);
        2 fs without (standard masses + HBond constraints + rigid water).
        """
        return 0.004 if self.use_hmr else 0.002


INTERNAL_FIELDS = {"config_dir"}
# Defaults of the FF-choice keys (absent in configs older than these keys).
FF_DEFAULTS = {
    "host_ff": "gaff2",
    "host_charge": "auto",
    "guest_ff": "auto",
    "guest_charge": "auto",
    "resp_conformers": 5,
    "resp_backend": "auto",
}
HOST_AXES = ("principal", "guest")


def _is_positive_number(v) -> bool:
    return (
        not isinstance(v, bool)
        and isinstance(v, (int, float))
        and math.isfinite(v)
        and v > 0
    )


def normalize_beta_target(value) -> Union[str, float, None]:
    """Normalize a beta_target setting to "auto", a float in (0, 180] degrees,
    or None (no D1-G1-G2 restraint). Raises ValueError otherwise."""
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "auto":
            return "auto"
        if v in ("none", "null"):
            return None
        raise ValueError(
            f"beta_target {value!r} must be 'auto', 'none' or an angle in "
            f"(0, 180] degrees"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"beta_target {value!r} must be 'auto', 'none' or an angle in "
            f"(0, 180] degrees"
        )
    if not (math.isfinite(value) and 0.0 < value <= 180.0):
        raise ValueError(f"beta_target {value!r} must be an angle in (0, 180] degrees")
    return float(value)


class ConfigError(ValueError):
    pass


def load_config(path: Path = Path("config.yml"), validate: bool = True) -> Config:
    """Load (and by default validate) a :class:`Config` from a YAML file."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config.yml not found at {path.resolve()}")
    cfg = Config.from_yaml(path)
    if validate:
        cfg.validate()
    return cfg

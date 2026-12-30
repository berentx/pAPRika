# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

pAPRika is a Python toolkit for setting up, running, and analyzing free energy molecular dynamics simulations using the Attach-Pull-Release (APR) method. It supports AMBER (primary), GROMACS, and NAMD simulation engines.

## Commands

### Running Tests
```bash
pytest -v --cov=paprika --cov-report=xml paprika
# Single test file:
pytest -v paprika/tests/test_analysis.py
# Single test:
pytest -v paprika/tests/test_analysis.py::test_function_name
```

### Linting
```bash
isort --profile=black --check-only paprika
black paprika --check
flake8 paprika
# Auto-fix formatting:
isort --profile=black paprika && black paprika
```

### Installation
```bash
pip install --no-deps .
```

## Architecture

### Core Workflow (APR Method)

1. **Build** (`paprika/build/`) — Align structures along Z-axis, add dummy atoms, build AMBER topology via TLeap
2. **Restraints** (`paprika/restraints/`) — Define Distance/Angle/Torsion restraints across attach/pull/release windows
3. **Simulate** (`paprika/simulate/`) — Run MD simulations (AMBER primary, GROMACS/NAMD secondary)
4. **Analyze** (`paprika/analysis.py`) — Compute binding free energies via thermodynamic integration

### Key Classes

- **`DAT_restraint`** (`paprika/restraints/restraints.py`) — Core restraint class; defines static/guest/conformational/wall restraints with multi-phase force constants and targets
- **`fe_calc`** (`paprika/analysis.py`) — Main free energy analysis; supports TI with blocking analysis and bootstrap uncertainty
- **`AMBER`** (`paprika/simulate/amber.py`) — AMBER simulation wrapper with config management
- **`TLeap`** (`paprika/build/system/tleap.py`) — Interface for building AMBER topology/coordinate files
- **`CyclodextrinFragmenter`** (`paprika/build/system/fragmenter.py`) — Fragment-based GAFF2 parametrization for macrocycles (e.g. cyclodextrin). Auto-detects glucopyranose monomers via SMARTS. Key method: `parametrize(output_mol2, output_frcmod, work_dir=...)` which runs antechamber per-fragment then assembles the full mol2+frcmod.

### Restraint Export Formats

`DAT_restraint` objects can be exported to multiple formats:
- AMBER NMR restraints (`paprika/restraints/amber.py`)
- PLUMED (`paprika/restraints/plumed.py`)
- Colvars (`paprika/restraints/colvars.py`)
- OpenMM custom forces (`paprika/restraints/openmm.py`)

### Unit System

Uses Pint units via `openff-units`. Default AMBER convention units (Dalton, angstrom, degrees, kcal/mol). Functions accept and automatically convert Pint quantities.

### OpenFF Evaluator Integration

`paprika/evaluator/` provides wrappers (`Setup`, `Analyze`) to integrate pAPRika into the OpenFF Evaluator workflow.

### CLI Tools

`md/` is a standalone CLI directory run directly with `python md/cli.py <subcommand>` from the working directory where simulation data will be stored (it imports its sibling modules; not an installed package). The APR workflow lives in the installed package `paprika.workflows.apr`; `apr/cli.py` is only a shim for it.

#### `md/` — Plain OpenMM simulations (no APR, no AMBER)

Subcommands: `init`, `run`, `analysis`

```bash
# Build and solvate system into windows/
python md/cli.py init --host BCD.sdf --guest LIG.sdf --nrep 3 --nwater 2000
python md/cli.py init --host BCD.sdf --guest LIG.sdf --fragment   # fragment-based charges for host
python md/cli.py init --complex complex.pdb --host BCD.sdf --guest LIG.sdf

# Run minimization + equilibration + production
python md/cli.py run --ns 10 --temp 300
python md/cli.py run --extend --ns 5   # extend existing production
```

`md init` flow: parametrize with antechamber/parmchk2 → build vacuum complex via TLeap → align principal axes → solvate with TIP3P → serialize OpenMM system to `windows/{n}/system.xml`.

`md run` flow: load `system.xml` → minimize with positional restraints on heavy atoms → 1 ns NVT equilibration → NpT production. Outputs: `minimized.pdb`, `equilibration.rst`, `production.dcd/.log/.rst`.

The `--fragment` flag in `md init` uses `CyclodextrinFragmenter.parametrize()` instead of running antechamber on the full host molecule — essential for large macrocycles where direct AM1-BCC is prohibitively slow.

#### APR workflow — `paprika.workflows.apr` (config-driven, AMBER topology + OpenMM)

Subcommands: `config`, `param`, `init`, `run`, `analysis`, `fovus`. Run from the project directory (outputs go to the cwd); `python apr/cli.py ...` is equivalent to `python -m paprika.workflows.apr.cli ...`.

```bash
python -m paprika.workflows.apr.cli config --template                 # commented config.yml with all defaults
python -m paprika.workflows.apr.cli config --host host.sdf --guest guest.sdf --complex complex.pdb
python -m paprika.workflows.apr.cli param                             # parametrization only (RESP / OpenFF routes)
python -m paprika.workflows.apr.cli init                              # all tags in config.tags, GPU pool
python -m paprika.workflows.apr.cli run                               # all (tag, window) jobs to the per-phase lengths; resumes/extends
python -m paprika.workflows.apr.cli run --ns 20 --tag ud --window 'p005,p01?'   # extend selected windows to 20 ns total
python -m paprika.workflows.apr.cli analysis                          # per-tag ΔG + orientation average
python -m paprika.workflows.apr.cli --config other/config.yml init    # inputs resolve relative to that file
python -m paprika.workflows.apr.cli fovus prep dir1/ dir2/ -o fovus_job/        # stage spot Fovus AsyncRE job (Beren APR REMD GPU)
python -m paprika.workflows.apr.cli fovus submit fovus_job/ --job-name my-batch # submit via fovus v2 CLI
python -m paprika.workflows.apr.cli fovus extend fovus_job/ -o fovus_10ns/ --ns-pull 10  # cloud-to-cloud continuation via --last-job-id
python -m paprika.workflows.apr.cli fovus download fovus_job/ --light           # download analysis/plots/logs (skip .dcd)
```

- All settings live in `config.yml` (`Config` in `paprika/workflows/apr/config.py`; template `data/config_template.yml`). Unknown keys are an error. `h1`/`h2`/`h3` (host anchor atom NAMES) are required — `config --host/--guest` detects them (C1 of glucopyranose monomers 0, 2, -2 in the mol2 the pipeline will load) together with `g1`/`g2`, the host FF route and residue names.
- `tags`: `uu`/`ud`/`du`/`dd` (guest up/down × pull up/down; Boltzmann-combined in analysis) or `single` (g1/g2 as given, no flip). `implicit: true` → GB (HCT), no water/barostat. `platform: CUDA|OpenCL|CPU|Reference`.
- Host conformational restraints and release windows are on by default (`host_conformational: true`, `Config.has_host_conformational()`; force constant `host_fc`). They are applied in attach and pull and removed in release. Default pull parameters: `k_dist: 4.0`, `pull_schedule` (`0.35 Å` cavity-exit `6–14 Å`, `0.40 Å` bridge `14–18 Å`, `0.50 Å` bulk `18–24 Å`), `rest2: true` (`rest2_ramp_windows: 5`), `shared_topology: true`, `remd: true` (`remd_cycle_ps: 2.0`).
- `init` flow (per tag, dispatched over `cuda_gpus` × `mps_per_gpu`): shared param (`common/param.py`: bundled q4md for β-CD, `CyclodextrinFragmenter` for other CDs, antechamber otherwise, Lipid21 for guest resname CHL, or explicit `*_mol2/*_frcmod`) + MCS atom renaming of the complex → build (z-align, optional guest flip, dummy atoms; `build.py`) → solvate (`common/leap.py`) → restrained equilibration (`equil.py`) → restraints + translation-seeded, per-window-solvated pull windows (`windows.py`) → `system.xml` per window (`system.py`).
- Force-field / charge routes (`common/param.py`; explicit `*_mol2`/`*_frcmod` overrides always win): `host_ff: gaff2|q4md_cd|openff-2.2.1|openff-2.3.0|openff-3.0.0-rc1|openff-3.0.0` × `host_charge: auto|am1bcc|nagl|elf10|frag_resp|joint_resp` (`auto` = historical for `gaff2`, native NAGL for OpenFF); `guest_ff: auto|lipid21|gaff2|openff-2.2.1|openff-2.3.0|openff-3.0.0-rc1|openff-3.0.0` × `guest_charge` (`am1bcc|resp` for gaff2, `nagl|elf10|resp` for OpenFF). RESP (`common/resp.py`): multi-conformer HF/6-31G* Bayly two-stage RESP (capped-monomer fragments for CDs; `resp_conformers`, `resp_backend: auto|quick|psi4`, QUICK via `$PAPRIKA_QUICK_BIN`), spliced into the GAFF2 template so atom names never change. OpenFF (`common/openff_param.py`): Interchange → prmtop → mol2 + frcmod + `{host,guest}/leap_lines.json` (addAtomTypes) with new element-led, non-colliding 2-char types (2-letter element symbols reserved so tleap keeps exact `ATOMIC_NUMBER`, and guest types avoid host types when both use OpenFF); Sage 2.3+ / Rosemary 3.0+ use their built-in `<NAGLCharges>` handler, Sage 2.2.1 uses `openff-gnn-am1bcc-1.0.0.pt`; runs in-process or under `$PAPRIKA_OPENFF_PYTHON`. `q4md_cd` takes GLYCAM-typed files as `host_mol2/frcmod` and adds addAtomTypes + parm99.dat + bundled `data/q4md/glycam04.dat` (dihedral comments must not start with a number — tleap reads it as SCEE); `common/leap.py` re-sources the water leaprc after any parameter-loading extra lines (glycam04 would otherwise overwrite OPC/TIP3P OW/HW). `param` subcommand runs parametrization only. `fovus prep` drops default-valued FF keys and pins non-default routes as `*.param.mol2/frcmod` overrides + `extra_leap_lines` (copies `glycam04.dat` to `/run`), so older images work and the cloud needs no QM/OpenFF.
- Production length per window comes from `ns_attach`/`ns_pull`/`ns_release` (ns) in the config; `run --ns N` overrides it for every selected window (a total, not an increment). `--window` is `all` or a comma list of names / shell-style patterns, each of which must match something.
- `run`: minimize (clash/jam recovery) → `window_equil_ps` restrained equilibration → production with periodic checkpoints (`production.chk`); extending/resuming truncates the DCD to the checkpoint.
- `engine: openmm|cupotential` (default openmm). cupotential = NVIDIA `nv_openmm_plugin` (needs the Python 3.12 / OpenMM 8.4 env): NonbondedForce, LangevinMiddle integrator and MC barostat are swapped in when the Simulation is created (`common/engine.py`); system.xml stays stock. Validation rejects it with `implicit: true`, a non-CUDA platform, or a missing plugin; box sides must be ≥ 3 × 9 Å cutoff (checked at build/equil/run, 15 % allowance for fresh-box NPT compression).
- `rest2: true` (+ `rest2_max_temp_K` 600, `rest2_ramp_windows` 3): guest-only REST2 on PULL windows, s = T0/T_eff ramped geometrically up from p000 (s=1), plateau, and back to s=1 at the last pull window (needs ≥ 2·ramp+3 pull windows; explicit solvent only). Implemented with NonbondedForce parameter offsets + a CustomTorsionForce (`apr/rest2.py`); system.xml keeps s=1 defaults (OpenMM's dispersion correction is fixed at Context creation) and the window's s lives in `<window>/rest2.json`. Production writes dU/ds per DCD frame to `rest2_duds.dat` (kcal/mol, kept in step with the DCD through resume/truncation/NaN rollback). Analysis adds `fe_rest2 = -∫<dU/ds> ds` (trapezoid, blocked SEMs) to ΔG and reports it separately. `rest2_ramp_phase: attach` (default `pull`) moves the up-ramp into the attach windows of the ladder (a000 s=1, constant Δ√s to s_min at p000; pull plateaus from p000, same ramp-down, same auto T_max); attach windows then carry REST2 terms + rest2.json + dU/ds, and fe_rest2 integrates over attach + pull (closed-path check; W_attach/W_pull split). `rest2_hot_host: none|substituents|all` enlarges the hot region beyond the guest: `substituents` adds the host atoms outside the glucopyranose units (linking glucose O stays cold; hot–cold bonded terms across the boundary × √s), `all` adds every atom of `host_resname` (host–host × s, host–solvent × √s); `rest2_max_temp_K: auto` uses the enlarged atom count (`rest2.cfg_hot_atoms`, `rest2.host_atoms`).
- 2:1 complexes (HG + H → H2G): `cosolute` / `cosolute_resname` (+ `cosolute_mol2`/`cosolute_frcmod` overrides) add a third molecule that stays with the host while the guest (e.g. a second cyclodextrin) is pulled; `cosolute_wall_enabled` (+ `cosolute_wall_distance_ang` 7.0, `cosolute_wall_k` 10.0) adds a constant upper-wall host COM ↔ co-solute COM restraint in every phase. Guest anchors may be geometric centroids of several atoms, and `guest_conformational: true` (`guest_fc`) restrains the glycosidic dihedrals of a macrocycle guest. Tests: `tests/test_two_to_one.py`.
- Geometry/restraints: `host_axis: principal` (default) puts the host's least-variance principal axis (SVD of host heavy atoms) on +Z, signed so g1→g2 points +Z, and falls back to the legacy g1→g2 alignment (`host_axis: guest`) for hosts without a separated ring axis (s3/s2 > 0.75). The 6 static host-orientation restraints (`k_host_static`, `k_host_angle` 250) are referenced to the aligned build pose (`solvated.rst7`) and also applied during the shared equilibration. Guest restraints are [r, θ = D2-D1-G1 (`k_angle`), β = D1-G1-G2 (`k_beta` 25)]; `beta_target: auto` measures β in the build pose (≥ 170° → 180°), a number fixes it, `none` drops β (2 guest restraints; analysis passes `[r, θ, None, None, β|None, None]` to `compute_ref_state_work`). β is constant across all phases.
- `shared_topology: true` (implied by `remd: true`; explicit solvent only): every pull window is per-window tleap-solvated with the reference ion pairs, rigidly aligned so its dummies coincide with `complex/solvated.rst7`, solvent re-imaged and the farthest waters stripped to the reference count, then written on `complex/solvated.prmtop`'s atom order (no per-window prmtop); dummy positional restraints of all windows come from `complex/solvated.pdb`. Fresh shared projects centre the shared box on the guest's pull-span midpoint (`complex/shared_frame.json`); seeding checks the guest centroid stays ≥ 3 Å inside the (equilibrated) cell for every pull target. `pull.done` records the seeding mode (JSON; legacy text = independent) and init refuses to mix modes.
- `remd: true` (+ `remd_cycle_ps` 2.0, must divide the 10 ps frame spacing; `FRAME_PS` lives in config.py): `run` equilibrates every attach + pull window (`dispatch.run_equil_pool`), then `remd.run_tag_remd` runs asynchronous H-REMD over the ladder from `create_window_list` (consumer tags of shared attach phases are pull-only); release windows still use the per-window pool. `--window` subsets are rejected. The template System and per-state table come from diffing every ladder `system.xml` (varying restraints → `remd<n>_*` Context globals; `verify_ladder` checks state k == window k numerically). Exchange energies: CPU restraint evaluator + REST2 3-probe decomposition U(s) = s·U_gg + √s·U_ge + c (also gives dU/ds). Persistent spawn workers (min(pool, K//2)) write DCD → dU/ds → fsync → `production.chk` per window, so REMD ↔ non-REMD restarts share files. Diagnostics: `<tag>/windows/remd/remd_{state,summary}.json`. cuPotential sizes its cell-list envelope at Context creation, so workers build for the largest replica box and rebuild if a box outgrows it.
- `fovus` subcommand (`paprika/workflows/apr/fovus.py`, templates in `data/fovus/`): stages one or more APR project directories into a self-contained Fovus job (`fovus_config.json` + `job/<task>/{inputs,config.yml,run.sh}`) targeting `sunhwan/beren-paprika-remd:latest` (built from `Dockerfile` with `nv-openmm-plugin` + `cuda-compat-13-4`) and the `Beren APR REMD GPU` profile. Defaults to spot/preemptible (`allowPreemptible: true`, `isResumableWorkload: true`; pass `--on-demand` otherwise), rewrites input paths to local basenames, sets `engine: cupotential`, and renders `run.sh` with in-container NVIDIA MPS (`MPS_PER_GPU=auto`, scaled to `clamp(nproc/N_GPU, 1, 30)`). `fovus extend` stages a cloud-to-cloud continuation job using `--last-job-id` (auto-read from `.fovus/job_data.json`), restoring previous checkpoints from `/fovus-last-job/<task>` once on the cloud node (spot-retry safe via `.fovus_last_job_restored`) for either whole-phase REMD extensions (`--ns-pull 10`) or targeted window subsets (`--window 'p010,p011' --ns 10`, auto-disabling `remd` while keeping `shared_topology: true`). `fovus submit` / `fovus download [--light]` wrap the Fovus v2 CLI (`fovus >= 2.0`).
- Any failed tag/window makes `init`/`run`/`analysis` exit non-zero.
- Layout: `paprika/workflows/common/` (param, resp, openff_param, atom_names, leap, openmm_run, engine) and `paprika/workflows/apr/` (config, paths, anchors, build, restraints, windows, system, rest2, remd, equil, run, dispatch, analysis, compose, fovus, cli, data/, tests/). Tests: `pytest paprika/workflows`.

## Code Style

- Black formatting, line length 88
- isort with `--profile=black`
- Flake8 with select rules (see `setup.cfg`)
- NumPy-style docstrings

## Dependencies

Requires AmberTools in PATH (or conda-installed). Optional: OpenMM, PLUMED, GROMACS. See `devtools/conda-envs/test_env.yaml` for the full test environment.

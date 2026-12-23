"""
Stage: build per-window OpenMM system.xml files.

For each (tag, window) load the shared solvated.prmtop + the per-window
system.pdb (translation-seeded snapshot for pull windows; equil-pdb for attach;
last-pull for release). Apply phase-and-window-aware DAT restraints via
paprika's apply_dat_restraint, plus positional restraints on dummies.
Serialize to <tag>/windows/<w>/system.xml.

Idempotent — skips if system.xml already exists.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit

from paprika.io import load_restraints
from paprika.restraints.openmm import apply_dat_restraint, apply_positional_restraints
from paprika.restraints.restraints import create_window_list
from paprika.restraints.utils import parse_window

from ..common.engine import check_cupotential_box
from . import rest2
from .config import Config
from .paths import paths
from .restraints import setup_guest_wall_restraints

logger = logging.getLogger("system")


def _sync_pdb_box(pdb_path: Path, box_vectors) -> None:
    """Rewrite the CRYST1 record of `pdb_path` to the given (rectangular)
    box so readers that take the box from the PDB (app.Simulation does)
    see the same box as the rst7."""
    a, b, c = (box_vectors[i][i].value_in_unit(unit.angstrom) for i in range(3))
    cryst = (
        f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} "
        f"{'P 1':<11}{1:>4}\n"
    )
    lines = pdb_path.read_text().splitlines(keepends=True)
    out, done = [], False
    for line in lines:
        if line.startswith("CRYST1"):
            if not done:
                out.append(cryst)
                done = True
            continue
        out.append(line)
    if not done:
        out.insert(0, cryst)
    pdb_path.write_text("".join(out))


def _pdb_atom_count(pdb_path: Path) -> int:
    with open(pdb_path) as f:
        return sum(1 for line in f if line.startswith(("ATOM", "HETATM")))


def create_system(cfg: Config, prmtop: app.AmberPrmtopFile) -> openmm.System:
    """OpenMM system for the complex: PME (0.9 nm) + rigid water in explicit
    solvent; no cutoff + GB (HCT, as the old apr/ --implicit) in implicit."""
    if cfg.implicit:
        return prmtop.createSystem(
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
            implicitSolvent=app.HCT,
        )
    return prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
    )


def _hot_region(cfg: Config, topology, hot) -> dict | None:
    """rest2.json record of an enlarged hot region (None = guest only)."""
    if cfg.rest2_hot_host == "none":
        return None
    n_guest = len(rest2.guest_atoms(topology, cfg.guest_resname))
    return {
        "rule": f"guest + host {cfg.rest2_hot_host}",
        "n_hot": len(hot),
        "n_guest": n_guest,
        "n_host": len(hot) - n_guest,
    }


def build_window_system(
    cfg: Config,
    prmtop_path: Path,
    pdb_path: Path,
    all_restraints,
    host_restraints,
    guest_restraints,
    static_restraints,
    wall_restraints,
    window: str,
    out_xml: Path,
    dummy_ref_pdb: Path | None = None,
) -> None:
    """Build & serialize a single (window) system.xml.

    The system's default periodic box is set from the window's rst7 (the
    equilibrated / per-window box), not the prmtop's pre-equilibration box,
    and the window PDB's CRYST1 is synced to it. Dummy positional restraints
    are referenced to `dummy_ref_pdb` (shared topology: one reference for all
    windows) or else to the window's own system.pdb.
    """
    prmtop = app.AmberPrmtopFile(str(prmtop_path))
    system = create_system(cfg, prmtop)
    window_number, phase = parse_window(window)
    if not cfg.implicit:
        inpcrd = app.AmberInpcrdFile(str(pdb_path.with_suffix(".rst7")))
        if inpcrd.boxVectors is None:
            raise RuntimeError(f"{pdb_path.with_suffix('.rst7')} has no box")
        if cfg.engine == "cupotential":
            # Attach windows reuse the NPT-equilibrated box; pull / release
            # windows are freshly solvated and still compress.
            check_cupotential_box(
                inpcrd.boxVectors, 0.9, fresh=phase != "attach", where=window
            )
        system.setDefaultPeriodicBoxVectors(*inpcrd.boxVectors)
        _sync_pdb_box(pdb_path, inpcrd.boxVectors)

    # Dummy positional restraints
    apply_positional_restraints(str(dummy_ref_pdb or pdb_path), system, force_group=15)

    for r in static_restraints:
        apply_dat_restraint(system, r, phase, window_number, force_group=10)
    for r in guest_restraints:
        apply_dat_restraint(system, r, phase, window_number, force_group=11)
    for r in host_restraints:
        apply_dat_restraint(system, r, phase, window_number, force_group=12)

    # Attach-only auxiliary wall restraint. Constant force across attach
    # windows (force_group=13 to keep separate from λ-scaled groups).
    if phase == "attach":
        for r in wall_restraints:
            apply_dat_restraint(system, r, "attach", window_number, force_group=13)

    # REST2 ramp: pull windows get the guest scaling terms (at their s = 1
    # defaults) and a rest2.json recording the window's s; see rest2.py.
    # With rest2_ramp_phase: attach the attach windows of the ladder get them
    # too (a000 at s = 1, ramping to s_min at p000).
    if phase == "pull" and cfg.rest2:
        hot = rest2.cfg_hot_atoms(cfg, prmtop.topology)
        s = cfg.rest2_scales(n_hot=len(hot))[window_number]
        counts = rest2.apply_rest2(system, hot)
        rest2.write_meta(
            out_xml.parent,
            s,
            cfg.temperature_K,
            counts,
            _hot_region(cfg, prmtop.topology, hot),
        )
    elif phase == "attach" and cfg.rest2_attach_ramp():
        hot = rest2.cfg_hot_atoms(cfg, prmtop.topology)
        n_attach = _n_attach_windows(guest_restraints)
        if window_number >= n_attach:
            raise RuntimeError(
                f"{window}: attach window outside the {n_attach}-window ladder"
            )
        s = cfg.rest2_attach_scales(n_attach, n_hot=len(hot))[window_number]
        counts = rest2.apply_rest2(system, hot)
        rest2.write_meta(
            out_xml.parent,
            s,
            cfg.temperature_K,
            counts,
            _hot_region(cfg, prmtop.topology, hot),
        )

    out_xml.write_text(openmm.XmlSerializer.serialize(system))


def _n_attach_windows(guest_restraints) -> int:
    """Attach windows in the window list (with continuous APR the last attach
    fraction is p000, so this is len(attach_fractions) - 1)."""
    return sum(1 for w in create_window_list(guest_restraints) if w.startswith("a"))


def rest2_ladder_scales(cfg: Config, window_list: list, n_hot: int) -> dict:
    """{window: s} for every REST2 window of `window_list` (attach windows
    only with rest2_ramp_phase: attach), in ladder order."""
    out = {}
    if not cfg.rest2:
        return out
    attach = [w for w in window_list if w.startswith("a")]
    pull = [w for w in window_list if w.startswith("p")]
    a_s = cfg.rest2_attach_scales(len(attach), n_hot=n_hot)
    if a_s is not None:
        out.update(zip(attach, a_s))
    out.update(zip(pull, cfg.rest2_scales(n_hot=n_hot)))
    return out


def stage_build_systems(cfg: Config, tag: str) -> None:
    """Build system.xml for every window of `tag`. Idempotent."""
    P = paths(cfg)
    T = P.tag(tag)

    if not T.restraints_json.exists():
        raise RuntimeError(f"[{tag}] restraints not yet built; run init first")

    all_restraints = load_restraints(filepath=str(T.restraints_json))
    host_restraints = load_restraints(filepath=str(T.host_restraints_json))
    guest_restraints = load_restraints(filepath=str(T.guest_restraints_json))
    # Static restraints = all − host − guest. Order in restraints.json matches
    # the (static, host, guest) save order from windows.py.
    n_g = len(guest_restraints)
    n_h = len(host_restraints)
    static_restraints = all_restraints[: len(all_restraints) - n_g - n_h]

    window_list = create_window_list(guest_restraints)
    logger.info(f"[{tag}] building {len(window_list)} window system.xml files")

    # Optional attach-only (host_COM ↔ G1) upper-walls restraint. Built
    # here (not in windows.py) so it never enters the pull-window setup. Uses the
    # host residue mask for group1 (→ pAPRika auto-promotes to centroid)
    # and the G1 mask from the first guest restraint, which is the D1↔G1
    # distance restraint by construction.
    active_top = T.solvated_top
    active_rst7 = T.solvated_rst7
    logger.info(f"[{tag}] system.xml topology: {active_top.name}")

    wall_restraints = []
    if cfg.wall_enabled:
        n_attach = len([w for w in window_list if w.startswith("a")])
        host_mask = f":{cfg.host_resname}"
        g1_mask = guest_restraints[0].mask2
        import parmed as pmd

        struct = pmd.load_file(str(active_top), str(active_rst7))
        wall_restraints = setup_guest_wall_restraints(
            struct,
            host_mask,
            g1_mask,
            windows=[
                n_attach,
                len([w for w in window_list if w.startswith("p")]),
                len([w for w in window_list if w.startswith("r")]),
            ],
            attach_fractions=[1.0] * n_attach,  # constant full force
            r_wall=cfg.wall_distance_ang,
            k_wall=cfg.wall_k,
        )
        logger.info(
            f"[{tag}] wall: host_COM↔G1 upper_walls r={cfg.wall_distance_ang:.1f} Å "
            f"k={cfg.wall_k:.1f} kcal/mol/Å² (attach windows only, λ-independent)"
        )

    if cfg.rest2:
        n_pull = len([w for w in window_list if w.startswith("p")])
        n_hot = len(
            rest2.cfg_hot_atoms(cfg, app.AmberPrmtopFile(str(active_top)).topology)
        )
        scales = cfg.rest2_scales(n_hot=n_hot)
        if len(scales) != n_pull:
            raise RuntimeError(
                f"[{tag}] rest2 schedule has {len(scales)} windows "
                f"but the restraints define {n_pull} pull windows"
            )
        t_max = cfg.rest2_t_max(n_hot=n_hot)
        mode = "auto" if isinstance(cfg.rest2_max_temp_K, str) else "explicit"
        logger.info(
            f"[{tag}] REST2: spacing={cfg.rest2_spacing}, "
            f"T_max={t_max:.1f} K ({mode}, n_hot={n_hot}, "
            f"hot_host={cfg.rest2_hot_host}), s_min={min(scales):.4f}, "
            f"ramp={cfg.rest2_ramp_windows}"
        )
        if cfg.rest2_attach_ramp():
            ladder_s = rest2_ladder_scales(cfg, window_list, n_hot)
            logger.info(
                f"[{tag}] REST2 ramp_phase=attach s ladder: "
                + " ".join(f"{w}={v:.4f}" for w, v in ladder_s.items())
            )

    shared = cfg.uses_shared_topology()
    dummy_ref = T.solvated_pdb if shared else None
    n_ref_atoms = None
    if shared:
        n_ref_atoms = app.AmberPrmtopFile(str(active_top)).topology.getNumAtoms()
        logger.info(
            f"[{tag}] shared topology: every window on {active_top.name}, "
            f"dummy restraints referenced to {T.solvated_pdb.name}"
        )

    n_built = 0
    for w in window_list:
        if w.startswith("r") and not cfg.has_conformational():
            logger.info(
                f"[{tag}] skipping system.xml for {w} "
                f"(no conformational restraints — release contributes 0)"
            )
            continue
        d = T.windows_dir / w
        d.mkdir(parents=True, exist_ok=True)
        out = d / "system.xml"
        if out.exists():
            continue
        pdb = d / "system.pdb"
        if not pdb.exists():
            raise RuntimeError(
                f"[{tag}] window {w}: no system.pdb (window " f"seeding missing?)"
            )
        # Pull windows (and release windows that reuse the last pull box) are
        # translation-seeded and solvated in their OWN box → use the
        # per-window topology. Attach windows reuse the shared bound box.
        win_top = d / "solvated.prmtop"
        if shared:
            if win_top.exists():
                raise RuntimeError(
                    f"[{tag}/{w}] per-window solvated.prmtop present but the "
                    f"config uses a shared topology — re-seed the pull windows"
                )
            n_win = _pdb_atom_count(pdb)
            if n_win != n_ref_atoms:
                raise RuntimeError(
                    f"[{tag}/{w}] system.pdb has {n_win} atoms but "
                    f"{active_top.name} has {n_ref_atoms} (shared topology)"
                )
        window_top = win_top if win_top.exists() else active_top
        build_window_system(
            cfg,
            window_top,
            pdb,
            all_restraints,
            host_restraints,
            guest_restraints,
            static_restraints,
            wall_restraints,
            w,
            out,
            dummy_ref_pdb=dummy_ref,
        )
        n_built += 1
    logger.info(
        f"[{tag}] built {n_built}/{len(window_list)} new system.xml "
        f"(skipped {len(window_list) - n_built} existing)"
    )

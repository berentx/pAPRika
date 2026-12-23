"""
Restraint definitions for the APR workflow. Three groups:

  static — D1-H1, D2-D1-H1, etc. that hold the host orientation in the
           lab frame relative to the dummy atoms.
  host   — per-monomer dihedral restraints that hold host conformation.
  guest  — D1-G1 distance (the pull CV), D2-D1-G1 angle (θ) and, unless
           disabled, the D1-G1-G2 angle (β, guest orientation).

Targets and fractions match the existing apr/ workflow. Force constants
default to apr/init.py values; override with kwargs as needed.
"""

import logging

import numpy as np
import parmed as pmd
from rdkit import Chem

from paprika import restraints

from .config import normalize_beta_target

logger = logging.getLogger("restraints")

# β targets at or above this (degrees) snap to 180° in beta_target: auto.
BETA_SNAP_DEG = 170.0
# Static reference angles closer than this (degrees) to 0° or 180° make the
# dihedrals that share their atoms ill-defined.
NEAR_LINEAR_DEG = 10.0


def _first_target(r, phase="attach") -> float:
    t = r.phase[phase]["targets"][0]
    return float(t.magnitude if hasattr(t, "magnitude") else t)


def setup_static_restraints(
    structure,
    windows,
    H1,
    H2,
    H3,
    D1,
    D2,
    D3,
    G1,
    G2,
    k_host_dist=5.0,
    k_host_angle=250.0,
):
    """6 static restraints anchoring host to the dummy frame.

    k_host_dist: force constant (kcal/mol/Å²) for the D1-H1 distance
    restraint. Increase it to 20+ when the guest's cavity transit drags the
    host (e.g. for ud/dd pull windows with forced cavity exit).
    k_host_angle: force constant (kcal/mol/rad²) for the 2 angle and 3
    dihedral restraints. Targets are measured in `structure`; a warning is
    logged when D2-D1-H1 or D1-H1-H2 is within 10° of linear (the dihedrals
    through those atoms are then ill-defined).
    """
    static = []

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_dist,
        amber_index=False,
    )
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D2, D1, H1],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_angle,
        amber_index=False,
    )
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D3, D2, D1, H1],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_angle,
        amber_index=False,
    )
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1, H2],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_angle,
        amber_index=False,
    )
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D2, D1, H1, H2],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_angle,
        amber_index=False,
    )
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1, H2, H3],
        num_window_list=windows,
        ref_structure=structure,
        force_constant=k_host_angle,
        amber_index=False,
    )
    static.append(r)

    for r, label in ((static[1], "D2-D1-H1"), (static[3], "D1-H1-H2")):
        ang = _first_target(r)
        if min(ang, 180.0 - ang) < NEAR_LINEAR_DEG:
            logger.warning(
                f"static restraint {label} reference angle is {ang:.1f}°, within "
                f"{NEAR_LINEAR_DEG:.0f}° of linear: the dihedrals through these "
                f"atoms are ill-defined (choose other host anchors h1/h2/h3)"
            )

    return static


def host_monomer_atom_names(host_mol):
    """Atom names (from PDB residue info) of the host residue, indexed like
    host_mol; raises if names are missing or not unique (masks are built
    from names, so they must identify atoms unambiguously)."""
    names = []
    for atom in host_mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None:
            raise RuntimeError("host molecule has no PDB atom names")
        names.append(info.GetName().strip())
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise RuntimeError(f"host atom names are not unique: {dup}")
    return names


def setup_host_conformational_restraints(
    structure,
    host_mask,
    monomers,
    host_mol,
    windows,
    attach_fractions,
    release_fractions,
    fc=6.0,
):
    """
    Per-glucopyranose dihedral restraints that hold host conformation.
    Two dihedrals per monomer (O5-C1-O1-C4 and C1-O1-C4-C5 across the
    glycosidic linkage). Masks are built from host atom NAMES
    (`<host_mask>@<name>`), so they do not depend on global atom serials.
    """
    names = host_monomer_atom_names(host_mol)

    def m(idx):
        return f"{host_mask}@{names[idx]}"

    out = []
    n = len(monomers)
    for i in range(n):
        O5 = m(monomers[i][0])
        C1 = m(monomers[i][1])
        O1 = m(monomers[i][2])

        o1 = host_mol.GetAtomWithIdx(monomers[i][2])
        nbrs = [
            nb.GetIdx() for nb in o1.GetNeighbors() if nb.GetIdx() not in monomers[i]
        ]
        if len(nbrs) != 1:
            raise RuntimeError(
                f"monomer {i}: glycosidic O1 ({names[monomers[i][2]]}) has "
                f"{len(nbrs)} neighbours outside its ring (expected 1)"
            )
        nbr = nbrs[0]
        js = [j for j in range(n) if j != i and nbr in monomers[j]]
        if len(js) != 1:
            raise RuntimeError(
                f"monomer {i}: no neighbouring monomer contains atom "
                f"{names[nbr]} bonded to glycosidic O1 {names[monomers[i][2]]}"
            )
        j = js[0]
        C4n = m(monomers[j][5])
        C5n = m(monomers[j][6])

        r = restraints.DAT_restraint()
        r.mask1, r.mask2, r.mask3, r.mask4 = O5, C1, O1, C4n
        r.topology = structure
        r.auto_apr = True
        r.continuous_apr = True
        r.amber_index = False
        r.attach["target"] = 108.7
        r.attach["fraction_list"] = attach_fractions
        r.attach["fc_final"] = fc
        r.pull["target_final"] = 108.7
        r.pull["num_windows"] = windows[1]
        r.release["fc_final"] = fc
        r.release["target"] = 108.7
        r.release["fraction_list"] = release_fractions
        r.initialize()
        out.append(r)

        r = restraints.DAT_restraint()
        r.mask1, r.mask2, r.mask3, r.mask4 = C1, O1, C4n, C5n
        r.topology = structure
        r.auto_apr = True
        r.continuous_apr = True
        r.amber_index = False
        r.attach["target"] = -112.5
        r.attach["fraction_list"] = attach_fractions
        r.attach["fc_final"] = fc
        r.pull["target_final"] = -112.5
        r.pull["num_windows"] = windows[1]
        r.release["fc_final"] = fc
        r.release["target"] = -112.5
        r.release["fraction_list"] = release_fractions
        r.initialize()
        out.append(r)
    return out


def setup_guest_wall_restraints(
    structure, host_mask, G1, windows, attach_fractions, r_wall, k_wall
):
    """Upper-walls (host_COM ↔ G1) distance restraint, attach-only.

    `host_mask` is an AMBER residue mask like ':MOL' that selects all host
    atoms. pAPRika auto-detects multi-atom mask1 → `group1=True`, which
    causes the OpenMM backend to use `CustomCentroidBondForce` with
    geometric-center (all-weights-1) over the host atoms. The CV is
    therefore the distance from the host's geometric center to G1.

    Triggers OpenMM `bias_type = upper_walls` because we set
    `custom_restraint_values["r2"] = 0` (so r2 < r3 = target). Energy:
        U(r) = step(r - r_wall) * k_wall * (r - r_wall)^2
    i.e. zero inside the cavity, harmonic when G1 strays beyond `r_wall`
    from host_COM. Catches lateral escapes that a D1↔G1 distance would
    miss (D1 sits below the cavity, so a small D1↔G1 doesn't guarantee
    G1 is in the cavity).

    The fraction_list is `[1.0] * N_attach` so the wall force is CONSTANT
    across all attach windows — λ does not scale it. Therefore ∂U/∂λ = 0
    in attach and the wall contributes no work to the TI integral.

    Pull/release are initialized with zero force as a safeguard; this
    restraint is meant to be applied only in attach windows (system.py
    filters by phase).
    """
    r = restraints.DAT_restraint()
    r.mask1, r.mask2 = host_mask, G1
    r.topology = structure
    r.auto_apr = False
    r.continuous_apr = False
    r.amber_index = False

    # Attach: constant full force across every window — NOT λ-scaled.
    r.attach["target"] = r_wall
    r.attach["fraction_list"] = [1.0] * len(attach_fractions)
    r.attach["fc_final"] = k_wall

    # Need pull/release initialized so DAT_restraint.initialize() doesn't
    # complain — but we set zero force so they have no effect even if
    # accidentally applied. (system.py filters by phase as the authoritative
    # gate; this is just belt-and-suspenders.)
    r.pull["target_initial"] = r_wall
    r.pull["target_final"] = r_wall
    r.pull["num_windows"] = windows[1]
    r.pull["fc"] = 0.0
    r.release["target"] = r_wall
    r.release["fraction_list"] = [0.0] * len(attach_fractions)
    r.release["fc_final"] = 0.0

    # Triggers upper_walls bias type in get_bias_potential_type():
    # r2 < r3 (since custom override sets r2=0) and rk2 == rk3.
    r.custom_restraint_values["r2"] = 0.0

    r.initialize()
    return [r]


def setup_cosolute_wall_restraints(
    structure, host_mask, cosolute_mask, windows, r_wall, k_wall
):
    """Constant (λ-independent) upper-walls (host_COM ↔ cosolute_COM) distance
    restraint applied across ALL phases (attach, pull, release).

    Keeps a pre-bound co-solute (e.g. cholesterol inside CD1 in a 2:1 APR)
    from migrating out of the host cavity while the 2nd guest is pulled away.
    Because k_wall and r_wall are constant across every window, ∂U/∂λ = 0; as
    long as r_wall exceeds bound fluctuations in both H2G and HG + H, the wall
    contributes zero bias to either endpoint.
    """
    r = restraints.DAT_restraint()
    r.mask1, r.mask2 = host_mask, cosolute_mask
    r.topology = structure
    r.auto_apr = False
    r.continuous_apr = True
    r.amber_index = False

    if windows[0]:
        r.attach["target"] = r_wall
        r.attach["fraction_list"] = [1.0] * int(windows[0])
        r.attach["fc_final"] = k_wall
    if windows[1]:
        r.pull["target_initial"] = r_wall
        r.pull["target_final"] = r_wall
        r.pull["num_windows"] = int(windows[1])
        r.pull["fc"] = k_wall
    if windows[2]:
        r.release["target"] = r_wall
        r.release["fraction_list"] = [1.0] * int(windows[2])
        r.release["fc_final"] = k_wall

    # upper_walls: U(r) = step(r - r_wall) * k_wall * (r - r_wall)^2
    r.custom_restraint_values["r2"] = 0.0

    r.initialize()
    return [r]


def setup_guest_restraints(
    structure,
    D1,
    D2,
    G1,
    G2,
    initial_distance,
    final_distance,
    windows,
    attach_fractions,
    release_fractions,
    k_dist=6.0,
    k_angle=100.0,
    target_list=None,
    k_beta=25.0,
    beta_target="auto",
):
    """
    Guest restraints [r, θ, β]: D1-G1 distance (pull CV), D2-D1-G1 angle
    (θ = 180°, force constant k_angle) and D1-G1-G2 angle (β, k_beta).

    beta_target: "auto" measures β in `structure` (the aligned build pose)
    and uses it, snapping values >= 170° to 180° (so the guest axis does not
    keep crossing the cone cusp); a number is used as the target (degrees);
    None / "none" omits the β restraint and returns [r, θ]. The β target is
    constant across attach, pull and release — never ramped.

    target_list: if given, a list of float (Å) defining exact pull-window
    targets (paprika Method 5). Overrides final_distance for pull target
    generation. The per-window force constants are set uniformly to k_dist
    here; callers can override restraint.phase['pull']['force_constants']
    afterwards for zone-specific k values.
    """
    from openff.units import unit as openff_unit

    out = []

    # Distance — the pull CV
    r = restraints.DAT_restraint()
    r.mask1, r.mask2 = D1, G1
    r.topology = structure
    r.auto_apr = True
    r.continuous_apr = True
    r.amber_index = False
    r.attach["target"] = initial_distance
    r.attach["fraction_list"] = attach_fractions
    r.attach["fc_final"] = k_dist
    r.pull["fc"] = k_dist
    # Initialize with the endpoint; caller overrides targets/force_constants
    # afterwards for adaptive (non-uniform) schedules.
    r.pull["target_final"] = final_distance
    r.pull["num_windows"] = windows[1]
    r.release["target"] = final_distance
    r.release["fraction_list"] = [1.0] * len(release_fractions)
    r.release["fc_final"] = k_dist
    r.initialize()
    # Override pull targets with custom list if provided (after initialize so
    # paprika's check_unit path is bypassed — it can't validate a list).
    if target_list is not None:
        r.phase["pull"]["targets"] = (
            np.array([float(t) for t in target_list]) * openff_unit.angstrom
        )
    out.append(r)

    # Angle 1 — D2-D1-G1 = 180° (locks pull direction)
    r = restraints.DAT_restraint()
    r.mask1, r.mask2, r.mask3 = D2, D1, G1
    r.topology = structure
    r.auto_apr = True
    r.continuous_apr = True
    r.amber_index = False
    r.attach["target"] = 180.0
    r.attach["fraction_list"] = attach_fractions
    r.attach["fc_final"] = k_angle
    r.pull["target_final"] = 180.0
    r.pull["num_windows"] = windows[1]
    r.release["target"] = 180.0
    r.release["fraction_list"] = [1.0] * len(release_fractions)
    r.release["fc_final"] = k_angle
    r.initialize()
    out.append(r)

    # Angle 2 — D1-G1-G2 = β0 (holds guest orientation), optional
    beta0 = resolve_beta_target(structure, D1, G1, G2, beta_target)
    if beta0 is None:
        return out
    r = restraints.DAT_restraint()
    r.mask1, r.mask2, r.mask3 = D1, G1, G2
    r.topology = structure
    r.auto_apr = True
    r.continuous_apr = True
    r.amber_index = False
    r.attach["target"] = beta0
    r.attach["fraction_list"] = attach_fractions
    r.attach["fc_final"] = k_beta
    r.pull["target_final"] = beta0
    r.pull["num_windows"] = windows[1]
    r.release["target"] = beta0
    r.release["fraction_list"] = [1.0] * len(release_fractions)
    r.release["fc_final"] = k_beta
    r.initialize()
    out.append(r)

    return out


def measure_angle(structure, mask1, mask2, mask3) -> float:
    """Angle (degrees) between the single atoms or geometric centroids
    selected by three AMBER masks in `structure`."""
    from parmed.amber.mask import AmberMask

    xyz = []
    for m in (mask1, mask2, mask3):
        idx = list(AmberMask(structure, m).Selected())
        if len(idx) < 1:
            raise RuntimeError(f"mask {m!r} matched 0 atoms (need >= 1)")
        pts = np.array(
            [
                [structure.atoms[i].xx, structure.atoms[i].xy, structure.atoms[i].xz]
                for i in idx
            ],
            dtype=float,
        )
        xyz.append(pts.mean(0))
    u, v = xyz[0] - xyz[1], xyz[2] - xyz[1]
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def resolve_beta_target(structure, D1, G1, G2, beta_target="auto"):
    """β0 (degrees) for the D1-G1-G2 restraint, or None to omit it."""
    value = normalize_beta_target(beta_target)
    if value is None:
        logger.info("β (D1-G1-G2) restraint disabled (beta_target: none)")
        return None
    if value != "auto":
        logger.info(f"β (D1-G1-G2) target {value:.1f}° (from config)")
        return value
    measured = measure_angle(structure, D1, G1, G2)
    beta0 = 180.0 if measured >= BETA_SNAP_DEG else measured
    logger.info(
        f"β (D1-G1-G2) measured {measured:.1f}° in the reference pose → "
        f"target {beta0:.1f}°"
        + (f" (snapped: >= {BETA_SNAP_DEG:.0f}°)" if beta0 != measured else "")
    )
    return beta0


def ref_state_restraints(guest) -> list:
    """Boresch [r, θ, φ, α, β, γ] list for fe_calc.compute_ref_state_work from
    the guest restraints [r, θ] or [r, θ, β]."""
    beta = guest[2] if len(guest) > 2 else None
    return [guest[0], guest[1], None, None, beta, None]


# ── Phase sharing validation ─────────────────────────────────────────────────


def _magnitudes(x):
    if x is None:
        return None
    if hasattr(x, "magnitude"):
        x = x.magnitude
    return np.round(np.asarray(x, dtype=float), 8).tolist()


def changing_restraint_signature(restraint_list, phase: str) -> list:
    """(atom indices, targets, force constants) of every restraint whose
    target or force constant varies across the windows of `phase` — the only
    restraints that contribute to that phase's TI integral."""
    sig = []
    for r in restraint_list:
        ph = r.phase[phase]
        targets, fcs = _magnitudes(ph["targets"]), _magnitudes(ph["force_constants"])
        changing = any(
            v is not None and len(v) > 1 and max(v) - min(v) > 1e-9
            for v in (targets, fcs)
        )
        if changing:
            idx = tuple(
                tuple(int(i) for i in ix) if ix is not None else None
                for ix in (r.index1, r.index2, r.index3, r.index4)
            )
            sig.append((idx, targets, fcs))
    return sig


def check_phase_sharing(cfg, P, tags) -> dict:
    """Validate cfg.share_phases for the active tags and return the
    {phase: {consumer: source}} pairs that will actually be shared (source
    in cfg.tags, consumer in `tags`). Raises RuntimeError if a consumer's
    changing restraints differ from its source's in that phase."""
    from paprika.io import load_restraints

    active: dict = {}
    for phase, mapping in (cfg.share_phases or {}).items():
        for consumer, source in (mapping or {}).items():
            if consumer == source or consumer not in tags or source not in cfg.tags:
                continue
            sigs = []
            for t in (source, consumer):
                T = P.tag(t)
                if not T.guest_restraints_json.exists():
                    raise RuntimeError(
                        f"share_phases.{phase}: {t} has no restraints yet — run "
                        f"init for both {source} and {consumer}"
                    )
                rl = load_restraints(filepath=str(T.guest_restraints_json))
                rl += load_restraints(filepath=str(T.host_restraints_json))
                sigs.append(changing_restraint_signature(rl, phase))
            if sigs[0] != sigs[1]:
                raise RuntimeError(
                    f"share_phases.{phase}: {consumer} cannot reuse {source} — "
                    f"the restraints that change during {phase} differ (atom "
                    f"indices, targets or force constants), e.g. different G1 "
                    f"anchors. Remove this entry from share_phases."
                )
            active.setdefault(phase, {})[consumer] = source
    return active

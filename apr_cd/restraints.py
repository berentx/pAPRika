"""
Restraint definitions for the APR workflow. Three groups:

  static — D1-H1, D2-D1-H1, etc. that hold the host orientation in the
           lab frame relative to the dummy atoms.
  host   — per-monomer dihedral restraints that hold host conformation.
  guest  — D1-G1 distance (the pull CV), D2-D1-G1 angle, D1-G1-G2 angle.

Targets and fractions match the existing apr/ workflow. Force constants
default to apr/init.py values; override with kwargs as needed.
"""
import numpy as np
import parmed as pmd
from rdkit import Chem
from paprika import restraints


def setup_static_restraints(structure, windows, H1, H2, H3, D1, D2, D3, G1, G2,
                             k_host_dist=5.0):
    """6 static restraints anchoring host to the dummy frame.

    k_host_dist: force constant (kcal/mol/Å²) for the D1-H1 distance
    restraint. The angle/dihedral restraints are held at 100 kcal/mol/rad².
    Increase k_host_dist to 20+ when the guest's cavity transit drags the
    host (e.g. for ud/dd pull windows with forced cavity exit).
    """
    static = []

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1], num_window_list=windows,
        ref_structure=structure, force_constant=k_host_dist, amber_index=False)
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D2, D1, H1], num_window_list=windows,
        ref_structure=structure, force_constant=100.0, amber_index=False)
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D3, D2, D1, H1], num_window_list=windows,
        ref_structure=structure, force_constant=100.0, amber_index=False)
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1, H2], num_window_list=windows,
        ref_structure=structure, force_constant=100.0, amber_index=False)
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D2, D1, H1, H2], num_window_list=windows,
        ref_structure=structure, force_constant=100.0, amber_index=False)
    static.append(r)

    r = restraints.static_DAT_restraint(
        restraint_mask_list=[D1, H1, H2, H3], num_window_list=windows,
        ref_structure=structure, force_constant=100.0, amber_index=False)
    static.append(r)

    return static


def setup_host_conformational_restraints(structure, host_mask, monomers, host_mol,
                                          windows, attach_fractions,
                                          release_fractions, fc=6.0,
                                          flat_bottom_width=0.0):
    """
    Per-glucopyranose dihedral restraints that hold host conformation.
    Two dihedrals per monomer (O5-C1-O1-C4 and C1-O1-C4-C5 across the
    glycosidic linkage).

    flat_bottom_width: half-width (degrees) of the flat region.  When > 0,
    the potential is zero inside [target - width, target + width] and
    harmonic outside.  0 (default) gives a pure harmonic (r2 = r3 = target).
    """
    def _apply_flat_bottom(r, target, width):
        if width > 0.0:
            from openff.units import unit as openff_unit
            # paprika's apply_dat_restraint calls to_openmm() on custom r2/r3
            # in the attach phase, which requires an OpenFF Quantity, not a float.
            r.custom_restraint_values['r2'] = (target - width) * openff_unit.degree
            r.custom_restraint_values['r3'] = (target + width) * openff_unit.degree

    out = []
    n = len(monomers)
    for i in range(n):
        O5 = f'{host_mask}@{monomers[i][0]+1}'
        C1 = f'{host_mask}@{monomers[i][1]+1}'
        O1 = f'{host_mask}@{monomers[i][2]+1}'

        o1 = host_mol.GetAtomWithIdx(monomers[i][2])
        nbr = [nb.GetIdx() for nb in o1.GetNeighbors()
               if nb.GetIdx() not in monomers[i]].pop()
        for j in range(n):
            if i == j:
                continue
            if nbr in monomers[j]:
                break
        C4n = f'{host_mask}@{monomers[j][5]+1}'
        C5n = f'{host_mask}@{monomers[j][6]+1}'

        r = restraints.DAT_restraint()
        r.mask1, r.mask2, r.mask3, r.mask4 = O5, C1, O1, C4n
        r.topology = structure
        r.auto_apr = True
        r.continuous_apr = True
        r.amber_index = False
        r.attach['target'] = 108.7
        r.attach['fraction_list'] = attach_fractions
        r.attach['fc_final'] = fc
        r.pull['target_final'] = 108.7
        r.pull['num_windows'] = windows[1]
        r.release['fc_final'] = fc
        r.release['target'] = 108.7
        r.release['fraction_list'] = release_fractions
        r.initialize()
        _apply_flat_bottom(r, 108.7, flat_bottom_width)
        out.append(r)

        r = restraints.DAT_restraint()
        r.mask1, r.mask2, r.mask3, r.mask4 = C1, O1, C4n, C5n
        r.topology = structure
        r.auto_apr = True
        r.continuous_apr = True
        r.amber_index = False
        r.attach['target'] = -112.5
        r.attach['fraction_list'] = attach_fractions
        r.attach['fc_final'] = fc
        r.pull['target_final'] = -112.5
        r.pull['num_windows'] = windows[1]
        r.release['fc_final'] = fc
        r.release['target'] = -112.5
        r.release['fraction_list'] = release_fractions
        r.initialize()
        _apply_flat_bottom(r, -112.5, flat_bottom_width)
        out.append(r)
    return out


def setup_settle_axis_walls(structure, D1, G1, windows, attach_fractions,
                             r_lower, r_upper, k_wall):
    """D1↔G1 axis confinement during free-axis settle stage.

    Two constant (λ-independent) restraints on the D1↔G1 distance:
      lower_walls: harmonic when D1-G1 < r_lower (prevents collapse toward D1)
      upper_walls: harmonic when D1-G1 > r_upper (prevents exit through secondary face)
    """
    out = []
    n_attach = len(attach_fractions)

    # Lower wall — fires when D1-G1 < r_lower
    r = restraints.DAT_restraint()
    r.mask1, r.mask2 = D1, G1
    r.topology = structure
    r.auto_apr = False
    r.continuous_apr = False
    r.amber_index = False
    r.attach['target']        = r_lower
    r.attach['fraction_list'] = [1.0] * n_attach
    r.attach['fc_final']      = k_wall
    r.pull['target_initial']  = r_lower
    r.pull['target_final']    = r_lower
    r.pull['num_windows']     = windows[1]
    r.pull['fc']              = 0.0
    r.release['target']        = r_lower
    r.release['fraction_list'] = [0.0] * n_attach
    r.release['fc_final']      = 0.0
    r.initialize()
    # r2 > r3 → lower_walls: energy fires when CV < r2
    # OpenFF Quantity required — apply_dat_restraint calls to_openmm() on these.
    from openff.units import unit as openff_unit
    r.custom_restraint_values['r2'] = r_lower * openff_unit.angstrom
    r.custom_restraint_values['r3'] = 0.0 * openff_unit.angstrom
    out.append(r)

    # Upper wall — fires when D1-G1 > r_upper
    r = restraints.DAT_restraint()
    r.mask1, r.mask2 = D1, G1
    r.topology = structure
    r.auto_apr = False
    r.continuous_apr = False
    r.amber_index = False
    r.attach['target']        = r_upper
    r.attach['fraction_list'] = [1.0] * n_attach
    r.attach['fc_final']      = k_wall
    r.pull['target_initial']  = r_upper
    r.pull['target_final']    = r_upper
    r.pull['num_windows']     = windows[1]
    r.pull['fc']              = 0.0
    r.release['target']        = r_upper
    r.release['fraction_list'] = [0.0] * n_attach
    r.release['fc_final']      = 0.0
    r.initialize()
    # r2 < r3 → upper_walls: energy fires when CV > r3 (= r_upper from target)
    r.custom_restraint_values['r2'] = 0.0 * openff_unit.angstrom
    out.append(r)

    return out


def setup_guest_wall_restraints(structure, host_mask, G1,
                                 windows, attach_fractions,
                                 r_wall, k_wall):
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
    r.attach['target']        = r_wall
    r.attach['fraction_list'] = [1.0] * len(attach_fractions)
    r.attach['fc_final']      = k_wall

    # Need pull/release initialized so DAT_restraint.initialize() doesn't
    # complain — but we set zero force so they have no effect even if
    # accidentally applied. (system.py filters by phase as the authoritative
    # gate; this is just belt-and-suspenders.)
    r.pull['target_initial'] = r_wall
    r.pull['target_final']   = r_wall
    r.pull['num_windows']    = windows[1]
    r.pull['fc']             = 0.0
    r.release['target']        = r_wall
    r.release['fraction_list'] = [0.0] * len(attach_fractions)
    r.release['fc_final']      = 0.0

    # Triggers upper_walls bias type in get_bias_potential_type():
    # r2 < r3 (since custom override sets r2=0) and rk2 == rk3.
    r.custom_restraint_values['r2'] = 0.0

    r.initialize()
    return [r]


def setup_guest_restraints(structure, D1, D2, G1, G2,
                            initial_distance, final_distance,
                            windows, attach_fractions, release_fractions,
                            k_dist=6.0, k_angle=100.0, target_list=None):
    """
    3 guest restraints: D1-G1 distance (pull CV), D2-D1-G1 angle (180°),
    D1-G1-G2 angle (180°).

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
    r.attach['target']        = initial_distance
    r.attach['fraction_list'] = attach_fractions
    r.attach['fc_final']      = k_dist
    r.pull['fc']              = k_dist
    # Initialize with the endpoint; caller overrides targets/force_constants
    # afterwards for adaptive (non-uniform) schedules.
    r.pull['target_final'] = final_distance
    r.pull['num_windows']  = windows[1]
    r.release['target']        = final_distance
    r.release['fraction_list'] = [1.0] * len(release_fractions)
    r.release['fc_final']      = k_dist
    r.initialize()
    # Override pull targets with custom list if provided (after initialize so
    # paprika's check_unit path is bypassed — it can't validate a list).
    if target_list is not None:
        r.phase['pull']['targets'] = (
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
    r.attach['target']        = 180.0
    r.attach['fraction_list'] = attach_fractions
    r.attach['fc_final']      = k_angle
    r.pull['target_final']    = 180.0
    r.pull['num_windows']     = windows[1]
    r.release['target']        = 180.0
    r.release['fraction_list'] = [1.0] * len(release_fractions)
    r.release['fc_final']      = k_angle
    r.initialize()
    out.append(r)

    # Angle 2 — D1-G1-G2 = 180° (locks guest orientation)
    r = restraints.DAT_restraint()
    r.mask1, r.mask2, r.mask3 = D1, G1, G2
    r.topology = structure
    r.auto_apr = True
    r.continuous_apr = True
    r.amber_index = False
    r.attach['target']        = 180.0
    r.attach['fraction_list'] = attach_fractions
    r.attach['fc_final']      = k_angle
    r.pull['target_final']    = 180.0
    r.pull['num_windows']     = windows[1]
    r.release['target']        = 180.0
    r.release['fraction_list'] = [1.0] * len(release_fractions)
    r.release['fc_final']      = k_angle
    r.initialize()
    out.append(r)

    return out

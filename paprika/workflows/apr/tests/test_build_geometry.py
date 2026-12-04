"""
Verify the 4-tag (uu/ud/du/dd) build geometry on a populated apr_quad system.

Run:
    cd <system_dir>             # e.g. ~/work/.../apr/systems/a-but-p
    pytest /path/to/apr_quad/tests/test_build_geometry.py -v
or
    python /path/to/apr_quad/tests/test_build_geometry.py <system_dir>

Asserts:
  1. Host atom positions are IDENTICAL across all 4 tags (atom-by-atom).
  2. D1↔G1 distance equals |d0_ang| in every tag.
  3. Both 180° angle restraints (D2-D1-G1 and D1-G1-G2) are satisfied at
     the bound state in every tag.
  4. Guest's role-G2 atom sits on opposite z-side of host between the
     d0<0 pair (uu, du) and the d0>0 pair (ud, dd).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import parmed as pmd
import pytest


# Find the system directory (passed as argv or cwd).
def _system_dir() -> Path:
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        return Path(sys.argv[1]).resolve()
    return Path.cwd()


# Test parameter — discovered from config.yml
def _load_config(system_dir: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _config import Config

    cfg = Config.from_yaml(system_dir / "config.yml")
    return {
        "g1": cfg.g1,
        "g2": cfg.g2,
        "d0_ang": cfg.d0_ang,
        "host_resname": cfg.host_resname,
        "guest_resname": cfg.guest_resname,
    }


def _load_tag(system_dir: Path, tag: str) -> pmd.Structure:
    return pmd.load_file(
        str(system_dir / tag / "complex" / "apr.prmtop"),
        str(system_dir / tag / "complex" / "apr.rst7"),
        structure=True,
    )


def _atom_by_name(struct, resname: str, atom_name: str):
    for a in struct.atoms:
        if a.residue.name == resname and a.name == atom_name:
            return a
    raise AssertionError(f"atom {resname}/{atom_name} not found")


def _angle_deg(a, b, c) -> float:
    v1 = np.array([a.xx - b.xx, a.xy - b.xy, a.xz - b.xz])
    v2 = np.array([c.xx - b.xx, c.xy - b.xy, c.xz - b.xz])
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _distance(a, b) -> float:
    return float(np.sqrt((a.xx - b.xx) ** 2 + (a.xy - b.xy) ** 2 + (a.xz - b.xz) ** 2))


# ── Tests ─────────────────────────────────────────────────────────────────────

TAGS = ("uu", "ud", "du", "dd")


@pytest.fixture(scope="module")
def env():
    sd = _system_dir()
    cfg = _load_config(sd)
    structures = {tag: _load_tag(sd, tag) for tag in TAGS}
    return {"system_dir": sd, "cfg": cfg, "structures": structures}


def test_host_atoms_identical_across_tags(env):
    """Every host atom should be at exactly the same lab-frame position
    across all 4 tags. Host MUST NOT move when we change orientation."""
    cfg = env["cfg"]
    structures = env["structures"]

    # Use uu as reference.
    ref = structures["uu"]
    ref_host = [
        (a.name, a.xx, a.xy, a.xz)
        for a in ref.atoms
        if a.residue.name == cfg["host_resname"]
    ]

    failures = []
    for tag in ("ud", "du", "dd"):
        s = structures[tag]
        host = [
            (a.name, a.xx, a.xy, a.xz)
            for a in s.atoms
            if a.residue.name == cfg["host_resname"]
        ]
        assert len(host) == len(
            ref_host
        ), f"{tag}: host atom count {len(host)} ≠ uu {len(ref_host)}"
        for (n_ref, x_ref, y_ref, z_ref), (n, x, y, z) in zip(ref_host, host):
            assert n == n_ref, f"{tag}: atom name mismatch"
            d = np.sqrt((x - x_ref) ** 2 + (y - y_ref) ** 2 + (z - z_ref) ** 2)
            if d > 1e-3:
                failures.append((tag, n, d, (x_ref, y_ref, z_ref), (x, y, z)))

    if failures:
        msg = ["Host atoms moved across tags (top 5 worst):"]
        for tag, name, d, ref_xyz, xyz in sorted(failures, key=lambda f: -f[2])[:5]:
            msg.append(f"  {tag}/{name}: Δ={d:.3f} Å, " f"uu={ref_xyz}, {tag}={xyz}")
        msg.append(f"  ...total {len(failures)} atoms differ from uu by >1 mÅ")
        raise AssertionError("\n".join(msg))


def test_d1_g1_distance(env):
    """D1↔G1 distance should equal |d0_ang| (default 6 Å) in every tag.
    G1 is config.g1 in unflipped tags (uu, ud), config.g2 in flipped (du, dd)."""
    cfg = env["cfg"]
    target = cfg["d0_ang"]
    for tag in TAGS:
        s = env["structures"][tag]
        d1 = _atom_by_name(s, "DM1", "DUM")
        g1_name = cfg["g1"] if tag in ("uu", "ud") else cfg["g2"]
        g1 = _atom_by_name(s, cfg["guest_resname"], g1_name)
        d = _distance(d1, g1)
        assert (
            abs(d - target) < 1e-3
        ), f"{tag}: D1↔G1 distance = {d:.3f} Å, expected {target}"


def test_angle_restraints_satisfied(env):
    """Both 180° angle restraints (D2-D1-G1, D1-G1-G2) should hold at the
    bound state in every tag. If not, the SMD will explode at restraint
    turn-on."""
    cfg = env["cfg"]
    failures = []
    for tag in TAGS:
        s = env["structures"][tag]
        d1 = _atom_by_name(s, "DM1", "DUM")
        d2 = _atom_by_name(s, "DM2", "DUM")
        g1_name = cfg["g1"] if tag in ("uu", "ud") else cfg["g2"]
        g2_name = cfg["g2"] if tag in ("uu", "ud") else cfg["g1"]
        g1 = _atom_by_name(s, cfg["guest_resname"], g1_name)
        g2 = _atom_by_name(s, cfg["guest_resname"], g2_name)
        a1 = _angle_deg(d2, d1, g1)
        a2 = _angle_deg(d1, g1, g2)
        if abs(a1 - 180.0) > 1.0:
            failures.append(f"{tag}: D2-D1-G1 = {a1:.2f}° (need 180°)")
        if abs(a2 - 180.0) > 1.0:
            failures.append(f"{tag}: D1-G1-G2 = {a2:.2f}° (need 180°)")
    if failures:
        raise AssertionError(
            "Angle restraints violated at bound state:\n  " + "\n  ".join(failures)
        )


def test_guest_g2_on_opposite_face_per_d0_sign(env):
    """The role-G2 atom should sit on opposite z-sides of the host between
    d0<0 tags (uu, du) and d0>0 tags (ud, dd). Otherwise the 4-tag scheme
    is collapsing two physical configurations into one."""
    cfg = env["cfg"]
    g2_z = {}
    for tag in TAGS:
        s = env["structures"][tag]
        h_com_z = float(
            np.mean([a.xz for a in s.atoms if a.residue.name == cfg["host_resname"]])
        )
        g2_name = cfg["g2"] if tag in ("uu", "ud") else cfg["g1"]
        g2 = _atom_by_name(s, cfg["guest_resname"], g2_name)
        g2_z[tag] = g2.xz - h_com_z  # G2 z relative to host COM

    # uu/du: G2 should be on +z side of host. ud/dd: -z side.
    failures = []
    for tag in ("uu", "du"):
        if g2_z[tag] <= 0:
            failures.append(
                f"{tag}: G2 is at z={g2_z[tag]:+.3f} (relative "
                f"to host COM) — expected +z (above host)"
            )
    for tag in ("ud", "dd"):
        if g2_z[tag] >= 0:
            failures.append(
                f"{tag}: G2 is at z={g2_z[tag]:+.3f} (relative "
                f"to host COM) — expected -z (below host); ud/dd "
                f"should put guest on opposite face vs uu/du"
            )
    if failures:
        raise AssertionError("Guest G2 on wrong host face:\n  " + "\n  ".join(failures))


def test_cavity_atom_differs_between_flipped_pairs(env):
    """At the bound state, the molecular atom closest to the host COM should
    be:
       config.g1 (default cavity-end label) in {uu, ud}
       config.g2 (default rim-end label)   in {du, dd}

    This is the key "what's the bound pose?" property — flipped tags swap
    which atom is deepest in the cavity. Without this difference, du/dd
    don't represent a physically distinct bound state from uu/ud.
    """
    cfg = env["cfg"]
    failures = []
    for tag in TAGS:
        s = env["structures"][tag]
        host_atoms = [a for a in s.atoms if a.residue.name == cfg["host_resname"]]
        h_com = np.array([[a.xx, a.xy, a.xz] for a in host_atoms]).mean(axis=0)

        a_g1 = _atom_by_name(s, cfg["guest_resname"], cfg["g1"])
        a_g2 = _atom_by_name(s, cfg["guest_resname"], cfg["g2"])
        d_g1 = np.linalg.norm(
            [a_g1.xx - h_com[0], a_g1.xy - h_com[1], a_g1.xz - h_com[2]]
        )
        d_g2 = np.linalg.norm(
            [a_g2.xx - h_com[0], a_g2.xy - h_com[1], a_g2.xz - h_com[2]]
        )

        cavity_atom = cfg["g1"] if d_g1 < d_g2 else cfg["g2"]
        expected = cfg["g1"] if tag in ("uu", "ud") else cfg["g2"]
        if cavity_atom != expected:
            failures.append(
                f"{tag}: atom in cavity is {cavity_atom!r} "
                f"(distance {min(d_g1,d_g2):.2f} Å from host COM); "
                f"expected {expected!r}"
            )
    if failures:
        raise AssertionError("Wrong atom in host cavity:\n  " + "\n  ".join(failures))


# ── CLI usage ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

"""Shared-topology pull-window seeding helpers (no tleap): dummy alignment,
solvent re-imaging, farthest-water trimming, the PBC margin guard and the
seeding-mode marker."""

from __future__ import annotations

import numpy as np
import parmed as pmd
import pytest

from paprika.workflows.apr import build, windows
from paprika.workflows.apr.config import Config
from paprika.workflows.apr.paths import paths

WATER = [("O", 8, 16.0), ("H1", 1, 1.008), ("H2", 1, 1.008)]


def _cfg(**kw):
    kw.setdefault("pull_schedule", None)
    return Config(h1="A", h2="B", h3="C", g1="C1", g2="C2", r0=6.0, r1=8.0, **kw)


def _box_structure(waters, shift=(0.0, 0.0, 0.0), ions=("Na+", "Cl-"), box=30.0):
    """Solute (MOL x2, LIG x2, DM1-3) near the box centre + shift, ions,
    then waters at the given (n, 3) oxygen positions (Å)."""
    s = pmd.Structure()
    xyz = []
    c = np.array([15.0, 15.0, 12.0]) + np.asarray(shift)

    def add(name, z, mass, res, num, p):
        s.add_atom(pmd.Atom(name=name, atomic_number=z, mass=mass), res, num)
        xyz.append(list(p))

    add("A", 6, 12.0, "MOL", 1, c + [2, 0, 0])
    add("B", 6, 12.0, "MOL", 1, c + [-2, 0, 0])
    add("C1", 6, 12.0, "LIG", 2, c + [0, 0, 1.0])
    add("C2", 6, 12.0, "LIG", 2, c + [0, 0, -1.0])
    add("DUM", 0, 207.0, "DM1", 3, c + [0, 0, 7.0])
    add("DUM", 0, 207.0, "DM2", 4, c + [0, 0, 10.0])
    add("DUM", 0, 207.0, "DM3", 5, c + [0, -2.2, 12.2])
    for k, ion in enumerate(ions):
        add(ion, 11, 23.0, ion, 6 + k, c + [6 + 2 * k, 6, 0])
    for i, o in enumerate(waters):
        for name, z, m in WATER:
            off = {"O": 0, "H1": [0.8, 0.6, 0], "H2": [-0.8, 0.6, 0]}[name]
            add(name, z, m, "WAT", 100 + i, np.asarray(o) + off)
    s.coordinates = np.array(xyz)
    s.box = [box, box, box, 90.0, 90.0, 90.0]
    return s


def _waters(n, seed, box=30.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, box, (n, 3))


def test_shared_window_coords_aligns_trims_and_wraps():
    cfg = _cfg()
    ref = _box_structure(_waters(40, 1))
    info = windows.reference_info(ref)
    assert info["n_waters"] == 40 and info["ion_pairs"] == 1
    # window: solute shifted by tleap's centring, 7 extra waters, some outside
    # the primary cell before re-imaging
    shift = np.array([1.3, -0.7, 2.1])
    w_ox = _waters(47, 2)
    win = _box_structure(w_ox - shift, shift=shift)
    xyz, box, n_wat = windows.shared_window_coords(cfg, "uu", info, win)
    assert n_wat == 47 and xyz.shape == (len(ref.atoms), 3)
    np.testing.assert_array_equal(xyz[info["dummy_idx"]], info["dummy_xyz"])
    # solute keeps its geometry relative to the reference dummies
    np.testing.assert_allclose(xyz[:4], ref.coordinates[:4], atol=1e-9)
    ox = xyz[info["n_head_atoms"] :: 3]
    assert len(ox) == 40
    assert np.all(ox >= 0) and np.all(ox < box)
    # the 7 dropped waters are the farthest (minimum image) from the solute
    from scipy.spatial import cKDTree

    allox = np.mod(w_ox, 30.0)
    solute = np.mod(xyz[:4], 30.0)
    d, _ = cKDTree(solute, boxsize=30.0).query(allox, k=1)
    kept, _ = cKDTree(solute, boxsize=30.0).query(np.mod(ox, 30.0), k=1)
    assert kept.max() <= np.sort(d)[39] + 1e-9


def test_shared_window_coords_needs_enough_waters_and_same_ions():
    cfg = _cfg()
    info = windows.reference_info(_box_structure(_waters(40, 1)))
    assert (
        windows.shared_window_coords(cfg, "uu", info, _box_structure(_waters(39, 3)))
        is None
    )
    with pytest.raises(RuntimeError, match="residues differ"):
        windows.shared_window_coords(
            cfg, "uu", info, _box_structure(_waters(45, 3), ions=("Na+", "Na+"))
        )


def test_pull_span_centroids_and_pbc_margin():
    cfg = _cfg()
    s = _box_structure(_waters(5, 1))
    c = build.guest_pull_centroids(cfg, "uu", s)
    # bound + 5 pull targets (6.0 .. 8.0 by 0.5); guest moves away from D1 (-z)
    assert len(c) == 1 + len(cfg.pull_distances())
    np.testing.assert_allclose(np.diff(c[1:, 2]), -0.5)
    assert build.check_pull_pbc_margin(cfg, "uu", s, [30, 30, 30]) > 3.0
    with pytest.raises(RuntimeError, match="PBC|face"):
        build.check_pull_pbc_margin(cfg, "uu", s, [30, 30, 13.0])


def test_wrap_residues_keeps_solute():
    s = _box_structure([[35.0, -1.0, 15.0]])
    before = s.coordinates[:7].copy()
    build.wrap_residues(s, s.box, build.solute_resnames(_cfg()))
    np.testing.assert_array_equal(s.coordinates[:7], before)
    o = s.coordinates[-3]
    assert 0 <= o[0] < 30 and 0 <= o[1] < 30


def test_seeding_mode_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(remd=True)
    T = paths(cfg).tag("uu")
    T.base.mkdir()
    T.pull_done.write_text("done\n")  # legacy sentinel = independent seeding
    assert windows.read_seeding_mode(T) == "independent"
    assert windows.seeding_mode(cfg) == "shared"
    with pytest.raises(RuntimeError, match="seeded with 'independent'"):
        windows.stage_windows(cfg, "uu")
    T.pull_done.write_text('{"seeding": "shared"}\n')
    windows.stage_windows(cfg, "uu")  # matches → skipped
    assert windows.seeding_mode(_cfg(implicit=True, remd=False)) == "independent"

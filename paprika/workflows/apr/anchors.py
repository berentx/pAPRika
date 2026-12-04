"""
Guest anchor atom auto-detection for APR setup.

`detect_guest_anchors(guest_mol2)` picks the (g1, g2) pair from a GAFF-typed
mol2 file.  The result is written into config.yml by the project-layer
`populate()` and can be overridden there.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from rdkit import Chem


def detect_guest_anchors(guest_mol2: Path) -> tuple[str, str]:
    """Pick (g1, g2) anchor atom names from a GAFF mol2 file.

    Scores each heavy atom on four criteria and selects the pair that
    maximises combined_score + 1.5 * heavy-atom graph distance:

      - Non-terminal: +1 per extra heavy-atom neighbor above 1
        (terminal atoms heavy_deg=1 score 0; deg-2 → 1; deg-3 → 2; …)
      - Ring membership: +3
      - Proximity to molecular principal axis (PCA): up to +2
        (on-axis → 2; maximum radial offset → 0)

    Assignment: g2 = heteroatom of the pair (N preferred over O; both
    preferred over C/other); ties broken by atom score (more central /
    branching atom → g2).  g1 = the other atom.
    """
    text = guest_mol2.read_text()

    # Build a clean RDKit-readable copy: replace GAFF atom-type column with
    # the element symbol derived from the atom name (e.g. 'c3' → 'C').
    out, in_atom = [], False
    coords_raw: list[tuple[float, float, float]] = []
    for line in text.splitlines(keepends=True):
        if in_atom and line.startswith('@'):
            in_atom = False
        if in_atom:
            parts = line.rstrip().split()
            if len(parts) >= 6:
                aid, name, x, y, z = parts[:5]
                tail = parts[6:]
                element = re.sub(r'\d+', '', name) or 'X'
                coords_raw.append((float(x), float(y), float(z)))
                line = (f'{int(aid):>7} {name:<8} '
                        f'{float(x):>10.4f} {float(y):>10.4f} {float(z):>10.4f} '
                        f'{element:<10}'
                        + (' ' + ' '.join(tail) if tail else '') + '\n')
        out.append(line)
        if line.startswith('@<TRIPOS>ATOM'):
            in_atom = True

    mol = Chem.MolFromMol2Block(''.join(out), removeHs=False, sanitize=False)
    if mol is None:
        raise RuntimeError(f'rdkit failed to parse {guest_mol2}')

    names: list[str] = []
    in_atom = False
    for line in text.splitlines():
        if line.startswith('@'):
            in_atom = line.startswith('@<TRIPOS>ATOM')
            continue
        if in_atom:
            parts = line.split()
            if len(parts) >= 2:
                names.append(parts[1])

    coords = np.array(coords_raw)

    heavy_idxs = [i for i in range(mol.GetNumAtoms())
                  if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    if len(heavy_idxs) < 2:
        raise RuntimeError(f'fewer than 2 heavy atoms in {guest_mol2}')

    # Principal axis of heavy atoms (largest SVD component)
    heavy_pos = coords[heavy_idxs]
    centroid = heavy_pos.mean(axis=0)
    _, _, Vt = np.linalg.svd(heavy_pos - centroid, full_matrices=False)
    axis = Vt[0]

    centered = heavy_pos - centroid
    proj = (centered @ axis)[:, None] * axis
    radial = np.linalg.norm(centered - proj, axis=1)
    max_radial = float(radial.max()) if radial.max() > 0 else 1.0

    def atom_score(idx: int) -> float:
        atom = mol.GetAtomWithIdx(idx)
        heavy_deg = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1)
        s = float(max(0, heavy_deg - 1))       # non-terminal bonus
        if atom.IsInRing():
            s += 3.0                            # ring bonus
        pos = coords[idx] - centroid
        r = float(np.linalg.norm(pos - np.dot(pos, axis) * axis))
        s += (1.0 - r / max_radial) * 2.0      # axis-proximity bonus
        return s

    scores = {i: atom_score(i) for i in heavy_idxs}

    # All-pairs BFS distances (heavy-atom graph only)
    heavy_set = set(heavy_idxs)
    pair_dist: dict[tuple[int, int], int] = {}
    for src in heavy_idxs:
        visited: dict[int, int] = {src: 0}
        frontier = [src]
        while frontier:
            nf = []
            for a in frontier:
                for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                    ni = nb.GetIdx()
                    if ni not in visited and ni in heavy_set:
                        visited[ni] = visited[a] + 1
                        nf.append(ni)
            frontier = nf
        for dst, d in visited.items():
            pair_dist[(src, dst)] = d

    # Best pair: maximise atom_score_i + atom_score_j + 1.5 * graph_distance
    best_score = -float('inf')
    best_pair = (heavy_idxs[0], heavy_idxs[1])
    for i, ia in enumerate(heavy_idxs):
        for ib in heavy_idxs[i + 1:]:
            ps = scores[ia] + scores[ib] + 1.5 * pair_dist.get((ia, ib), 0)
            if ps > best_score:
                best_score = ps
                best_pair = (ia, ib)

    # Assign g2 = polar head (N > O > other); ties broken by atom score
    ia, ib = best_pair

    def hetero_rank(idx: int) -> int:
        return {7: 2, 8: 1}.get(mol.GetAtomWithIdx(idx).GetAtomicNum(), 0)

    ra, rb = hetero_rank(ia), hetero_rank(ib)
    if ra != rb:
        g2_idx, g1_idx = (ia, ib) if ra > rb else (ib, ia)
    else:
        g2_idx, g1_idx = (ia, ib) if scores[ia] >= scores[ib] else (ib, ia)

    return names[g1_idx], names[g2_idx]

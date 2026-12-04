"""
Per-restraint-group breakdown of attach work for apr_cd runs.

For each (tag, attach window):
  • decode per-frame measured restraint coords from APR_simulation_data.json
  • compute U_i(frame) = (1/2) * λ * k_final * (measured - target)^2  per restraint
  • group restraints into {host_conf, guest_dist, guest_angle}
  • report mean<U_group>_frames per window  →  this is the dU/dλ contribution

Run: python breakdown_attach.py <project_root>
where project_root contains <tag>/windows/{APR_simulation_data,host_restraints,guest_restraints}.json

Writes a CSV + prints a comparison table.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paprika.io import load_restraints

TAGS = ["uu", "ud", "du", "dd"]

# attach fractions (% of full force) — must match config.yml
ATTACH_PCT = [
    0.00,
    0.40,
    0.80,
    1.60,
    2.40,
    4.00,
    5.50,
    8.65,
    11.80,
    18.10,
    24.40,
    37.00,
    49.60,
    74.80,
    100.00,
]


def _decode(q):
    """Decode an openff-units Quantity dict to a numpy array."""
    return np.frombuffer(
        base64.standard_b64decode(q["value"]["__ndarray__"]), dtype=np.float64
    )


def _classify(r):
    """Return ('host_conf' | 'guest_dist' | 'guest_angle', deg_or_ang_units)."""
    # mask4 set → dihedral; mask3 set & no mask4 → angle; only mask1,mask2 → distance
    if r.mask4 is not None:
        return "host_conf"
    if r.mask3 is not None:
        return "guest_angle"
    return "guest_dist"


def _wrap_deg(x, target):
    """Periodic deviation in degrees, in (-180, 180]."""
    return (x - target + 180.0) % 360.0 - 180.0


def _kT(r):
    """Final force constant in kcal/mol/(unit²). pAPRika stores radians for
    angles/dihedrals but we work in degrees here, so convert to per-degree."""
    fc_q = r.attach["fc_final"]
    # Strip units — pAPRika may store as Pint Quantity. Magnitude is in
    # kcal/mol/Å² for distance, kcal/mol/rad² for angles/dihedrals.
    fc = float(fc_q.magnitude) if hasattr(fc_q, "magnitude") else float(fc_q)
    if r.mask3 is None:
        return fc, "A"
    return fc * (np.pi / 180.0) ** 2, "deg"


def analyze_tag(tag_dir: Path):
    sim = json.loads((tag_dir / "windows" / "APR_simulation_data.json").read_text())
    # IMPORTANT: order must match analysis.py — guest first, then host.
    # apr_cd/analysis.py:128: all_restraints = guest + host
    rs = load_restraints(
        filepath=str(tag_dir / "windows" / "guest_restraints.json")
    ) + load_restraints(filepath=str(tag_dir / "windows" / "host_restraints.json"))
    sd_attach = sim["simulation_data"]["attach"]
    n_win = len(sd_attach)

    rows = []
    for w in range(n_win):
        pct = ATTACH_PCT[w]
        lam = pct / 100.0
        per_group = {"host_conf": [], "guest_dist": [], "guest_angle": []}
        per_group_dev = {k: [] for k in per_group}
        for ri, r in enumerate(rs):
            arr = _decode(sd_attach[w][ri])
            tgt_q = r.attach["target"]
            tgt = (
                float(tgt_q.magnitude) if hasattr(tgt_q, "magnitude") else float(tgt_q)
            )
            grp = _classify(r)
            if grp == "guest_dist":
                dev = arr - tgt  # both in Å
            else:
                # simulation_data stores angles/dihedrals in RADIANS;
                # restraint targets are in DEGREES. Convert measured → deg.
                arr_deg = np.degrees(arr)
                dev = _wrap_deg(arr_deg, tgt)
            k_per_unit, unit = _kT(r)
            U = 0.5 * lam * k_per_unit * (dev**2)  # kcal/mol per frame
            per_group[grp].append(U.mean())
            per_group_dev[grp].append(np.sqrt((dev**2).mean()))
        rows.append(
            {
                "window": w,
                "pct": pct,
                "lambda": lam,
                **{f"U_{g}": sum(per_group[g]) for g in per_group},
                **{
                    f"rmsd_{g}": np.mean(per_group_dev[g]) if per_group_dev[g] else 0.0
                    for g in per_group_dev
                },
            }
        )
    return rows


def main():
    if len(sys.argv) < 2:
        print("usage: breakdown_attach.py <project_root>")
        sys.exit(2)
    root = Path(sys.argv[1]).resolve()
    print(f"project_root: {root}\n")

    all_rows = {}
    for tag in TAGS:
        td = root / tag
        if not (td / "windows" / "APR_simulation_data.json").exists():
            print(f"[{tag}] missing APR_simulation_data.json — skip")
            continue
        all_rows[tag] = analyze_tag(td)

    # Print table: per-group U at full λ (window 14 = 100%) — what you'd "feel"
    # at the end of attach, for each tag.
    print(
        "=== Mean restraint potential per group (kcal/mol) — λ-scaled, "
        "averaged over production frames ===\n"
    )
    print(
        f'{"win":>3} {"%":>6} {"λ":>6}   '
        + "  ".join(f"{tag:>32s}" for tag in all_rows)
    )
    print(
        " " * 19
        + "  ".join(
            "   ".join(f"{g:>10s}" for g in ["host_conf", "guest_d", "guest_ang"])
            for _ in all_rows
        )
    )
    n_win = len(next(iter(all_rows.values())))
    for w in range(n_win):
        cells = []
        for tag, rows in all_rows.items():
            r = rows[w]
            cells.append(
                f'{r["U_host_conf"]:>10.3f}   '
                f'{r["U_guest_dist"]:>10.3f}   '
                f'{r["U_guest_angle"]:>10.3f}'
            )
        rr = next(iter(all_rows.values()))[w]
        print(f'{w:>3} {rr["pct"]:>6.2f} {rr["lambda"]:>6.3f}   ' + "  ".join(cells))

    # RMSDs at full-force window (last index) — sanity check what's far from target
    print(
        "\n=== RMSD of (measured − target) at the last completed window "
        f"(w={n_win-1}, {ATTACH_PCT[n_win-1]:.1f}%) ===\n"
    )
    print(
        f'{"tag":>4}  {"host_conf (deg)":>17}  {"guest_dist (Å)":>16}  {"guest_angle (deg)":>19}'
    )
    for tag, rows in all_rows.items():
        r = rows[-1]
        print(
            f'{tag:>4}  {r["rmsd_host_conf"]:>17.2f}  '
            f'{r["rmsd_guest_dist"]:>16.3f}  {r["rmsd_guest_angle"]:>19.2f}'
        )

    # TI integral per group: ΔG_group = ∫_0^1 <U_full,group>(λ) dλ
    # where U_full,group(λ) is the un-λ-scaled restraint potential at that
    # window. We have U_w = λ_w · U_full,w → integrand at window w is U_w/λ_w.
    # First window (λ=0): we set U_full = 0 (limit value when restraints off);
    # this slightly underestimates but matches the analysis convention.
    print(
        "\n=== TI integral per group (kcal/mol): ΔG_group ≈ "
        "trapezoidal ∫₀¹ <U_full,group>(λ) dλ ===\n"
    )
    print(
        f'{"tag":>4}  {"ΔG host_conf":>14}  {"ΔG guest_dist":>14}  '
        f'{"ΔG guest_ang":>14}  {"sum":>10}'
    )
    for tag, rows in all_rows.items():
        dGs = {"host_conf": 0.0, "guest_dist": 0.0, "guest_angle": 0.0}
        for g in dGs:
            # piecewise trapezoidal in λ
            lams = [r["lambda"] for r in rows]
            ys = [
                (0.0 if r["lambda"] == 0 else r[f"U_{g}"] / r["lambda"]) for r in rows
            ]
            for i in range(len(rows) - 1):
                dGs[g] += 0.5 * (ys[i] + ys[i + 1]) * (lams[i + 1] - lams[i])
        s = sum(dGs.values())
        print(
            f'{tag:>4}  {dGs["host_conf"]:>14.2f}  {dGs["guest_dist"]:>14.2f}  '
            f'{dGs["guest_angle"]:>14.2f}  {s:>10.2f}'
        )

    # CSV output
    out_csv = root / "attach_breakdown.csv"
    with open(out_csv, "w") as f:
        f.write(
            "tag,window,pct,lambda,U_host_conf,U_guest_dist,U_guest_angle,"
            "rmsd_host_conf,rmsd_guest_dist,rmsd_guest_angle\n"
        )
        for tag, rows in all_rows.items():
            for r in rows:
                f.write(
                    f'{tag},{r["window"]},{r["pct"]},{r["lambda"]:.4f},'
                    f'{r["U_host_conf"]:.4f},{r["U_guest_dist"]:.4f},'
                    f'{r["U_guest_angle"]:.4f},{r["rmsd_host_conf"]:.3f},'
                    f'{r["rmsd_guest_dist"]:.4f},{r["rmsd_guest_angle"]:.3f}\n'
                )
    print(f"\nwritten: {out_csv}")


if __name__ == "__main__":
    main()

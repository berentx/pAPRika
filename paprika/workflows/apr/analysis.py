"""
Per-tag ΔG via paprika TI + orientation-averaged ΔG, with per-window
diagnostics (PMF, ROI, convergence-vs-fraction).

Per-tag pipeline (mirrors apr/analysis.py):
  - load guest + host restraints
  - fe_calc.collect_data() over windows/<w>/production*.dcd
  - TI with block analysis + bootstrap (1000 cycles) + ROI
  - sum attach + pull + release + ref_state_work → ΔG_bind ± SEM

Outputs per tag:
  <tag>/windows/APR_simulation_data.json   — paprika cache
  <tag>/windows/APR_results.json           — paprika full results
  <tag>/breakdown.json                     — per-window dg, sem, ROI
  <tag>/per_window.png                     — bar chart of per-window dg + sem
  <tag>/convergence.png                    — ΔG vs trajectory fraction
  <tag>/roi.png                            — per-window ROI bar chart

Top-level (≥2 tags):
  analysis.json                            — per-tag + orientation-averaged ΔG
  analysis_summary.txt                     — human-readable summary
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from paprika import analysis as apr_analysis
from paprika.io import load_restraints

from ..common.openmm_run import dcd_frame_count
from . import rest2
from .config import Config
from .paths import paths
from .restraints import check_phase_sharing, ref_state_restraints

logger = logging.getLogger("analysis")

KB = 0.0019872041  # kcal/(mol·K)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _strip_units(x):
    """Return .magnitude if x is a Quantity, else x. Works on scalars + arrays."""
    if hasattr(x, "magnitude"):
        return x.magnitude
    return x


def _varies(values) -> bool:
    return values is not None and len(values) > 1 and max(values) - min(values) > 1e-12


def _phase_lambdas(restraints, phase: str) -> list[float]:
    """Per-window λ values for a phase.

    attach/release: λ = force constant / its maximum, taken from the first
                    restraint whose force constant changes in this phase
                    (i.e. the fraction of the full force applied).
    pull:           the pull-target distance (Å) of the first restraint whose
                    target changes.
    """
    key = "targets" if phase == "pull" else "force_constants"
    for r in restraints:
        vals = r.phase.get(phase, {}).get(key, None)
        if vals is None or len(vals) == 0:
            continue
        vals = [float(_strip_units(v)) for v in vals]
        if not _varies(vals):
            continue
        if phase == "pull":
            return vals
        top = max(abs(v) for v in vals)
        norm = [v / top for v in vals]
        # Core paprika/analysis.py sorts attach/release windows by ascending
        # force_constants (0 -> 1) when constructing fe_matrix/sem_matrix.
        return sorted(norm) if phase == "release" else norm
    raise RuntimeError(f"no restraint changes its {key} in phase={phase}")


def _phase_breakdown(results_phase_method, lambdas: list[float]) -> dict:
    """Per-window decomposition for one phase.

    Returns dict with arrays:
        lambdas        — per-window λ value (length n)
        dlambda        — per-window spacing for Slochower-style w (length n)
        dg_per_window  — trapezoidal ΔG contribution from window k→k+1 (length n-1)
        sem_per_window — SEM of that trapezoidal segment (length n-1)
        roi            — paprika's region-of-influence per window (length n)
    """
    fe_matrix = np.asarray(_strip_units(results_phase_method["fe_matrix"]))
    sem_matrix = np.asarray(_strip_units(results_phase_method["sem_matrix"]))
    n = fe_matrix.shape[0]

    # Per-segment values from the diagonal TI matrix
    dg_per_segment = np.array([fe_matrix[k, k + 1] for k in range(n - 1)])
    sem_per_segment = np.array([sem_matrix[k, k + 1] for k in range(n - 1)])

    # Per-window spacing for Slochower's w_i = σ_i × Δλ_i
    L = np.asarray(lambdas, dtype=float)
    dlambda = np.empty(n)
    dlambda[0] = abs(L[1] - L[0]) / 2.0
    dlambda[-1] = abs(L[-1] - L[-2]) / 2.0
    if n > 2:
        dlambda[1:-1] = np.abs(L[2:] - L[:-2]) / 2.0

    roi_arr = results_phase_method.get("roi", None)
    roi = np.asarray(_strip_units(roi_arr)).tolist() if roi_arr is not None else None

    return {
        "n_windows": n,
        "lambdas": L.tolist(),
        "dlambda": dlambda.tolist(),
        "dg_per_window": dg_per_segment.tolist(),
        "sem_per_window": sem_per_segment.tolist(),
        "roi": roi,
    }


def _convergence_curve(results_phase_method) -> dict:
    """ΔG and SEM as a function of trajectory fraction (0.1..1.0)."""
    out = {"fractions": [], "fe": [], "sem": []}
    frac_fe = results_phase_method.get("fraction_fe", {}) or {}
    frac_sem = results_phase_method.get("fraction_sem", {}) or {}
    for f in sorted(frac_fe.keys()):
        out["fractions"].append(float(f))
        out["fe"].append(float(_strip_units(frac_fe[f])))
        out["sem"].append(float(_strip_units(frac_sem[f])))
    return out


# ── Per-tag computation ──────────────────────────────────────────────────────


def _cache_is_stale(cache, T, tag: str) -> bool:
    """True if any window's trajectory is newer than the cached collection.

    `APR_simulation_data.json` is preferred over re-reading trajectories whenever
    it exists, which silently defeats a rerun: re-running a window replaces its
    `production.dcd`, but the stale cache still holds the *old* samples, so the
    reported ΔG keeps coming from the trajectory that was replaced. That is how
    six re-run jammed windows failed to reach any reported number. Compare
    mtimes and re-collect if the cache has been overtaken.
    """
    try:
        cache_mtime = cache.stat().st_mtime
    except OSError:
        return True
    newest, newest_window = 0.0, None
    for dcd in T.windows_dir.glob("*/production.dcd"):
        m = dcd.stat().st_mtime
        if m > newest:
            newest, newest_window = m, dcd.parent.name
    # 1 s slack: the cache is written right after the last trajectory it read.
    if newest > cache_mtime + 1.0:
        logger.warning(
            f"[{tag}] simulation-data cache is stale — {newest_window}/"
            f"production.dcd is newer than {cache.name}; re-collecting from "
            f"trajectories instead of reusing it"
        )
        return True
    return False


def _shared_phases_for(cfg: Config, tag: str) -> dict[str, str]:
    """Return {phase: source_tag} for phases this tag consumes from another.
    Only returns entries where the source tag is actually active in cfg.tags."""
    out: dict[str, str] = {}
    for phase, mapping in (getattr(cfg, "share_phases", None) or {}).items():
        if tag in mapping and mapping[tag] != tag:
            source = mapping[tag]
            if source in cfg.tags:
                out[phase] = source
    return out


def _collect_with_sharing(
    cfg: Config, fe, T_consumer, shared_for_tag: dict[str, str]
) -> None:
    """Populate fe.simulation_data by collecting own data for non-shared
    phases and injecting source's data for shared phases.

    Steps:
      1. Identify changing restraints + window orders from own restraints.
      2. Temporarily zero out shared phases' orders so read_trajectories
         skips those windows entirely (no error if their production.dcd is
         missing — they were never run).
      3. read_trajectories → fills simulation_data for OWN phases only.
      4. Restore orders.
      5. For each shared phase, load source tag's APR_simulation_data.json
         and inject its `simulation_data[phase]` into ours.
      6. Save the merged result to T_consumer's cache for transparency.
    """
    from paprika.io import PaprikaDecoder

    fe.changing_restraints = fe.identify_changing_restraints()
    fe.orders = fe.determine_window_order()

    saved_orders = {p: fe.orders[p].copy() for p in shared_for_tag}
    for phase in shared_for_tag:
        fe.orders[phase] = np.empty(0, dtype=fe.orders[phase].dtype)

    fe.simulation_data = fe.read_trajectories()

    for phase, orig in saved_orders.items():
        fe.orders[phase] = orig

    P = paths(cfg)
    for phase, src_tag in shared_for_tag.items():
        src_cache = P.tag(src_tag).windows_dir / "APR_simulation_data.json"
        if not src_cache.exists():
            raise RuntimeError(
                f"[{T_consumer.base.name}] {phase} sharing requires source "
                f"cache {src_cache} — run analysis on source tag {src_tag!r} "
                f"first (or include it in --tag)."
            )
        with open(src_cache) as f:
            src = json.loads(f.read(), cls=PaprikaDecoder)
        fe.simulation_data[phase] = src["simulation_data"][phase]

    # NOTE: pAPRika's save_data(overwrite=True) is inverted — it RAISES
    # FileExistsError when overwrite=True AND the file exists. So to actually
    # overwrite, we delete first and pass overwrite=False.
    merged_path = T_consumer.windows_dir / "APR_simulation_data.json"
    if merged_path.exists():
        merged_path.unlink()
    fe.save_data(str(merged_path), overwrite=False)


def _compute_per_tag(cfg: Config, tag: str, method: str = "ti-block") -> dict:
    """Run paprika fe_calc + extract per-window breakdown."""
    P = paths(cfg)
    T = P.tag(tag)
    if not T.guest_restraints_json.exists():
        raise RuntimeError(f"[{tag}] guest_restraints.json missing — run init")

    guest = load_restraints(filepath=str(T.guest_restraints_json))
    host = load_restraints(filepath=str(T.host_restraints_json))
    all_restraints = guest + host

    fe = apr_analysis.fe_calc()
    # paprika defaults to 298.15 K, which silently disagreed with the temperature
    # the windows were actually simulated at. The setter also updates β = 1/kT, so
    # this fixes both the MBAR/TI estimators and `compute_ref_state_work` — and it
    # brings them in line with the Boltzmann orientation-averaging further down,
    # which already used cfg.temperature_K. Effect at 300 vs 298.15 K is ~0.035
    # kcal/mol on the reference term and ~0.6% on β (~0.1 kcal/mol overall), so
    # numbers computed before this change are shifted by about that much.
    fe.temperature = float(cfg.temperature_K)
    fe.topology = "system.pdb"
    fe.trajectory = "production*.dcd"
    fe.path = str(T.windows_dir)
    fe.restraint_list = all_restraints

    cache = T.windows_dir / "APR_simulation_data.json"
    shared_for_tag = _shared_phases_for(cfg, tag)

    if shared_for_tag:
        # Some phases come from another tag; collect own + inject source.
        # Always rebuilds the merged cache to stay in sync with config.
        _collect_with_sharing(cfg, fe, T, shared_for_tag)
    elif cache.exists() and not _cache_is_stale(cache, T, tag):
        fe.collect_data_from_json(str(cache))
    else:
        fe.collect_data()
        fe.save_data(str(cache))

    fe.fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    fe.methods = [method]
    fe.ti_matrix = "diagonal"
    fe.boot_cycles = 1000
    fe.compute_roi = True
    fe.compute_free_energy(seed=int(cfg.analysis_seed))
    # Reference-state work (release-side correction): r, θ and (unless
    # beta_target: none) β, with None for the unrestrained Boresch DOFs.
    fe.compute_ref_state_work(ref_state_restraints(guest))
    fe.save_results(str(T.windows_dir / "APR_results.json"))

    res = fe.results

    # paprika returns {} for a phase with no changing restraints; treat as 0.
    def _phase(sign, phase):
        d = res[phase].get(method, {})
        return sign * d.get("fe", 0.0), d.get("sem", 0.0)

    fe_a, sem_a = _phase(-1, "attach")
    fe_p, sem_p = _phase(-1, "pull")
    fe_r, sem_r = _phase(+1, "release")
    fe_ref = -1 * res["ref_state_work"]

    # REST2: work of changing the guest scaling along the ladder (pull, or
    # attach + pull with rest2_ramp_phase: attach), W_rest2 = ∫<dU/ds> ds
    # (bound → unbound, like the pull restraint work), reported with the
    # same binding-cycle sign as fe_pull: fe_rest2 = -W_rest2. With the attach
    # ramp the attach TI above is at each window's own s (path in (λ, s)),
    # and the s-leg of that path is in W_rest2, so the sum stays exact.
    rest2_res = _rest2_for_tag(cfg, T, guest, tag)
    fe_x = sem_x = 0.0
    if rest2_res is not None:
        fe_x, sem_x = -rest2_res["W"], rest2_res["sem"]

    fe_bind = float(_strip_units(fe_a + fe_p + fe_r + fe_ref) + fe_x)
    sem_bind = float(
        np.sqrt(
            _strip_units(sem_a) ** 2
            + _strip_units(sem_p) ** 2
            + _strip_units(sem_r) ** 2
            + sem_x**2
        )
    )

    breakdown = {}
    convergence = {}
    for phase in ("attach", "pull", "release"):
        try:
            lambdas = _phase_lambdas(all_restraints, phase)
            breakdown[phase] = _phase_breakdown(res[phase][method], lambdas)
            convergence[phase] = _convergence_curve(res[phase][method])
        except Exception as e:
            logger.warning(f"[{tag}] {phase}: breakdown/convergence skipped: {e}")

    out = {
        "fe_bind": fe_bind,
        "sem": sem_bind,
        "fe_attach": float(_strip_units(fe_a)),
        "sem_attach": float(_strip_units(sem_a)),
        "fe_pull": float(_strip_units(fe_p)),
        "sem_pull": float(_strip_units(sem_p)),
        "fe_release": float(_strip_units(fe_r)),
        "sem_release": float(_strip_units(sem_r)),
        "fe_ref": float(_strip_units(fe_ref)),
        "breakdown": breakdown,
        "convergence": convergence,
    }
    if rest2_res is not None:
        out["fe_rest2"] = float(fe_x)
        out["sem_rest2"] = float(sem_x)
        breakdown["rest2"] = rest2_res
    return out


def _rest2_for_tag(cfg: Config, T, guest, tag: str) -> dict | None:
    """W_rest2 for a tag from the pull windows' rest2.json / rest2_duds.dat
    (the on-disk record, not the config), or None if the tag has no REST2
    windows. Raises if REST2 windows lack dU/ds data, or if the config asks
    for rest2 but the windows were built without it."""
    from paprika.restraints.restraints import create_window_list

    wl = create_window_list(guest)
    pull = [w for w in wl if w.startswith("p")]
    attach = [w for w in wl if w.startswith("a")]
    has = [rest2.read_meta(T.windows_dir / w) is not None for w in pull]
    if not any(has):
        if cfg.rest2:
            raise RuntimeError(
                f"[{tag}] config has rest2: true but no pull window has "
                f"{rest2.META} — the windows were built without REST2"
            )
        return None
    if not all(has):
        missing = [w for w, h in zip(pull, has) if not h]
        raise RuntimeError(f"[{tag}] REST2 metadata missing for {missing}")
    # rest2_ramp_phase: attach — the attach windows of the ladder are scaled
    # too (a000 at s = 1 ... p000 at s_min). The on-disk record decides:
    # either every attach window has rest2.json or none has.
    has_a = [rest2.read_meta(T.windows_dir / w) is not None for w in attach]
    if any(has_a) and not all(has_a):
        missing = [w for w, h in zip(attach, has_a) if not h]
        raise RuntimeError(f"[{tag}] REST2 metadata missing for attach {missing}")
    if cfg.rest2_attach_ramp() and attach and not any(has_a):
        raise RuntimeError(
            f"[{tag}] config has rest2_ramp_phase: attach but the attach windows "
            f"have no {rest2.META} — they were built without REST2"
        )
    ladder = (attach if any(has_a) else []) + pull
    res = rest2.rest2_work(
        T.windows_dir,
        ladder,
        frames=lambda d: dcd_frame_count(d / "production.dcd"),
    )
    if res["s"][0] != 1.0 or res["s"][-1] != 1.0:
        raise RuntimeError(
            f"[{tag}] REST2 path not closed: s = {res['s'][0]} at "
            f"{ladder[0]} and {res['s'][-1]} at {ladder[-1]} (both must be 1)"
        )
    if any(has_a):
        n_a = len(attach)
        w = np.array(res["weights"])
        g = np.array(res["mean_duds"])
        # Split of W at p000 (the trapezoid intervals a000..p000 vs p000..end).
        s_arr = np.array(res["s"])
        ds = np.diff(s_arr)
        seg = ds * (g[:-1] + g[1:]) / 2.0
        res["W_attach"] = float(np.sum(seg[:n_a]))
        res["W_pull"] = float(np.sum(seg[n_a:]))
        assert abs(res["W_attach"] + res["W_pull"] - float(np.dot(w, g))) < 1e-9
    logger.info(
        f"[{tag}] REST2: W_rest2 = {res['W']:+.3f} ± {res['sem']:.3f} kcal/mol "
        f"over {len(ladder)} windows ({len(ladder) - len(pull)} attach + "
        f"{len(pull)} pull, s = {min(res['s']):.3f}..1)"
        + (
            f"; attach part {res['W_attach']:+.3f}, pull part {res['W_pull']:+.3f}"
            if "W_attach" in res
            else ""
        )
    )
    return res


# ── Plotting ─────────────────────────────────────────────────────────────────


def _save_plots(tag: str, data: dict, outdir: Path) -> None:
    """PMF + per-window SEM, convergence-vs-fraction, ROI bars."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(f"[{tag}] matplotlib not installed — skipping plots")
        return

    breakdown = data["breakdown"]
    convergence = data["convergence"]
    phases = [p for p in ("attach", "pull", "release") if p in breakdown]
    if not phases:
        logger.warning(f"[{tag}] no per-phase breakdown — skipping plots")
        return

    # PMF + per-window SEM (one row per phase)
    fig, axes = plt.subplots(
        1, len(phases), figsize=(5 * len(phases), 4), squeeze=False
    )
    for ax, phase in zip(axes[0], phases):
        bd = breakdown[phase]
        L = np.asarray(bd["lambdas"])
        dg = np.asarray(bd["dg_per_window"])
        sem = np.asarray(bd["sem_per_window"])
        # Cumulative ΔG (PMF along the path)
        pmf = np.concatenate([[0.0], np.cumsum(dg)])
        cumulative_var = np.concatenate([[0.0], np.cumsum(sem**2)])
        ax.errorbar(L, pmf, yerr=np.sqrt(cumulative_var), fmt=".-", capsize=2)
        ax.set_title(f"{phase} PMF")
        ax.set_xlabel("λ" if phase != "pull" else "D1↔G1 distance (Å)")
        ax.set_ylabel("cumulative ΔG (kcal/mol)")
        if phase == "release":
            ax.invert_xaxis()
    fig.suptitle(f"{tag}: PMFs ± cumulative SEM")
    fig.tight_layout()
    fig.savefig(outdir / "pmf.png", dpi=120)
    plt.close(fig)

    # Convergence: ΔG vs trajectory fraction
    fig, ax = plt.subplots(figsize=(7, 5))
    for phase in phases:
        c = convergence.get(phase, {})
        if not c.get("fractions"):
            continue
        fractions = np.asarray(c["fractions"])
        fes = np.asarray(c["fe"])
        sems = np.asarray(c["sem"])
        # paprika reports fe with the sign convention of "work along the
        # forward path"; flip so all phases plot as the binding contribution
        # (negative for attach + pull, positive for release).
        sign = -1 if phase in ("attach", "pull") else +1
        ax.errorbar(fractions, sign * fes, yerr=sems, fmt=".-", label=phase, capsize=2)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("trajectory fraction analyzed")
    ax.set_ylabel("ΔG_phase (kcal/mol)")
    ax.set_title(f"{tag}: phase ΔG convergence vs trajectory fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "convergence.png", dpi=120)
    plt.close(fig)

    # Per-window ROI (region of influence): which windows would reduce
    # total SEM most if extended.
    fig, axes = plt.subplots(
        1, len(phases), figsize=(5 * len(phases), 4), squeeze=False
    )
    for ax, phase in zip(axes[0], phases):
        bd = breakdown[phase]
        roi = bd.get("roi")
        if roi is None:
            ax.text(
                0.5,
                0.5,
                "no ROI data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(f"{phase} (no ROI)")
            continue
        L = np.asarray(bd["lambdas"])
        roi = np.asarray(roi)
        ax.bar(np.arange(len(roi)), roi)
        ax.set_xlabel("window index")
        ax.set_ylabel("ROI (kcal/mol)")
        ax.set_title(f"{phase} ROI per window")
    fig.suptitle(
        f"{tag}: per-window region-of-influence "
        "(higher = bigger reduction in total SEM if extended)"
    )
    fig.tight_layout()
    fig.savefig(outdir / "roi.png", dpi=120)
    plt.close(fig)


def _print_top_roi_windows(tag: str, data: dict, top_k: int = 5) -> None:
    """Print the worst windows by ROI per phase."""
    for phase, bd in data["breakdown"].items():
        roi = bd.get("roi")
        if roi is None:
            continue
        roi = np.asarray(roi)
        L = np.asarray(bd["lambdas"])
        order = np.argsort(roi)[::-1][:top_k]
        if roi[order[0]] <= 0:
            continue
        print(f"  [{tag}/{phase}] top {top_k} windows by ROI:")
        for i in order:
            tag_unit = "Å" if phase == "pull" else ""
            print(
                f"      window {int(i):3d}  λ={L[int(i)]:>8.4f}{tag_unit}  "
                f"ROI = {roi[int(i)]:+.4f} kcal/mol"
            )


# ── Orientation averaging ────────────────────────────────────────────────────


def _apply_phase_sharing(
    per_tag: dict[str, dict], share_phases: dict
) -> dict[str, dict[str, str]]:
    """Override consumer tags' per-phase fe/sem with the source tag's values.

    Recomputes `fe_bind` and `sem` for each consumer after substitution.
    Returns {consumer_tag: {phase: source_tag}} describing what was shared
    (for transparent reporting in the summary). Silently skips entries
    where the source isn't in per_tag (e.g., when running a subset of
    tags).
    """
    shared_applied: dict[str, dict[str, str]] = {}
    for phase, mapping in share_phases.items():
        fe_key = f"fe_{phase}"
        sem_key = f"sem_{phase}"
        for consumer, source in mapping.items():
            if consumer == source:
                continue
            if consumer not in per_tag or source not in per_tag:
                continue
            per_tag[consumer][fe_key] = per_tag[source][fe_key]
            per_tag[consumer][sem_key] = per_tag[source][sem_key]
            shared_applied.setdefault(consumer, {})[phase] = source

    # Recompute fe_bind + propagated SEM for any consumer that had a
    # substitution.
    for consumer in shared_applied:
        r = per_tag[consumer]
        r["fe_bind"] = float(
            r["fe_attach"]
            + r["fe_pull"]
            + r["fe_release"]
            + r["fe_ref"]
            + r.get("fe_rest2", 0.0)
        )
        r["sem"] = float(
            np.sqrt(
                r["sem_attach"] ** 2
                + r["sem_pull"] ** 2
                + r["sem_release"] ** 2
                + r.get("sem_rest2", 0.0) ** 2
            )
        )
    return shared_applied


def pool_release_across_tags(per_tag: dict[str, dict]) -> dict | None:
    """Pool orientation-independent release free energies across tags.

    Host conformational release targets are fixed constants independent of
    guest binding pose once the guest is in bulk. When multiple orientations
    each run their own release phase, pooling eliminates spurious orientation-
    to-orientation release offsets while preserving realistic uncertainty:

      - Pooled mean: inverse-variance weighted average across tags.
      - Pooled SEM:  max(sem_ivw, sqrt(s^2_between / k)), so disagreements
        between orientations (e.g., slow host-ring relaxation) inflate the
        release error bar instead of being hidden.

    Mutates each tag's fe_release / sem_release / fe_bind / sem in place and
    returns a metadata dict (or None if fewer than 2 tags have release data).
    """
    eligible = [
        t
        for t, r in per_tag.items()
        if r.get("fe_release") is not None and r.get("sem_release") is not None
    ]
    if len(eligible) < 2:
        return None

    vals = np.array([float(per_tag[t]["fe_release"]) for t in eligible], dtype=float)
    sems = np.array(
        [max(float(per_tag[t]["sem_release"]), 1e-6) for t in eligible], dtype=float
    )
    w = 1.0 / (sems**2)
    fe_pool = float(np.sum(w * vals) / np.sum(w))
    sem_ivw = float(1.0 / np.sqrt(np.sum(w)))
    # Empirical between-orientation SEM: sqrt(sample_var / k) (= |delta|/2 for k=2)
    sem_emp = float(np.std(vals, ddof=1) / np.sqrt(len(eligible)))
    sem_pool = max(sem_ivw, sem_emp)

    raw_snapshot = {
        t: {
            "fe_release": float(per_tag[t]["fe_release"]),
            "sem_release": float(per_tag[t]["sem_release"]),
        }
        for t in eligible
    }
    for t in eligible:
        r = per_tag[t]
        r["fe_release"] = fe_pool
        r["sem_release"] = sem_pool
        r["fe_bind"] = float(
            r["fe_attach"]
            + r["fe_pull"]
            + r["fe_release"]
            + r["fe_ref"]
            + r.get("fe_rest2", 0.0)
        )
        r["sem"] = float(
            np.sqrt(
                r["sem_attach"] ** 2
                + r["sem_pull"] ** 2
                + r["sem_release"] ** 2
                + r.get("sem_rest2", 0.0) ** 2
            )
        )

    return {
        "tags": eligible,
        "fe_release": fe_pool,
        "sem_release": sem_pool,
        "sem_ivw": sem_ivw,
        "sem_empirical": sem_emp,
        "per_tag_raw": raw_snapshot,
    }


def _flag_suspicious_tags(
    per_tag: dict[str, dict], pull_threshold: float = -1.0
) -> dict[str, str]:
    """Identify tags whose 'bound state' is not a real binding minimum.

    Primary criterion: the raw pull work (= -fe_pull, since fe_pull is reported
    with sign flipped per the binding-cycle convention). A real binding mode
    resists being pulled out → W_pull_raw > 0 → fe_pull < 0. A fake/strained
    mode releases energy on pulling → W_pull_raw ≤ 0 → fe_pull ≥ 0.

    Default threshold `fe_pull > -1.0 kcal/mol` flags tags with raw pull work
    less than 1 kcal/mol (i.e., barely or anti-bound). Such tags don't
    correspond to a real binding minimum; their ΔG_bind is the math of the
    APR cycle applied to a strained configuration, not a physical binding
    affinity. Including them in the Boltzmann average corrupts the result
    because exp(-ΔG/kT) over-weights spurious deep "binding" that emerges
    from a large attach-entropy term not balanced by a corresponding pull
    barrier.

    Returns {tag: reason} for flagged tags.
    """
    flagged: dict[str, str] = {}
    for tag, r in per_tag.items():
        fe_pull = r.get("fe_pull")
        if fe_pull is None:
            continue
        # With REST2 the physical pull work includes the scaling work.
        fe_pull = fe_pull + r.get("fe_rest2", 0.0)
        if fe_pull > pull_threshold:
            w_pull_raw = -fe_pull
            flagged[tag] = (
                f"raw pull work = {w_pull_raw:+.2f} kcal/mol "
                f"(reported fe_pull = {fe_pull:+.2f}); guest does not resist "
                f"unbinding — not a true binding minimum"
            )
    return flagged


def _orientation_averaged(
    per_tag: dict[str, dict],
    temperature_K: float,
    seed: int = 42,
    n_mc: int = 10000,
    flagged: dict[str, str] | None = None,
    shared_phases: dict[str, dict[str, str]] | None = None,
    pooled_release: dict | None = None,
) -> dict:
    """Combine per-tag ΔG values with pose-sum / path-average Boltzmann formula.

    Tags sharing the same first character belong to the same binding pose
    (same entry face of the host); the second character encodes the pull
    direction, which is a redundant computational path for that pose.

    Correct combination:
      ΔG = -kT ln[ Σ_pose (1/n_pose) Σ_{i∈pose} exp(-ΔGᵢ/kT) ]

    i.e. average (1/n_paths) over paths within each pose to remove path
    degeneracy, then sum across distinct poses to add their Boltzmann weights.

    When `shared_phases` or `pooled_release` is supplied, shared phases are
    drawn ONCE per Monte Carlo sample (100% correlated across tags sharing
    that phase) so shared-phase uncertainty is propagated faithfully rather
    than artificially reduced by independent draws.

    If `flagged` is provided those tags are excluded; a pose with all paths
    flagged contributes nothing to the sum.
    """
    from collections import defaultdict

    flagged = flagged or {}
    kept = [t for t in per_tag if t not in flagged]
    fes = np.array([per_tag[t]["fe_bind"] for t in kept])
    sems = np.array([per_tag[t]["sem"] for t in kept])
    kT = KB * float(temperature_K)

    # Group by first character (pose identifier)
    pose_groups: dict[str, list[int]] = defaultdict(list)
    for i, tag in enumerate(kept):
        pose_groups[tag[0]].append(i)

    empty = {
        "tags": [],
        "tags_excluded": list(flagged.keys()),
        "per_tag_fe": [],
        "per_tag_sem": [],
        "avg_logsumexp_kcal_mol": float("nan"),
        "avg_logsumexp_sem": float("nan"),
        "simple_mean_kcal_mol": float("nan"),
        "simple_mean_sem": float("nan"),
        "kT_kcal_mol": kT,
        "n_mc_samples": n_mc,
        "pose_groups": {},
    }
    if len(kept) == 0:
        return empty

    rng = np.random.default_rng(seed=seed)

    # Determine if any phase is shared/pooled across kept tags and per-phase
    # SEMs are available for covariance-aware Monte Carlo propagation.
    has_shared = bool(shared_phases) or bool(pooled_release)
    has_phase_sems = all(
        "sem_release" in per_tag[t]
        and "sem_attach" in per_tag[t]
        and "sem_pull" in per_tag[t]
        for t in kept
    )
    if has_shared and has_phase_sems:
        # Build canonical source key per (tag, phase): identical key => one shared MC draw.
        pooled_tags = set((pooled_release or {}).get("tags", []))
        shared_applied = shared_phases or {}
        phase_keys = ("attach", "pull", "release", "rest2")
        draw_cache: dict[tuple[str, str], np.ndarray] = {}
        samples = np.zeros((n_mc, len(kept)), dtype=float)
        for j, t in enumerate(kept):
            r = per_tag[t]
            total = np.full(n_mc, float(r.get("fe_ref", 0.0)), dtype=float)
            for ph in phase_keys:
                fe_v = float(r.get(f"fe_{ph}", 0.0))
                sem_v = float(r.get(f"sem_{ph}", 0.0))
                if ph == "release" and t in pooled_tags:
                    src = "__pooled__"
                else:
                    src = shared_applied.get(t, {}).get(ph, t)
                key = (ph, src)
                if key not in draw_cache:
                    draw_cache[key] = (
                        rng.normal(loc=fe_v, scale=sem_v, size=n_mc)
                        if sem_v > 0.0
                        else np.full(n_mc, fe_v, dtype=float)
                    )
                total += draw_cache[key]
            samples[:, j] = total
    else:
        samples = rng.normal(
            loc=fes[None, :], scale=sems[None, :], size=(n_mc, len(kept))
        )

    # Numerically stable: shift by per-draw global max before summing
    z = -samples / kT  # (n_mc, n_kept)
    z_max = np.max(z, axis=1, keepdims=True)  # (n_mc, 1)
    exp_z = np.exp(z - z_max)  # (n_mc, n_kept)

    # Σ_pose (1/n_pose) Σ_{i∈pose} exp(z_i - z_max)
    pose_sum = np.zeros(n_mc)
    for indices in pose_groups.values():
        pose_sum += exp_z[:, indices].sum(axis=1) / len(indices)

    lse = z_max.squeeze(-1) + np.log(pose_sum)
    avg_samples = -kT * lse

    return {
        "tags": kept,
        "tags_excluded": list(flagged.keys()),
        "per_tag_fe": fes.tolist(),
        "per_tag_sem": sems.tolist(),
        "avg_logsumexp_kcal_mol": float(avg_samples.mean()),
        "avg_logsumexp_sem": float(avg_samples.std(ddof=1)),
        "simple_mean_kcal_mol": float(fes.mean()),
        "simple_mean_sem": (
            float(fes.std(ddof=1) / np.sqrt(len(kept))) if len(kept) > 1 else 0.0
        ),
        "kT_kcal_mol": kT,
        "n_mc_samples": n_mc,
        "pose_groups": {k: [kept[i] for i in v] for k, v in pose_groups.items()},
    }


def combine_separate_tasks(
    tag_results: dict[str, dict],
    temperature_K: float = 300.0,
    pool_release: bool = True,
    seed: int = 42,
    n_mc: int = 10000,
    exclude_flagged: bool = False,
) -> dict:
    """Combine independent per-orientation task dicts (e.g., separate Fovus tasks).

    Expects `tag_results` keyed by tag name (distinct first letter per pose,
    e.g., `{'ud': ..., 'dd': ...}`), where each value is an `analysis.json`
    `per_tag` entry containing `fe_attach`, `sem_attach`, `fe_pull`, `sem_pull`,
    `fe_release`, `sem_release`, `fe_ref`, and optional `fe_rest2`/`sem_rest2`.
    """
    per_tag = {t: dict(v) for t, v in tag_results.items()}
    pooled_release = pool_release_across_tags(per_tag) if pool_release else None
    flagged = _flag_suspicious_tags(per_tag)
    excluded = flagged if exclude_flagged else {}
    combined = _orientation_averaged(
        per_tag,
        temperature_K,
        seed=seed,
        n_mc=n_mc,
        flagged=excluded,
        pooled_release=pooled_release,
    )
    return {
        "per_tag": per_tag,
        "pooled_release": pooled_release,
        "flagged_tags": flagged,
        "combined": combined,
    }


# ── Summary writer ───────────────────────────────────────────────────────────


def _write_summary(
    per_tag: dict,
    combined: dict | None,
    flagged: dict[str, str],
    shared_applied: dict[str, dict[str, str]],
    out: Path,
) -> None:
    def _share_mark(tag: str, phase: str) -> str:
        # Returns '←uu' superscript-style if this tag's phase was shared.
        src = shared_applied.get(tag, {}).get(phase)
        return f"←{src}" if src else ""

    L = []
    L.append("=== APR analysis summary ===")
    L.append("")
    L.append("Per-tag binding free energies (kcal/mol):")
    L.append(
        f'  {"tag":<6} {"ΔG":>8} ± {"SEM":<6}   '
        f'{"attach":>8} ± {"":<5}  {"pull":>8} ± {"":<5}  '
        f'{"release":>8} ± {"":<5}  {"ref":>8}'
    )
    for tag, r in per_tag.items():
        mark = " *" if tag in flagged else "  "
        a_share = _share_mark(tag, "attach")
        r_share = _share_mark(tag, "release")
        L.append(
            f'  {tag:<4}{mark} {r["fe_bind"]:>+8.2f} ± {r["sem"]:<6.2f}   '
            f'{r["fe_attach"]:>+8.2f} ± {r["sem_attach"]:<5.2f}{a_share:<4} '
            f'{r["fe_pull"]:>+8.2f} ± {r["sem_pull"]:<5.2f}     '
            f'{r["fe_release"]:>+8.2f} ± {r["sem_release"]:<5.2f}{r_share:<4} '
            f'{r["fe_ref"]:>+8.2f}'
        )
    rest2_tags = [t for t in per_tag if "fe_rest2" in per_tag[t]]
    if rest2_tags:
        L.append("")
        L.append("REST2 scaling work along the pull (included in ΔG, kcal/mol):")
        for tag in rest2_tags:
            r = per_tag[tag]
            L.append(
                f"  {tag:<6} fe_rest2 = {r['fe_rest2']:+8.2f} ± {r['sem_rest2']:.2f}"
                f"   (pull restraint {r['fe_pull']:+.2f} + rest2 = "
                f"{r['fe_pull'] + r['fe_rest2']:+.2f})"
            )
    if shared_applied:
        L.append("")
        L.append("Phase sharing applied:")
        for consumer, m in shared_applied.items():
            for phase, source in m.items():
                L.append(f"  {consumer}.{phase} ← {source}.{phase}")
    if flagged:
        L.append("")
        L.append("Excluded from orientation average (suspicious binding mode):")
        for tag, reason in flagged.items():
            L.append(f"  * {tag}: {reason}")
    if combined and len(combined.get("tags", [])) >= 2:
        L.append("")
        kept_str = ", ".join(combined["tags"])
        pose_str = "  ".join(
            f'{k}:[{",".join(v)}]' for k, v in combined.get("pose_groups", {}).items()
        )
        L.append(f"Orientation-averaged binding free energy " f"(over {{{kept_str}}}):")
        if pose_str:
            L.append(
                f"  poses: {pose_str}  " f"(sum over poses, avg over paths within pose)"
            )
        L.append(
            f"  pose-sum/path-avg (Boltzmann):  ΔG = "
            f'{combined["avg_logsumexp_kcal_mol"]:+7.2f} ± '
            f'{combined["avg_logsumexp_sem"]:.2f} kcal/mol  '
            f'(MC, n={combined["n_mc_samples"]})'
        )
        L.append(
            f"  unweighted mean:          ΔG = "
            f'{combined["simple_mean_kcal_mol"]:+7.2f} ± '
            f'{combined["simple_mean_sem"]:.2f} kcal/mol'
        )
    elif combined and len(combined.get("tags", [])) == 1:
        L.append("")
        L.append(
            f'Only one tag survived flagging ({combined["tags"][0]}): '
            f'ΔG = {combined["per_tag_fe"][0]:+.2f} ± '
            f'{combined["per_tag_sem"][0]:.2f} kcal/mol'
        )
    out.write_text("\n".join(L) + "\n")


# ── Stage entry ──────────────────────────────────────────────────────────────


def _order_tags_sources_first(cfg: Config, tags: list[str]) -> list[str]:
    """Sort tags so each consumer comes after its sources (per share_phases).

    Required so consumer analyses can read their source's
    APR_simulation_data.json (built during the source's analysis pass).
    """
    deps: dict[str, set[str]] = {}
    for phase, mapping in (getattr(cfg, "share_phases", None) or {}).items():
        for consumer, source in mapping.items():
            if consumer in tags and source in tags and consumer != source:
                deps.setdefault(consumer, set()).add(source)
    ordered: list[str] = []
    remaining = list(tags)
    while remaining:
        progress = False
        for t in list(remaining):
            if deps.get(t, set()).issubset(ordered):
                ordered.append(t)
                remaining.remove(t)
                progress = True
        if not progress:  # cyclic share config — fallback
            ordered.extend(remaining)
            break
    return ordered


def stage_analysis(cfg: Config, args) -> None:
    P = paths(cfg)
    per_tag: dict[str, dict] = {}
    check_phase_sharing(cfg, P, args.tags)
    args.tags = _order_tags_sources_first(cfg, args.tags)
    failed: dict[str, str] = {}
    for tag in args.tags:
        try:
            data = _compute_per_tag(cfg, tag)
            per_tag[tag] = data
            r = data
            logger.info(
                f'[{tag}] ΔG = {r["fe_bind"]:7.2f} ± {r["sem"]:.2f} kcal/mol  '
                f'(a={r["fe_attach"]:+.2f}, p={r["fe_pull"]:+.2f}, '
                f'r={r["fe_release"]:+.2f}, ref={r["fe_ref"]:+.2f})'
            )

            T = P.tag(tag)
            (T.base / "breakdown.json").write_text(
                json.dumps(
                    {
                        "breakdown": data["breakdown"],
                        "convergence": data["convergence"],
                    },
                    indent=2,
                )
            )
            _save_plots(tag, data, T.base)
            _print_top_roi_windows(tag, data)
        except Exception as e:
            logger.exception(f"[{tag}] analysis failed: {e}")
            failed[tag] = f"{type(e).__name__}: {e}"
    if failed:
        # Never average the survivors: a missing orientation silently changes
        # the Boltzmann-combined ΔG.
        raise RuntimeError(
            "analysis failed for tag(s) "
            + ", ".join(f"{t} ({m})" for t, m in failed.items())
            + "; no combined result written"
        )

    # Apply phase-sharing before flagging — consumer's flag should reflect
    # the post-shared numbers (e.g., shared release won't be tag-dependent
    # anymore).
    shared_applied = _apply_phase_sharing(
        per_tag, getattr(cfg, "share_phases", {}) or {}
    )
    for consumer, m in shared_applied.items():
        for phase, source in m.items():
            logger.info(f"[{consumer}] {phase} substituted from {source}")

    # Optional release pooling when orientations ran independent release phases
    release_already_shared = any("release" in m for m in shared_applied.values())
    pooled_release = None
    if getattr(cfg, "pool_release", False) and not release_already_shared:
        pooled_release = pool_release_across_tags(per_tag)
        if pooled_release:
            logger.info(
                f"Pooled release across {pooled_release['tags']}: "
                f"{pooled_release['fe_release']:+.2f} ± {pooled_release['sem_release']:.2f} kcal/mol "
                f"(ivw={pooled_release['sem_ivw']:.2f}, emp={pooled_release['sem_empirical']:.2f})"
            )

    flagged = _flag_suspicious_tags(per_tag)
    for tag, reason in flagged.items():
        logger.warning(f"[{tag}] flagged as suspicious binding mode — {reason}")

    # By default, flagged tags are warnings only and remain in the average;
    # only exclude when explicitly enabled (see Config.exclude_flagged_tags).
    excluded = flagged if getattr(cfg, "exclude_flagged_tags", False) else {}
    if flagged and not excluded:
        logger.warning(
            "flagged tags retained in orientation average "
            "(exclude_flagged_tags=False)"
        )

    combined = None
    if len(per_tag) >= 2:
        combined = _orientation_averaged(
            per_tag,
            cfg.temperature_K,
            seed=int(cfg.analysis_seed),
            flagged=excluded,
            shared_phases=shared_applied,
            pooled_release=pooled_release,
        )

    out_json = P.root / "analysis.json"
    out_json.write_text(
        json.dumps(
            {
                "per_tag": {
                    t: {
                        k: v
                        for k, v in d.items()
                        if k not in ("breakdown", "convergence")
                    }
                    for t, d in per_tag.items()
                },
                "flagged_tags": flagged,
                "excluded_tags": list(excluded.keys()),
                "shared_phases": shared_applied,
                "pooled_release": pooled_release,
                "combined": combined,
            },
            indent=2,
        )
    )
    out_txt = P.root / "analysis_summary.txt"
    _write_summary(per_tag, combined, excluded, shared_applied, out_txt)

    print()
    print(out_txt.read_text())
    print("Per-tag plots:  <tag>/{pmf,convergence,roi}.png")
    print("Per-tag breakdown JSON: <tag>/breakdown.json")
    print(f"Top-level summary: {out_json}, {out_txt}")

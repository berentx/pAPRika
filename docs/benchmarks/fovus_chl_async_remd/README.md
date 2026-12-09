# Fovus Spot AsyncRE Benchmark: β-CD + Cholesterol (`b-chl` & `b-chl-tail`)

Cloud validation of `paprika.workflows.apr` AsyncRE + REST2 + `cupotential` using the Fovus workflow (`paprika.workflows.apr.cli fovus`) on **spot/preemptible** instances with the **`Beren APR REMD GPU`** benchmarking profile.

- **Fovus Job ID:** `1796854600862-sjoberentx` (`b-chl-async-remd-spot`, submitted `2026-12-09 22:16:42 UTC`)
- **Container Image:** `sunhwan/beren-paprika-remd:latest` (`nv-openmm-plugin 0.3.5` + `cuda-compat-13-4` auto-activated on host driver `595.71.05`)
- **Commit:** `919d48e` (`master`)
- **Provisioned Hardware (per task, 2 parallel tasks):** **2× NVIDIA RTX PRO 4500 Blackwell (32 GB)** + **48 vCPUs** (`MPS_PER_GPU=24`, in-container `nvidia-cuda-mps-control -d`)
- **Total Wall Time:** **47 min** (`0.785 h`, including cloud provisioning + image pull)
- **Total Cost:** **`1.988 credits`** (**~1.0 credit/orientation**; saved **`15.083 credits`** / ~88% via preemptible spot; `2.562 GPU hours`, `61.467 vCPU hours`)

---

## 1. Protocol & Stage Timing Breakdown

Both tasks used `engine: cupotential`, `remd: true` (`remd_cycle_ps: 2.0`), `rest2: true` (`rest2_max_temp_K: 600.0`, `rest2_ramp_windows: 5`), `host_conformational: true` (`host_fc: 6.0`), `k_dist: 4.0`, `use_hmr: true` (4 fs), `window_equil_ps: 500.0`, `checkpoint_ps: 500.0`, `ns_attach: 2.0`, `ns_pull: 5.0`, `ns_release: 2.0`, `tags: [ud]`.

- `b-chl`: `g1: C17, g2: O1`, `6–16 Å @ 0.35`, `16–20 Å @ 0.40`, `20–28.5 Å @ 0.50` (79 total windows: 14 attach + 56 pull + 9 release; 70 ladder states, 35 REMD workers)
- `b-chl-tail`: `g1: O1, g2: C17`, `6–16 Å @ 0.35`, `16–20 Å @ 0.40`, `20–30.5 Å @ 0.50` (83 total windows: 14 attach + 60 pull + 9 release; 74 ladder states, 37 REMD workers)

| Task | `init` | Ladder `equil` (500 ps) | AsyncRE (`2/5 ns`) | `release` (`500 ps + 2 ns`) | `analysis` | Script Total | Fovus Runtime | Peak VRAM / RAM / Disk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b-chl`** | 3.6 min | 5.7 min | **18.4 min** *(308 ns, 24,157 ns/day)* | 1.8 min | 1.5 min | **31.3 min** | 33.3 min | 16.6 GiB / 32.8 GiB / 2.3 GiB |
| **`b-chl-tail`** | 2.9 min | 5.4 min | **20.2 min** *(328 ns, 23,428 ns/day)* | 1.9 min | 1.7 min | **32.4 min** | 34.4 min | 24.7 GiB / 36.1 GiB / 2.6 GiB |

Both tasks completed with **0 NaN / half-step retries** and **0 preemptions**.

---

## 2. Speed Comparison vs. Local Workstation (RTX 3080 Ti)

| Run | Hardware | Protocol | Per-orientation compute | Both orientations wall time | REMD throughput |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Local non-REMD + REST2 (`test_runs/b-chl{,-tail}/cupotential-rest2`) | 1× RTX 3080 Ti | 5/5/5 ns, 500 ps eq | 2 h 31 min | ~5.0 h (1 GPU) / ~2.5 h (2 GPUs) | — *(~4,260 ns/day)* |
| Local AsyncRE + REST2 (`test_runs/remd_bench/b-chl_k4_sched_rest2`) | 1× RTX 3080 Ti (`mps=2`, no daemon) | 5/5/5 ns, 100 ps eq | ~3 h 18 min | ~6.5 h (1 GPU) / ~3.3 h (2 GPUs) | 3,026 ns/day *(3.0k/GPU)* |
| **Fovus AsyncRE + REST2 (spot)** | **2× RTX PRO 4500 Blackwell (MPS)** | **2/5/2 ns, 500 ps eq** | **33.3 / 34.4 min** | **47 min total** *(incl. boot + pull)* | **23.4–24.2k ns/day** *(~12k/GPU)* |

---

## 3. Free Energy & REMD Acceptance Comparison (kcal/mol)

| Orientation | Run | ΔG ± SEM | `attach` | `pull` (restraint) | `fe_rest2` | `release` | `ref` | `a→p000` / Pull Acc (min/med/max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b-chl`** *(tail-first, 6–28 Å)* | Local non-REMD + REST2 (5/5/5 ns) | −4.76 ± 0.79 | −13.42 ± 0.18 | −3.76 ± 0.72 | −2.87 ± 0.14 | +10.65 ± 0.23 | +4.63 | — |
| **`b-chl`** | Local AsyncRE + REST2 (5/5/5 ns) | −3.88 ± 0.55 | −13.40 ± 0.09 | −2.99 ± 0.45 | −2.79 ± 0.09 | +10.80 ± 0.29 | +4.51 | 56.9% / 14.4% / 30.6% / 59.8% |
| **`b-chl`** | **Fovus AsyncRE + REST2 (2/5/2 ns)** | **−4.72 ± 0.61** | −13.63 ± 0.17 | −3.50 ± 0.47 | −2.69 ± 0.09 | +10.59 ± 0.34 | +4.51 | 54.9% / **15.1% / 31.0% / 61.8%** |
| **`b-chl-tail`** *(OH-first, 6–30 Å)* | Local non-REMD + REST2 (5/5/5 ns) | −7.24 ± 0.74 | −11.00 ± 0.14 | −6.83 ± 0.69 | −4.48 ± 0.11 | +10.48 ± 0.20 | +4.59 | — |
| **`b-chl-tail`** | **Fovus AsyncRE + REST2 (2/5/2 ns)** | **−7.17 ± 0.62** | −10.51 ± 0.13 | −6.94 ± 0.45 | −4.32 ± 0.10 | +10.13 ± 0.39 | +4.47 | 59.7% / **15.3% / 30.7% / 57.2%** |

![Pull PMF and AsyncRE Acceptance](pull_pmf_acceptance.png)

---

## 4. Files & Reproducibility

- `fovus_job_info.txt`, `fovus_tasks.txt` — raw Fovus billing, timing, and resource records
- `pull_pmf_acceptance.png` — combined pull PMF (restraint + REST2) and pair acceptance plot
- `fovus_job/fovus_config.json` — spot Fovus job config (`Beren APR REMD GPU`)
- `fovus_job/job/{b-chl,b-chl-tail}/` — downloaded light outputs (`analysis_summary.txt`, `analysis.json`, `fovus-std.out`, `ud/{breakdown.json,pmf.png,convergence.png,roi.png}`, `ud/windows/remd/remd_summary.json`, `logs/`)

Re-stage / re-submit:
```bash
conda activate paprika
python -m paprika.workflows.apr.cli fovus prep \
  test_runs/fovus_chl_bench/src/b-chl \
  test_runs/fovus_chl_bench/src/b-chl-tail \
  -o test_runs/fovus_chl_bench/fovus_job \
  --spot --checkpoint-ps 500.0 --force
python -m paprika.workflows.apr.cli fovus submit \
  test_runs/fovus_chl_bench/fovus_job \
  --job-name b-chl-async-remd-spot -y
```

Extend cloud-to-cloud via `--last-job-id` (within Fovus's 7-day retention window):
```bash
# Extend full pull phase to 10 ns (REMD on)
python -m paprika.workflows.apr.cli fovus extend \
  test_runs/fovus_chl_bench/fovus_job \
  -o test_runs/fovus_chl_bench/fovus_job_10ns \
  --ns-pull 10 --submit --job-name b-chl-10ns -y

# Or extend only selected windows (auto-switches remd: false, keeps shared_topology: true)
python -m paprika.workflows.apr.cli fovus extend \
  test_runs/fovus_chl_bench/fovus_job \
  -o test_runs/fovus_chl_bench/fovus_job_win \
  --tasks b-chl --window 'p010,p011,p012' --ns 10 --submit --job-name b-chl-p010-p012 -y
```

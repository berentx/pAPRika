"""Dispatch exit-code propagation with a trivial spawned entry function."""

import sys

import pytest

from paprika.workflows.apr import cli, dispatch
from paprika.workflows.apr.config import Config


def trivial_entry(value, gpu, cwd, cfg_dict, log_path):
    """Spawned worker: fails for odd values."""
    with open(log_path, "w") as f:
        f.write(f"value={value} gpu={gpu}\n")
    if value % 2:
        sys.exit(3)


def _cfg():
    return Config(h1="a", h2="b", h3="c", cuda_gpus=["0", "1"], mps_per_gpu=2)


def test_all_jobs_succeed(tmp_path):
    jobs = [((v,), tmp_path / f"{v}.log") for v in (0, 2, 4)]
    dispatch._dispatch_loop(_cfg(), jobs, trivial_entry, "test")
    assert all((tmp_path / f"{v}.log").exists() for v in (0, 2, 4))


def test_failed_job_raises_with_every_failure(tmp_path):
    jobs = [((v,), tmp_path / f"{v}.log") for v in (0, 1, 2, 3)]
    with pytest.raises(dispatch.JobsFailed) as e:
        dispatch._dispatch_loop(_cfg(), jobs, trivial_entry, "test")
    failed = {lbl: code for lbl, code, _ in e.value.failed}
    assert failed == {"1": 3, "3": 3}
    # the successful jobs still ran
    assert (tmp_path / "0.log").exists() and (tmp_path / "2.log").exists()


def test_cli_exits_nonzero_on_failed_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text("h1: a\nh2: b\nh3: c\ntags: [single]\n")

    def boom(cfg, args):
        raise dispatch.JobsFailed("[run] 1/1 job(s) failed", [("single/p000", 1, "x")])

    monkeypatch.setattr("paprika.workflows.apr.run.stage_run", boom)
    assert cli.main(["run", "--ns", "1"]) == 1


def test_cli_exits_nonzero_on_bad_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text("h1: a\nh2: b\n")
    assert cli.main(["analysis"]) == 1


def test_analysis_fails_if_any_tag_fails(tmp_path, monkeypatch):
    from paprika.workflows.apr import analysis

    monkeypatch.chdir(tmp_path)
    cfg = Config(h1="a", h2="b", h3="c", tags=["ud", "dd"])

    fail = {"dd"}

    def per_tag(cfg_, tag):
        if tag in fail:
            raise RuntimeError("no data")
        (tmp_path / tag).mkdir(exist_ok=True)
        r = {
            f"{k}_{p}": 0.0
            for k in ("fe", "sem")
            for p in ("attach", "pull", "release")
        }
        return {
            **r,
            "fe_bind": -1.0,
            "sem": 0.1,
            "fe_ref": 0.0,
            "breakdown": {},
            "convergence": {},
        }

    monkeypatch.setattr(analysis, "_compute_per_tag", per_tag)
    with pytest.raises(RuntimeError) as e:
        analysis.stage_analysis(cfg, type("A", (), {"tags": ["ud", "dd"]})())
    assert "dd (RuntimeError: no data)" in str(e.value)
    assert "ud (" not in str(e.value)
    assert not (tmp_path / "analysis.json").exists()
    # with both tags succeeding the combined result is written
    fail.clear()
    analysis.stage_analysis(cfg, type("A", (), {"tags": ["ud", "dd"]})())
    assert (tmp_path / "analysis.json").exists()

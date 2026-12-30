"""Tests for paprika.workflows.apr.fovus and the `apr fovus` CLI."""

from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path
from unittest import mock

import pytest
import yaml

from paprika.workflows.apr.cli import main as cli_main
from paprika.workflows.apr.config import Config, ConfigError
from paprika.workflows.apr.fovus import (
    DEFAULT_IMAGE,
    DEFAULT_IMAGE_PATH,
    DEFAULT_PROFILE,
    LIGHT_DOWNLOAD_PATTERNS,
    META_JSON,
    FovusError,
    download_job,
    extend_job,
    prepare_job,
    read_job_id,
    render_job_config,
    render_run_script,
    submit_job,
)


def _make_project(
    root: Path,
    name: str,
    *,
    extra_cfg: dict | None = None,
    external_inputs: bool = False,
    with_mol2: bool = False,
    with_state: bool = False,
) -> Path:
    proj = root / name
    proj.mkdir(parents=True, exist_ok=True)
    inp_dir = (root / f"{name}_inputs") if external_inputs else proj
    inp_dir.mkdir(parents=True, exist_ok=True)

    (inp_dir / "host.sdf").write_text("HOST\n")
    (inp_dir / "guest.sdf").write_text("GUEST\n")
    (inp_dir / "complex.pdb").write_text("ATOM\n")

    cfg_data = {
        "host": str(inp_dir / "host.sdf") if external_inputs else "host.sdf",
        "guest": str(inp_dir / "guest.sdf") if external_inputs else "guest.sdf",
        "complex": str(inp_dir / "complex.pdb") if external_inputs else "complex.pdb",
        "h1": "C1",
        "h2": "C13",
        "h3": "C31",
        "g1": "C1",
        "g2": "C5",
        "tags": ["ud"],
    }
    if with_mol2:
        (inp_dir / "h.mol2").write_text("HMOL2\n")
        (inp_dir / "h.frcmod").write_text("HFRC\n")
        (inp_dir / "g.mol2").write_text("GMOL2\n")
        (inp_dir / "g.frcmod").write_text("GFRC\n")
        cfg_data.update(
            {
                "host_mol2": str(inp_dir / "h.mol2") if external_inputs else "h.mol2",
                "host_frcmod": (
                    str(inp_dir / "h.frcmod") if external_inputs else "h.frcmod"
                ),
                "guest_mol2": str(inp_dir / "g.mol2") if external_inputs else "g.mol2",
                "guest_frcmod": (
                    str(inp_dir / "g.frcmod") if external_inputs else "g.frcmod"
                ),
            }
        )
    if extra_cfg:
        cfg_data.update(extra_cfg)
    (proj / "config.yml").write_text(yaml.safe_dump(cfg_data, sort_keys=False))

    if with_state:
        (proj / "ud" / "windows" / "a000").mkdir(parents=True, exist_ok=True)
        (proj / "ud" / "windows" / "a000" / "production.chk").write_text("CHK\n")
        (proj / "host").mkdir(exist_ok=True)
        (proj / "host" / "host.mol2").write_text("HMOL2\n")
        (proj / "complex_matched.pdb").write_text("MATCHED\n")
    return proj


def test_render_job_config_spot_and_ondemand():
    spot = render_job_config(spot=True)
    assert spot["environment"]["containerized"]["imagePath"] == DEFAULT_IMAGE_PATH
    jc = spot["constraints"]["jobConstraints"]
    assert jc["benchmarkingProfileName"] == DEFAULT_PROFILE
    assert jc["allowPreemptible"] is True
    assert jc["isResumableWorkload"] is True
    assert spot["constraints"]["taskConstraints"]["walltimeHours"] == 72

    od = render_job_config(
        spot=False,
        image="me/custom:v1",
        profile="Custom Profile",
        walltime_hours=24,
        priority_ratio="0.8/0.2",
    )
    assert od["environment"]["containerized"]["imagePath"] == "me/custom:v1"
    od_jc = od["constraints"]["jobConstraints"]
    assert od_jc["benchmarkingProfileName"] == "Custom Profile"
    assert od_jc["allowPreemptible"] is False
    assert od_jc["isResumableWorkload"] is False
    assert od["constraints"]["taskConstraints"]["walltimeHours"] == 24
    assert od["objective"]["timeToCostPriorityRatio"] == "0.8/0.2"


def test_render_run_script_substitutions_and_syntax(tmp_path):
    script = render_run_script(image="me/paprika:v2", mps_per_gpu=4)
    assert 'IMAGE="${IMAGE:-me/paprika:v2}"' in script
    assert 'MPS_PER_GPU="${MPS_PER_GPU:-4}"' in script
    assert "nvidia-cuda-mps-control -d" in script
    assert "cuda-compat-env.sh" in script

    sh_path = tmp_path / "run.sh"
    sh_path.write_text(script)
    res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    with pytest.raises(FovusError, match="mps_per_gpu"):
        render_run_script(mps_per_gpu="0")
    with pytest.raises(FovusError, match="mps_per_gpu"):
        render_run_script(mps_per_gpu="bogus")


def test_prepare_job_multi_task_and_portable_paths(tmp_path):
    p1 = _make_project(tmp_path, "comp_a", external_inputs=True, with_mol2=True)
    p2 = _make_project(tmp_path, "comp_b", extra_cfg={"checkpoint_ps": 1000.0})
    out = tmp_path / "staged"

    result = prepare_job(
        [p1, p2],
        out,
        spot=True,
        checkpoint_ps=500.0,
        mps_per_gpu="auto",
    )
    assert result == out.resolve()

    fov_cfg = json.loads((out / "fovus_config.json").read_text())
    assert fov_cfg["constraints"]["jobConstraints"]["allowPreemptible"] is True

    for name in ("comp_a", "comp_b"):
        tdir = out / "job" / name
        assert (tdir / "host.sdf").is_file()
        assert (tdir / "guest.sdf").is_file()
        assert (tdir / "complex.pdb").is_file()
        run_sh = tdir / "run.sh"
        assert run_sh.is_file()
        assert run_sh.stat().st_mode & stat.S_IXUSR

        cfg = Config.from_yaml(tdir / "config.yml")
        cfg.validate()
        assert cfg.engine == "cupotential"
        assert cfg.checkpoint_ps == 500.0
        assert cfg.host == "host.sdf"
        assert cfg.guest == "guest.sdf"
        assert cfg.complex == "complex.pdb"

    cfg_a = Config.from_yaml(out / "job" / "comp_a" / "config.yml")
    assert cfg_a.host_mol2 == "h.mol2"
    assert cfg_a.guest_frcmod == "g.frcmod"
    assert (out / "job" / "comp_a" / "h.mol2").is_file()
    assert (out / "job" / "comp_a" / "g.frcmod").is_file()


def test_prepare_job_filename_collision_and_state_copy(tmp_path):
    proj = tmp_path / "collide"
    proj.mkdir()
    (proj / "hdir").mkdir()
    (proj / "gdir").mkdir()
    (proj / "hdir" / "mol.sdf").write_text("HOST\n")
    (proj / "gdir" / "mol.sdf").write_text("GUEST\n")
    (proj / "complex.pdb").write_text("ATOM\n")
    (proj / "ud").mkdir()
    (proj / "ud" / "marker.txt").write_text("STATE\n")
    (proj / "config.yml").write_text(
        yaml.safe_dump(
            {
                "host": "hdir/mol.sdf",
                "guest": "gdir/mol.sdf",
                "complex": "complex.pdb",
                "h1": "C1",
                "h2": "C13",
                "h3": "C31",
                "tags": ["ud"],
            }
        )
    )

    out_no_state = tmp_path / "out_clean"
    prepare_job([proj], out_no_state, include_state=False)
    tdir = out_no_state / "job" / "collide"
    cfg = Config.from_yaml(tdir / "config.yml")
    assert cfg.host == "mol.sdf"
    assert cfg.guest == "guest_mol.sdf"
    assert (tdir / "mol.sdf").read_text() == "HOST\n"
    assert (tdir / "guest_mol.sdf").read_text() == "GUEST\n"
    assert not (tdir / "ud").exists()

    out_state = tmp_path / "out_state"
    prepare_job([proj], out_state, include_state=True)
    assert (
        out_state / "job" / "collide" / "ud" / "marker.txt"
    ).read_text() == "STATE\n"


def test_prepare_job_errors_and_force(tmp_path):
    p1 = _make_project(tmp_path, "dup")
    p2_parent = tmp_path / "other"
    p2 = _make_project(p2_parent, "dup")

    with pytest.raises(FovusError, match="duplicate task name"):
        prepare_job([p1, p2], tmp_path / "out")

    bad = _make_project(tmp_path, "bad_cfg", extra_cfg={"implicit": True})
    with pytest.raises(ConfigError):
        prepare_job([bad], tmp_path / "out_bad")
    assert not (tmp_path / "out_bad").exists()

    out = tmp_path / "out_force"
    prepare_job([p1], out)
    with pytest.raises(FileExistsError):
        prepare_job([p1], out, force=False)
    prepare_job([p1], out, spot=False, force=True)
    cfg = json.loads((out / "fovus_config.json").read_text())
    assert cfg["constraints"]["jobConstraints"]["allowPreemptible"] is False


def test_submit_and_download_cli_wrappers(tmp_path):
    proj = _make_project(tmp_path, "comp_a")
    out = prepare_job([proj], tmp_path / "staged")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="Usage: fovus job", stderr="")

    with (
        mock.patch("shutil.which", return_value="/usr/bin/fovus"),
        mock.patch("subprocess.run", side_effect=fake_run) as m_run,
    ):
        submit_job(out, "my-batch", dry_run=True, override=True, silence=True)
        # call 0 = probe (`fovus job --help`), call 1 = `fovus --silence job create`
        create_cmd = m_run.call_args_list[1].args[0]
        assert create_cmd[:4] == ["/usr/bin/fovus", "--silence", "job", "create"]
        assert str(out / "fovus_config.json") in create_cmd
        assert str(out / "job") in create_cmd
        assert "--job-name" in create_cmd and "my-batch" in create_cmd
        assert "--dry-run" in create_cmd
        assert "--override" in create_cmd

    with (
        mock.patch("shutil.which", return_value="/usr/bin/fovus"),
        mock.patch("subprocess.run", side_effect=fake_run) as m_run,
    ):
        download_job(out, light=True, job_id="job-123")
        dl_cmd = m_run.call_args_list[1].args[0]
        assert dl_cmd[:3] == ["/usr/bin/fovus", "job", "download"]
        assert "--job-id" in dl_cmd and "job-123" in dl_cmd
        for pat in LIGHT_DOWNLOAD_PATTERNS:
            assert pat in dl_cmd
        assert dl_cmd[-1] == str(out / "job")


def test_fovus_v1_rejected(tmp_path):
    proj = _make_project(tmp_path, "comp_a")
    out = prepare_job([proj], tmp_path / "staged")

    v1_fail = subprocess.CompletedProcess(["fovus", "job", "--help"], 2, "", "error")
    with (
        mock.patch("shutil.which", return_value="/usr/bin/fovus"),
        mock.patch("subprocess.run", return_value=v1_fail),
        pytest.raises(FovusError, match="v2 subcommands"),
    ):
        submit_job(out, "test")


def test_cli_fovus_prep_and_submit(tmp_path):
    proj = _make_project(tmp_path, "b_chp")
    out = tmp_path / "fovus_out"

    rc = cli_main(
        [
            "fovus",
            "prep",
            str(proj),
            "-o",
            str(out),
            "--on-demand",
            "--walltime",
            "24",
            "--mps-per-gpu",
            "2",
            "--engine",
            "keep",
        ]
    )
    assert rc == 0
    fov_cfg = json.loads((out / "fovus_config.json").read_text())
    assert fov_cfg["constraints"]["jobConstraints"]["allowPreemptible"] is False
    assert fov_cfg["constraints"]["taskConstraints"]["walltimeHours"] == 24
    assert (
        'MPS_PER_GPU="${MPS_PER_GPU:-2}"'
        in (out / "job" / "b_chp" / "run.sh").read_text()
    )
    assert Config.from_yaml(out / "job" / "b_chp" / "config.yml").engine == "openmm"


def test_extend_job_phase_and_window_continuation(tmp_path):
    p1 = _make_project(tmp_path, "b_chl")
    p2 = _make_project(tmp_path, "b_chl_tail")
    prev = prepare_job([p1, p2], tmp_path / "prev_job")
    (prev / "job" / ".fovus").mkdir()
    (prev / "job" / ".fovus" / "job_data.json").write_text(
        json.dumps({"job_id": "1796854600862-parent"})
    )
    assert read_job_id(prev) == "1796854600862-parent"

    # 1. Whole-phase REMD extension (ns_pull 5 -> 10)
    ext_phase = extend_job(prev, tmp_path / "ext_phase", ns_pull=10.0)
    meta = json.loads((ext_phase / META_JSON).read_text())
    assert meta == {"last_job_id": "1796854600862-parent"}
    for name in ("b_chl", "b_chl_tail"):
        tdir = ext_phase / "job" / name
        cfg = Config.from_yaml(tdir / "config.yml")
        assert cfg.remd is True
        assert cfg.ns_pull == 10.0
        script = (tdir / "run.sh").read_text()
        assert f'LAST_JOB_TASK="${{LAST_JOB_TASK:-{name}}}"' in script
        assert 'APR_RUN_ARGS="${APR_RUN_ARGS:-}"' in script
        res = subprocess.run(
            ["bash", "-n", str(tdir / "run.sh")], capture_output=True, text=True
        )
        assert res.returncode == 0, res.stderr

    # submit_job auto-picks last_job_id from fovus_meta.json
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="Usage: fovus job", stderr="")

    with (
        mock.patch("shutil.which", return_value="/usr/bin/fovus"),
        mock.patch("subprocess.run", side_effect=fake_run) as m_run,
    ):
        submit_job(ext_phase, "b-chl-10ns", silence=True)
        create_cmd = m_run.call_args_list[1].args[0]
        assert "--last-job-id" in create_cmd
        idx = create_cmd.index("--last-job-id")
        assert create_cmd[idx + 1] == "1796854600862-parent"

    # 2. Targeted window extension via CLI (auto-switches remd=false, keeps shared_topology)
    ext_win = tmp_path / "ext_win"
    rc = cli_main(
        [
            "fovus",
            "extend",
            str(prev),
            "-o",
            str(ext_win),
            "--tasks",
            "b_chl",
            "--window",
            "p010,p011",
            "--ns",
            "10",
            "--tag",
            "ud",
        ]
    )
    assert rc == 0
    assert sorted(d.name for d in (ext_win / "job").iterdir()) == ["b_chl"]
    cfg_w = Config.from_yaml(ext_win / "job" / "b_chl" / "config.yml")
    assert cfg_w.remd is False
    assert cfg_w.shared_topology is True
    script_w = (ext_win / "job" / "b_chl" / "run.sh").read_text()
    assert (
        'APR_RUN_ARGS="${APR_RUN_ARGS:---tag ud --window p010,p011 --ns 10}"'
        in script_w
    )
    res = subprocess.run(
        ["bash", "-n", str(ext_win / "job" / "b_chl" / "run.sh")],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    # 3. Validation errors
    with pytest.raises(FovusError, match="at least one target length"):
        extend_job(prev, tmp_path / "ext_err1")
    with pytest.raises(FovusError, match="unknown task"):
        extend_job(prev, tmp_path / "ext_err2", tasks=["nope"], ns_pull=10.0)


def test_resolve_image_path_defaults_to_storage_tar():
    from paprika.workflows.apr.fovus import resolve_image_path

    assert DEFAULT_IMAGE_PATH.startswith(
        "/fovus-storage/"
    ) and DEFAULT_IMAGE_PATH.endswith(".tar")
    assert resolve_image_path(DEFAULT_IMAGE) == DEFAULT_IMAGE_PATH
    assert resolve_image_path("me/custom:v1") == "me/custom:v1"
    assert resolve_image_path("me/custom:v1", "/fovus-storage/files/images/x.tar") == (
        "/fovus-storage/files/images/x.tar"
    )
    script = render_run_script()
    assert f'IMAGE="${{IMAGE:-{DEFAULT_IMAGE}}}"' in script


def test_prepare_job_omits_default_post_b9b8bf8_keys(tmp_path):
    proj = _make_project(tmp_path, "compat")
    out = prepare_job([proj], tmp_path / "out_compat")
    staged = yaml.safe_load((out / "job" / "compat" / "config.yml").read_text())
    post_keys = {
        "cosolute",
        "cosolute_resname",
        "cosolute_mol2",
        "cosolute_frcmod",
        "cosolute_wall_enabled",
        "cosolute_wall_distance_ang",
        "cosolute_wall_k",
        "guest_conformational",
        "guest_fc",
        "pool_release",
        "rest2_hot_host",
        "rest2_ramp_phase",
        "host_ff",
        "host_charge",
        "guest_ff",
        "guest_charge",
        "resp_conformers",
        "resp_backend",
    }
    assert not (set(staged) & post_keys)
    # Explicit non-default values stay so older images fail loudly rather than
    # silently dropping a requested feature.
    proj_custom = _make_project(
        tmp_path,
        "custom_rest2",
        extra_cfg={"rest2_hot_host": "all", "rest2_ramp_phase": "attach"},
    )
    out2 = prepare_job([proj_custom], tmp_path / "out_custom")
    staged2 = yaml.safe_load((out2 / "job" / "custom_rest2" / "config.yml").read_text())
    assert staged2["rest2_hot_host"] == "all"
    assert staged2["rest2_ramp_phase"] == "attach"

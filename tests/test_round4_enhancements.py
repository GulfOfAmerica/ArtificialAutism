"""Round 4 regression tests: deployer fastapi mode, monitor log directories,
build --output, and clean errors for non-UTF-8 pipeline files."""

import json
import os
import time

import pytest
from click.testing import CliRunner

import mythos_glasseye.cli as cli_mod
from mythos_glasseye.agents.base import Result
from mythos_glasseye.agents.deployer import DeployerAgent
from mythos_glasseye.agents.monitor import MonitorAgent
from mythos_glasseye.cli import cli as glasseye_cli
from mythos_glasseye.pipeline_runner import PipelineRunner
from mythos_glasseye.pipeline_runner import main as pipeline_main
from mythos_glasseye.registry import AgentRegistry

METRIC_LINE = "step   10/100 | loss 1.5 | gnorm 0.2 | lr 3.00e-04\n"


# --- deployer ---------------------------------------------------------------

@pytest.mark.parametrize("mode", ["local", "fastapi"])
def test_deployer_accepts_local_and_fastapi_modes(tmp_path, mode):
    missing = tmp_path / "missing.pt"
    result = DeployerAgent().run(model_path=str(missing), mode=mode)
    assert result.success is False
    # The mode itself is accepted; failure is only about the missing checkpoint.
    assert "Unknown mode" not in result.metadata["error"]
    assert "Model not found" in result.metadata["error"]


def test_deployer_fastapi_mode_succeeds_with_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "model.pt"
    torch.save({"step": 3}, ckpt)
    result = DeployerAgent().run(model_path=str(ckpt), mode="fastapi", port=5001)
    assert result.success is True
    assert result.metadata["checkpoint_step"] == 3
    assert "--port 5001" in result.metadata["command"]


def test_deployer_still_rejects_unknown_mode(tmp_path):
    result = DeployerAgent().run(model_path=str(tmp_path / "x.pt"), mode="kubernetes")
    assert result.success is False
    assert "Unknown mode: kubernetes" in result.metadata["error"]


def test_shipped_deployment_pipeline_modes_are_accepted():
    report = PipelineRunner(AgentRegistry()).validate_pipeline(
        "mythos_glasseye/pipelines/deployment.yaml"
    )
    assert report["valid"] is True


def test_cli_serve_fastapi_default_mode(tmp_path):
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "model.pt"
    torch.save({"step": 1}, ckpt)
    result = CliRunner().invoke(glasseye_cli, ["serve", "-m", str(ckpt)])
    assert result.exit_code == 0, result.output
    assert "Deployment successful" in result.output


# --- monitor ----------------------------------------------------------------

def test_monitor_reads_log_dir_with_training_log(tmp_path):
    (tmp_path / "training.log").write_text(METRIC_LINE, encoding="utf-8")
    result = MonitorAgent().run(log_dir=str(tmp_path))
    assert result.success is True
    assert result.metadata["metrics"]["step"] == 10
    assert result.metadata["log_file"] == str(tmp_path / "training.log")


def test_monitor_log_dir_uses_newest_log_when_no_training_log(tmp_path):
    old = tmp_path / "old.log"
    new = tmp_path / "new.log"
    old.write_text("step   1/100 | loss 9.0 | gnorm 0.2 | lr 3.00e-04\n", encoding="utf-8")
    new.write_text(METRIC_LINE, encoding="utf-8")
    now = time.time()
    os.utime(old, (now - 100, now - 100))
    os.utime(new, (now, now))
    result = MonitorAgent().run(log_dir=str(tmp_path))
    assert result.success is True
    assert result.metadata["metrics"]["step"] == 10


def test_monitor_empty_log_dir_reports_clean_error(tmp_path):
    result = MonitorAgent().run(log_dir=str(tmp_path))
    assert result.success is False
    assert "No .log files found" in result.metadata["error"]


def test_monitor_log_path_still_works(tmp_path):
    log = tmp_path / "custom.log"
    log.write_text(METRIC_LINE, encoding="utf-8")
    result = MonitorAgent().run(log_path=str(log))
    assert result.success is True
    assert result.metadata["metrics"]["loss"] == 1.5
    assert "log_file" not in result.metadata


def test_monitor_missing_default_log_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = MonitorAgent().run()
    assert result.success is False
    assert result.metadata["error"] == "Log file not found: training.log"


def test_monitor_tolerates_non_utf8_bytes(tmp_path):
    log = tmp_path / "training.log"
    log.write_bytes(b"\xff\xfe garbage\n" + METRIC_LINE.encode("utf-8"))
    result = MonitorAgent().run(log_path=str(log))
    assert result.success is True
    assert result.metadata["metrics"]["step"] == 10


def test_cli_monitor_log_dir(tmp_path):
    (tmp_path / "training.log").write_text(METRIC_LINE, encoding="utf-8")
    result = CliRunner().invoke(glasseye_cli, ["monitor", "--log-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "TensorBoard running" in result.output


# --- build --output ---------------------------------------------------------

class _FakeBuilder:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def run(self, **kwargs):
        return Result(success=True, output_path=self.checkpoint, metadata={"model_name": "fake"})


@pytest.fixture
def fake_build(tmp_path, monkeypatch):
    checkpoint = tmp_path / "built.pt"
    checkpoint.write_bytes(b"checkpoint-bytes")

    class _Registry:
        def get(self, name):
            return _FakeBuilder(checkpoint)

    monkeypatch.setattr(cli_mod, "AgentRegistry", _Registry)
    return checkpoint


def test_build_output_copies_checkpoint(fake_build, tmp_path):
    dest = tmp_path / "nested" / "copy.pt"
    result = CliRunner().invoke(glasseye_cli, ["build", "-o", str(dest)])
    assert result.exit_code == 0, result.output
    assert dest.read_bytes() == b"checkpoint-bytes"
    assert str(dest) in result.output


def test_build_output_refuses_overwrite_without_force(fake_build, tmp_path):
    dest = tmp_path / "existing.pt"
    dest.write_bytes(b"keep-me")
    result = CliRunner().invoke(glasseye_cli, ["build", "-o", str(dest)])
    assert result.exit_code != 0
    assert "already exists" in result.output
    assert dest.read_bytes() == b"keep-me"

    result = CliRunner().invoke(glasseye_cli, ["build", "-o", str(dest), "--force"])
    assert result.exit_code == 0, result.output
    assert dest.read_bytes() == b"checkpoint-bytes"


def test_build_output_rejects_directory(fake_build, tmp_path):
    result = CliRunner().invoke(glasseye_cli, ["build", "-o", str(tmp_path)])
    assert result.exit_code != 0
    assert "is a directory" in result.output


def test_build_output_same_as_checkpoint_is_noop(fake_build):
    result = CliRunner().invoke(glasseye_cli, ["build", "-o", str(fake_build)])
    assert result.exit_code == 0, result.output
    assert fake_build.read_bytes() == b"checkpoint-bytes"


def test_build_without_output_reports_default_path(fake_build):
    result = CliRunner().invoke(glasseye_cli, ["build"])
    assert result.exit_code == 0, result.output
    assert str(fake_build) in result.output


# --- pipeline encoding ------------------------------------------------------

@pytest.mark.parametrize("extra", [[], ["--json"]])
@pytest.mark.parametrize("mode", ["--validate-only", "--dry-run"])
def test_validate_non_utf8_pipeline_is_clean_error(tmp_path, capsys, mode, extra):
    bad = tmp_path / "latin1.yaml"
    bad.write_bytes(b"steps: []\n# \xff\xfe\n")
    rc = pipeline_main([str(bad), mode, *extra])
    out = capsys.readouterr()
    assert rc == 1
    assert "Traceback" not in out.out + out.err
    if extra:
        data = json.loads(out.out)
        assert data["valid"] is False
        assert any("not valid UTF-8" in e for e in data["errors"])
    else:
        assert "not valid UTF-8" in out.out


def test_utf8_bom_pipeline_still_validates(tmp_path):
    bom = tmp_path / "bom.yaml"
    bom.write_bytes(b"\xef\xbb\xbfsteps:\n  - name: a\n    agent: monitor\n")
    report = PipelineRunner(AgentRegistry()).validate_pipeline(str(bom))
    assert report["valid"] is True

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from mythos_glasseye.pipeline_runner import PipelineRunner
from mythos_glasseye.registry import AgentRegistry
from open_mythos import cli


def _load_mcp():
    path = Path("mcp/openmythos_0ai_mcp.py")
    spec = importlib.util.spec_from_file_location("aa_mcp_hardening", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_mcp_redact_handles_bearer_and_spaced_headers():
    mod = _load_mcp()
    sample = (
        "Authorization: Bearer top_secret_jwt_999 "
        "Authorization: Basic dXNlcjpwYXNz "
        "api_key: secret_val_123 "
        "ghp_abcdefghijklmnopqrstuvwxyz123456"
    )
    redacted = mod.redact(sample)
    for leaked in ("top_secret_jwt_999", "dXNlcjpwYXNz", "secret_val_123", "ghp_abcdefghijklmnopqrstuvwxyz123456"):
        assert leaked not in redacted


def test_mcp_url_and_target_validation_hardening():
    mod = _load_mcp()
    assert mod.validate_local_target("LOCALHOST")["ok"] is True
    assert mod.validate_local_target("")["ok"] is False
    assert mod.validate_local_target("localhost\r\nX-Bad: 1")["ok"] is False
    assert mod.validate_local_url("http://127.0.0.1:99999/")["ok"] is False
    assert mod.validate_local_url("http://user:pass@127.0.0.1:3000/")["ok"] is False
    assert mod.validate_local_url("http://127.0.0.1:3000/\r\nInjected: 1")["ok"] is False


def test_fuzz_dry_run_blocks_invalid_port():
    proc = subprocess.run(
        ["lab/scripts/fuzz-dry-run", "http://127.0.0.1:99999", "I_APPROVE_BOUNDED_LOCAL_ONLY_FUZZING"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    assert data["blocked"] is True


def test_cli_smoke_rejects_invalid_args(capsys):
    assert cli.main(["smoke", "--seq-len", "0"]) == 1
    assert "--seq-len" in capsys.readouterr().err
    assert cli.main(["smoke", "--dim", "130", "--heads", "4"]) == 1
    assert "divisible" in capsys.readouterr().err


def test_pipeline_runner_validation_and_error_reporting(tmp_path):
    runner = PipelineRunner(AgentRegistry())

    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    assert runner.run_pipeline(str(empty_yaml)) == []

    bad_root = tmp_path / "bad_root.yaml"
    bad_root.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        runner.run_pipeline(str(bad_root))

    missing_agent = tmp_path / "missing_agent.yaml"
    missing_agent.write_text(
        "steps:\n  - name: step1\n    agent: nonexistent_agent\n    args: {}\n",
        encoding="utf-8",
    )
    results = runner.run_pipeline(str(missing_agent))
    assert len(results) == 1
    assert results[0]["step"] == "step1"
    assert results[0]["success"] is False
    assert "error" in results[0]


def test_pipeline_runner_blocks_dunder_resolution():
    runner = PipelineRunner(AgentRegistry())
    resolved = runner._resolve_args({"x": "{{step1.__class__}}"}, {"step1": {"a": 1}})
    assert resolved["x"] is None


def test_glasseye_server_validation_and_endpoints():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    import glasseye_server

    client = fastapi_testclient.TestClient(glasseye_server.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    # Case-insensitive SQL detection
    r_sql = client.post(
        "/analyze",
        json={"code": "SELECT * FROM users WHERE id = {{input}}", "language": "SQL"},
    )
    assert r_sql.status_code == 200
    assert any(v["type"] == "SQL Injection" for v in r_sql.json()["vulnerabilities"])

    # Reject empty code or negative max_tokens
    assert client.post("/analyze", json={"code": ""}).status_code == 422
    assert client.post("/generate", json={"prompt": "test", "max_tokens": -5}).status_code == 422
    assert client.post("/generate", json={"prompt": "test", "temperature": 5.0}).status_code == 422

"""Tests for GlassEye /v1/readiness, security headers, and PipelineRunner validation/dry-run modes."""

from __future__ import annotations

import json

import pytest

from mythos_glasseye.pipeline_runner import PipelineRunner, main as pipeline_main
from mythos_glasseye.registry import AgentRegistry


class TestPipelineValidationAndDryRun:
    def test_validate_valid_pipeline(self, tmp_path):
        yaml_file = tmp_path / "valid.yaml"
        yaml_file.write_text(
            "steps:\n"
            "  - name: prep\n"
            "    agent: data_preparer\n"
            "    args: {}\n"
            "  - name: build\n"
            "    agent: model_builder\n"
            "    args:\n"
            "      dataset_path: '{{prep.output_path}}'\n",
            encoding="utf-8",
        )
        runner = PipelineRunner(AgentRegistry())
        report = runner.validate_pipeline(str(yaml_file))
        assert report["valid"] is True
        assert report["step_count"] == 2
        assert report["errors"] == []

        dry = runner.run_pipeline(str(yaml_file), dry_run=True)
        assert len(dry) == 2
        assert all(item["dry_run"] is True and item["success"] is True for item in dry)

    def test_validate_catches_errors(self, tmp_path):
        runner = PipelineRunner(AgentRegistry())

        # Missing file
        missing = runner.validate_pipeline(str(tmp_path / "nope.yaml"))
        assert missing["valid"] is False
        assert any("not found" in e for e in missing["errors"])

        # Duplicate names, unknown agent, dunder ref, and forward ref
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "steps:\n"
            "  - name: s1\n"
            "    agent: unknown_agent\n"
            "    args:\n"
            "      x: '{{later_step.output_path}}'\n"
            "      y: '{{s1.__class__}}'\n"
            "  - name: s1\n"
            "    agent: model_builder\n"
            "    args: {}\n",
            encoding="utf-8",
        )
        report = runner.validate_pipeline(str(bad))
        assert report["valid"] is False
        assert any("unknown agent" in e for e in report["errors"])
        assert any("Duplicate step name" in e for e in report["errors"])
        assert any("disallowed template reference" in e for e in report["errors"])
        assert any("unknown or later step" in e for e in report["errors"])

        with pytest.raises(ValueError):
            runner.run_pipeline(str(bad), dry_run=True)

    def test_cli_validate_only_and_dry_run_json(self, tmp_path, capsys):
        yaml_file = tmp_path / "ok.yaml"
        yaml_file.write_text(
            "steps:\n"
            "  - name: build\n"
            "    agent: model_builder\n"
            "    args: {}\n",
            encoding="utf-8",
        )
        assert pipeline_main([str(yaml_file), "--validate-only", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["valid"] is True
        assert payload["mode"] == "validate_only"

        assert pipeline_main([str(yaml_file), "--dry-run", "--json"]) == 0
        payload2 = json.loads(capsys.readouterr().out)
        assert payload2["valid"] is True
        assert payload2["mode"] == "dry_run"

        assert pipeline_main([str(tmp_path / "missing.yaml"), "--validate-only", "--json"]) == 1
        payload3 = json.loads(capsys.readouterr().out)
        assert payload3["valid"] is False


class TestGlassEyeReadinessAndHeaders:
    def test_readiness_and_security_headers(self, monkeypatch):
        fastapi_testclient = pytest.importorskip("fastapi.testclient")
        import glasseye_server

        monkeypatch.setattr(glasseye_server, "MODEL", {"status": "mock"})
        client = fastapi_testclient.TestClient(glasseye_server.app)

        r = client.get("/v1/readiness")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ready"
        assert data["ready"] is True
        assert data["model_state"] == "mock"
        assert "/" not in data["model_file"]
        assert "pydantic_version" in data["runtime"]
        assert "torch_version" in data["runtime"]

        # Security headers & generated X-Request-ID
        assert r.headers.get("X-Request-ID")
        assert r.headers.get("X-Content-Type-Options") == "nosniff"
        assert r.headers.get("X-Frame-Options") == "DENY"
        assert r.headers.get("Referrer-Policy") == "no-referrer"

        # X-Request-ID propagation
        r2 = client.get("/health", headers={"X-Request-ID": "glasseye-req-42"})
        assert r2.status_code == 200
        assert r2.headers.get("X-Request-ID") == "glasseye-req-42"

        # Unloaded state reports degraded
        monkeypatch.setattr(glasseye_server, "MODEL", None)
        r3 = client.get("/v1/readiness")
        assert r3.status_code == 200
        assert r3.json()["status"] == "degraded"
        assert r3.json()["model_state"] == "unloaded"

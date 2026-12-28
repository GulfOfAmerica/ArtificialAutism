import json

import pytest
from click.testing import CliRunner

import open_mythos
from mythos_glasseye.cli import cli as glasseye_cli
from mythos_glasseye.pipeline_runner import main as pipeline_main
from open_mythos.cli import main as openmythos_main


def test_release_version_matches_latest_release():
    assert open_mythos.__version__ == "0.7.0"


def test_openmythos_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        openmythos_main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "openmythos 0.7.0"


def test_glasseye_version_flag():
    result = CliRunner().invoke(glasseye_cli, ["--version"])
    assert result.exit_code == 0
    assert "0.7.0" in result.output
    assert "0.1.0" not in result.output


def test_glasseye_list_agents_json():
    result = CliRunner().invoke(glasseye_cli, ["list-agents", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["version"] == "0.7.0"
    names = [a["name"] for a in data["agents"]]
    assert names == sorted(names)
    assert "model_builder" in names
    assert all(a["description"] for a in data["agents"])


def test_glasseye_list_agents_text_still_lists_agents():
    result = CliRunner().invoke(glasseye_cli, ["list-agents"])
    assert result.exit_code == 0, result.output
    assert "Available agents" in result.output
    assert "model_builder" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["train", "--steps", "0"],
        ["train", "--steps", "-5"],
        ["train", "--batch-size", "0"],
        ["train", "--gpus", "-1"],
        ["serve", "--model", "pyproject.toml", "--port", "0"],
        ["serve", "--model", "pyproject.toml", "--port", "70000"],
        ["monitor", "--port", "65536"],
    ],
)
def test_glasseye_rejects_out_of_range_options(args):
    result = CliRunner().invoke(glasseye_cli, args)
    assert result.exit_code == 2, result.output
    assert "Invalid value" in result.output


def test_pipeline_missing_file_is_clean_error(tmp_path, capsys):
    missing = tmp_path / "nope.yaml"
    rc = pipeline_main([str(missing)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in captured.err
    assert "[ERROR] Pipeline failed" in captured.err
    assert "not found" in captured.err


def test_pipeline_missing_file_json_error(tmp_path, capsys):
    missing = tmp_path / "nope.yaml"
    rc = pipeline_main([str(missing), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    data = json.loads(captured.out)
    assert data["success"] is False
    assert data["yaml_path"] == str(missing)
    assert "not found" in data["error"]


def test_pipeline_invalid_yaml_is_clean_error(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("steps: [\n  - name: a\n", encoding="utf-8")
    rc = pipeline_main([str(bad)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in captured.err
    assert "[ERROR] Pipeline failed" in captured.err


def test_pipeline_non_mapping_root_is_clean_error(tmp_path, capsys):
    bad = tmp_path / "list.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    rc = pipeline_main([str(bad), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    data = json.loads(captured.out)
    assert data["success"] is False
    assert "mapping" in data["error"]

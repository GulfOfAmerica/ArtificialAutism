import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .registry import AgentRegistry

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Executes or validates a sequence of agent steps defined in a YAML file."""

    def __init__(self, registry: AgentRegistry):
        self.registry = registry

    def validate_pipeline(self, yaml_path: str) -> Dict[str, Any]:
        """Validate a pipeline YAML file safely without executing any agents."""
        path = Path(yaml_path)
        available_agents = sorted(self.registry.list_agents())
        errors: List[str] = []
        warnings: List[str] = []
        planned_steps: List[Dict[str, Any]] = []

        if not path.is_file():
            errors.append(f"Pipeline file not found: {yaml_path}")
            return {
                "valid": False,
                "yaml_path": str(yaml_path),
                "step_count": 0,
                "steps": [],
                "available_agents": available_agents,
                "warnings": warnings,
                "errors": errors,
            }

        try:
            with path.open("r", encoding="utf-8") as f:
                pipeline_cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            errors.append(f"Invalid YAML syntax: {exc}")
        except UnicodeDecodeError as exc:
            errors.append(f"Pipeline file is not valid UTF-8: {exc}")
            return {
                "valid": False,
                "yaml_path": str(yaml_path),
                "step_count": 0,
                "steps": [],
                "available_agents": available_agents,
                "warnings": warnings,
                "errors": errors,
            }

        if pipeline_cfg is None:
            warnings.append("Pipeline YAML is empty (0 steps)")
            return {
                "valid": True,
                "yaml_path": str(yaml_path),
                "step_count": 0,
                "steps": [],
                "available_agents": available_agents,
                "warnings": warnings,
                "errors": errors,
            }

        if not isinstance(pipeline_cfg, dict):
            errors.append("Pipeline YAML root must be a mapping")
            return {
                "valid": False,
                "yaml_path": str(yaml_path),
                "step_count": 0,
                "steps": [],
                "available_agents": available_agents,
                "warnings": warnings,
                "errors": errors,
            }

        steps = pipeline_cfg.get("steps", [])
        if not isinstance(steps, list):
            errors.append("Pipeline 'steps' field must be a list")
            return {
                "valid": False,
                "yaml_path": str(yaml_path),
                "step_count": 0,
                "steps": [],
                "available_agents": available_agents,
                "warnings": warnings,
                "errors": errors,
            }

        seen_names: set[str] = set()
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                errors.append(f"Step #{idx + 1} must be a mapping")
                continue

            name = step.get("name")
            agent_name = step.get("agent")
            args = step.get("args", {})

            if not name or not isinstance(name, str):
                errors.append(f"Step #{idx + 1} is missing a valid string 'name'")
            elif name in seen_names:
                errors.append(f"Duplicate step name: '{name}'")

            if not agent_name or not isinstance(agent_name, str):
                errors.append(f"Step '{name or idx + 1}' is missing a valid string 'agent'")
            elif agent_name not in available_agents:
                errors.append(
                    f"Step '{name or idx + 1}' references unknown agent '{agent_name}'"
                )

            if not isinstance(args, dict):
                errors.append(f"Step '{name or idx + 1}' args must be a mapping")
                args_keys: List[str] = []
            else:
                args_keys = sorted(args.keys())
                for arg_k, arg_v in args.items():
                    if isinstance(arg_v, str) and arg_v.startswith("{{") and arg_v.endswith("}}"):
                        ref = arg_v[2:-2].strip()
                        parts = ref.split(".")
                        if any(not p or p.startswith("_") for p in parts):
                            errors.append(
                                f"Step '{name or idx + 1}' arg '{arg_k}' has disallowed template reference '{arg_v}'"
                            )
                        elif parts[0] not in seen_names:
                            errors.append(
                                f"Step '{name or idx + 1}' arg '{arg_k}' references unknown or later step '{parts[0]}'"
                            )

            if isinstance(name, str) and name:
                seen_names.add(name)

            planned_steps.append(
                {
                    "index": idx + 1,
                    "name": name,
                    "agent": agent_name,
                    "arg_keys": args_keys,
                }
            )

        if not steps:
            warnings.append("Pipeline contains no steps")

        return {
            "valid": len(errors) == 0,
            "yaml_path": str(yaml_path),
            "step_count": len(planned_steps),
            "steps": planned_steps,
            "available_agents": available_agents,
            "warnings": warnings,
            "errors": errors,
        }

    def run_pipeline(self, yaml_path: str, dry_run: bool = False) -> List[Dict[str, Any]]:
        if dry_run:
            report = self.validate_pipeline(yaml_path)
            if not report["valid"]:
                raise ValueError("; ".join(report["errors"]))
            return [
                {
                    "step": s["name"],
                    "agent": s["agent"],
                    "dry_run": True,
                    "success": True,
                    "output_path": None,
                    "metadata": {"arg_keys": s["arg_keys"]},
                }
                for s in report["steps"]
            ]

        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Pipeline file not found: {yaml_path}")

        with path.open("r", encoding="utf-8") as f:
            pipeline_cfg = yaml.safe_load(f)

        if pipeline_cfg is None:
            return []
        if not isinstance(pipeline_cfg, dict):
            raise ValueError("Pipeline YAML root must be a mapping")

        steps = pipeline_cfg.get("steps", [])
        if not isinstance(steps, list):
            raise ValueError("Pipeline 'steps' field must be a list")

        results: List[Dict[str, Any]] = []
        context: Dict[str, Any] = {}

        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("Each pipeline step must be a mapping")
            name = step.get("name")
            agent_name = step.get("agent")
            args = step.get("args", {})
            if not name or not agent_name:
                raise ValueError("Each pipeline step must define 'name' and 'agent'")
            if not isinstance(args, dict):
                raise ValueError(f"Step '{name}' args must be a mapping")

            resolved_args = self._resolve_args(args, context)
            logger.info("Executing step '%s' using agent '%s'", name, agent_name)

            try:
                agent = self.registry.get(agent_name)
                result = agent.run(**resolved_args)

                results.append(
                    {
                        "step": name,
                        "success": result.success,
                        "output_path": str(result.output_path) if result.output_path else None,
                        "metadata": result.metadata,
                    }
                )

                context[name] = {
                    "success": result.success,
                    "output_path": result.output_path,
                    **result.metadata,
                }

                if not result.success:
                    logger.error("Step '%s' failed. Aborting pipeline.", name)
                    break

            except Exception as exc:
                logger.error("Error in step '%s': %s", name, exc)
                results.append(
                    {
                        "step": name,
                        "success": False,
                        "output_path": None,
                        "metadata": {},
                        "error": str(exc),
                    }
                )
                break

        return results

    def _resolve_args(self, args: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        resolved: Dict[str, Any] = {}
        for k, v in args.items():
            if isinstance(v, str) and v.startswith("{{") and v.endswith("}}"):
                ref_path = v[2:-2].strip()
                parts = ref_path.split(".")
                val: Any = context
                for part in parts:
                    if not part or part.startswith("_"):
                        val = None
                        break
                    if isinstance(val, dict):
                        val = val.get(part)
                    else:
                        val = getattr(val, part, None)
                resolved[k] = val
            else:
                resolved[k] = v
        return resolved


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline_runner",
        description="Validate or execute a Mythos GlassEye YAML agent pipeline",
    )
    parser.add_argument("pipeline_yaml", help="Path to the pipeline YAML file")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate pipeline schema, agents, and template references without running any steps",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the planned execution steps without executing any agents",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON output",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    runner = PipelineRunner(AgentRegistry())

    if args.validate_only or args.dry_run:
        report = runner.validate_pipeline(args.pipeline_yaml)
        report["mode"] = "dry_run" if args.dry_run else "validate_only"
        if args.json_output:
            print(json.dumps(report, indent=2))
        else:
            status = "VALID" if report["valid"] else "INVALID"
            print(f"[{status}] {report['yaml_path']} ({report['step_count']} step(s))")
            for step in report["steps"]:
                print(f"  {step['index']}. {step['name']} -> {step['agent']}")
            for err in report["errors"]:
                print(f"  [ERROR] {err}")
            for warn in report["warnings"]:
                print(f"  [WARN]  {warn}")
        return 0 if report["valid"] else 1

    try:
        results = runner.run_pipeline(args.pipeline_yaml)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        message = str(exc).strip() or exc.__class__.__name__
        if args.json_output:
            print(json.dumps({"success": False, "yaml_path": args.pipeline_yaml, "error": message}, indent=2))
        else:
            print(f"[ERROR] Pipeline failed: {message}", file=sys.stderr)
        return 2
    if args.json_output:
        print(json.dumps(results, indent=2))
    else:
        print(f"Running pipeline: {args.pipeline_yaml}")
        print("\nPipeline Results:")
        print(json.dumps(results, indent=2))
    return 0 if all(r.get("success") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

import logging
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .registry import AgentRegistry

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Executes a sequence of agent steps defined in a YAML file."""

    def __init__(self, registry: AgentRegistry):
        self.registry = registry

    def run_pipeline(self, yaml_path: str) -> List[Dict[str, Any]]:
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

import logging
import time
import re
from pathlib import Path
from typing import Dict, Any, Optional

from .base import BaseAgent, Result

logger = logging.getLogger(__name__)

class MonitorAgent(BaseAgent):
    """Agent that monitors training logs and extracts metrics."""

    class Config(BaseAgent.Config):
        log_path: Optional[str] = None
        log_dir: Optional[str] = None
        interval: int = 5
        parse_metrics: bool = True

    def run(self, **kwargs) -> Result:
        cfg = self.validate(**kwargs)
        
        requested = cfg.log_path or cfg.log_dir or "training.log"
        log_file = Path(requested)
        if log_file.is_dir():
            # A log directory (e.g. "glasseye monitor --log-dir artifacts/runs"):
            # prefer training.log, otherwise use the most recently modified *.log file.
            candidate = log_file / "training.log"
            if candidate.is_file():
                log_file = candidate
            else:
                logs = sorted(
                    (p for p in log_file.glob("*.log") if p.is_file()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if not logs:
                    return Result(
                        success=False,
                        metadata={"error": f"No .log files found in log directory: {requested}"},
                    )
                log_file = logs[0]
        elif not log_file.exists():
            return Result(success=False, metadata={"error": f"Log file not found: {requested}"})

        logger.info(f"Monitoring log: {log_file}")

        try:
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
                last_lines = lines[-20:] # Read a bit more to ensure we catch a metric line
            
            metadata: Dict[str, Any] = {
                "last_update": time.ctime(),
                "recent_logs": last_lines[-5:] # Keep last 5 lines for context
            }
            if str(log_file) != str(requested):
                metadata["log_file"] = str(log_file)
            
            if cfg.parse_metrics and lines:
                # Regex to match: step   1000/3000 | loss 4.5678 | gnorm 1.23 | lr 3.00e-04
                metrics_pattern = re.compile(
                    r"step\s+(?P<step>\d+)/\d+\s+\|\s+loss\s+(?P<loss>[\d.]+)\s+\|\s+gnorm\s+(?P<gnorm>[\d.]+)\s+\|\s+lr\s+(?P<lr>[\de.-]+)"
                )
                
                # Search backwards for the latest metric line
                for line in reversed(last_lines):
                    match = metrics_pattern.search(line)
                    if match:
                        metrics = match.groupdict()
                        metadata["metrics"] = {
                            "step": int(metrics["step"]),
                            "loss": float(metrics["loss"]),
                            "gnorm": float(metrics["gnorm"]),
                            "lr": float(metrics["lr"])
                        }
                        
                        # Add a health warning if loss is NaN or too high
                        if metadata["metrics"]["loss"] > 15.0 or metadata["metrics"]["loss"] != metadata["metrics"]["loss"]: # NaN check
                            metadata["health_warning"] = "Loss is abnormally high or NaN!"
                            
                        break
                
                if "metrics" not in metadata:
                    metadata["status"] = "No recent metrics found in logs."
            
            return Result(success=True, metadata=metadata)
            
        except Exception as e:
            return Result(success=False, metadata={"error": str(e)})

#!/usr/bin/env python3
"""
GlassEye Pentesting Agent - FastAPI Server
Provides AI-powered security analysis for pentesting workflows
"""

import os
import platform
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import pydantic
import torch
import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

app = FastAPI(
    title="GlassEye Pentesting Agent",
    description="AI-powered security analysis API",
    version="1.0.0"
)


@app.middleware("http")
async def add_request_id_and_security_headers(request: Request, call_next):
    """Propagate X-Request-ID and attach baseline security headers."""
    req_id = (request.headers.get("X-Request-ID") or "").strip()[:128] or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response

# Model loaded at startup
MODEL = None
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "openmythos_0ai_cpu_dev.pt"
MODEL_PATH = os.environ.get("GLASSEYE_MODEL_PATH", str(DEFAULT_MODEL_PATH))

class AnalyzeRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=50000)
    language: Optional[str] = Field(default="python", max_length=64)
    context: Optional[str] = Field(default=None, max_length=2000)

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_tokens: int = Field(default=200, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

class HealthResponse(BaseModel):
    status: str
    model: str
    params: int
    device: str

@app.on_event("startup")
async def load_model():
    """Load model at startup"""
    global MODEL
    try:
        MODEL = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        print(f"✅ Model loaded: {MODEL_PATH}")
    except Exception as e:
        print(f"⚠️  Could not load model: {e}")
        MODEL = {"status": "mock", "note": "Model loaded in mock mode"}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model": "openmythos_tiny",
        "params": 493962,
        "device": "cpu"
    }


def _model_state() -> str:
    if MODEL is None:
        return "unloaded"
    if isinstance(MODEL, dict) and MODEL.get("status") == "mock":
        return "mock"
    return "loaded"


@app.get("/v1/readiness")
async def readiness_check() -> Dict[str, Any]:
    """Structured readiness endpoint reporting model state and runtime health."""
    state = _model_state()
    model_path = Path(MODEL_PATH)
    return {
        "status": "ready" if state in ("loaded", "mock") else "degraded",
        "ready": state in ("loaded", "mock"),
        "version": app.version,
        "model_state": state,
        "model_file": model_path.name,
        "model_file_exists": model_path.is_file(),
        "runtime": {
            "python_version": platform.python_version(),
            "pydantic_version": getattr(pydantic, "__version__", "unknown"),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
    }

@app.post("/analyze")
async def analyze_code(request: AnalyzeRequest):
    """
    Analyze code for security vulnerabilities
    
    Example:
    ```json
    {
      "code": "SELECT * FROM users WHERE id = {{input}}",
      "language": "sql",
      "context": "API authentication"
    }
    ```
    """
    # Security analysis logic (simplified for demo)
    vulnerabilities = []
    
    # SQL Injection detection
    normalized_lang = (request.language or "python").strip().lower()
    if normalized_lang == "sql":
        if "{{" in request.code or "?" not in request.code:
            vulnerabilities.append({
                "type": "SQL Injection",
                "severity": "HIGH",
                "description": "Potential SQL injection - user input not parameterized",
                "recommendation": "Use prepared statements with parameter binding"
            })
    
    # Command injection
    if "eval(" in request.code or "exec(" in request.code:
        vulnerabilities.append({
            "type": "Command Injection",
            "severity": "CRITICAL",
            "description": "Dangerous function eval()/exec() allows arbitrary code execution",
            "recommendation": "Never use eval/exec with user input"
        })
    
    # IDOR patterns
    if "/users/{" in request.code or "/accounts/{" in request.code:
        vulnerabilities.append({
            "type": "Potential IDOR",
            "severity": "MEDIUM",
            "description": "Direct object reference - verify authorization checks",
            "recommendation": "Ensure user can only access their own resources"
        })
    
    return {
        "analysis": {
            "code": request.code,
            "language": request.language,
            "context": request.context
        },
        "vulnerabilities": vulnerabilities,
        "risk_score": min(100, len(vulnerabilities) * 25),
        "summary": f"Found {len(vulnerabilities)} potential vulnerabilities" if vulnerabilities else "No obvious vulnerabilities detected"
    }

@app.post("/generate")
async def generate_text(request: GenerateRequest):
    """
    Generate security-related text (exploits, reports, etc.)
    
    Example:
    ```json
    {
      "prompt": "Generate SQL injection payload for MySQL",
      "max_tokens": 200
    }
    ```
    """
    # Template-based generation (simplified)
    templates = {
        "sql injection": [
            "' OR '1'='1' --",
            "' UNION SELECT NULL,NULL,NULL--",
            "admin' --",
            "' AND 1=CONVERT(int, (SELECT @@version))--"
        ],
        "xss": [
            "<script>alert(document.domain)</script>",
            "<img src=x onerror=alert(1)>",
            "javascript:alert(1)",
            "<svg onload=alert(1)>"
        ],
        "idor": [
            "Try incrementing/decrementing ID parameters",
            "Test with IDs: 1, 100, 999, admin, test",
            "Check for UUID enumeration",
            "Look for predictable patterns"
        ]
    }
    
    prompt_lower = request.prompt.lower()
    
    # Match template
    response_text = ""
    if "sql" in prompt_lower or "injection" in prompt_lower:
        response_text = "SQL Injection Payloads:\n\n" + "\n".join(templates["sql injection"])
    elif "xss" in prompt_lower or "cross-site" in prompt_lower:
        response_text = "XSS Payloads:\n\n" + "\n".join(templates["xss"])
    elif "idor" in prompt_lower:
        response_text = "IDOR Testing Strategy:\n\n" + "\n".join(templates["idor"])
    elif "report" in prompt_lower or "hackerone" in prompt_lower:
        response_text = """
# Vulnerability Report Template

## Title
[Concise vulnerability description]

## Severity
[Critical/High/Medium/Low]

## Description
[Detailed explanation of the vulnerability]

## Steps to Reproduce
1. [First step]
2. [Second step]
3. [Third step]

## Impact
[What an attacker can do with this vulnerability]

## Remediation
[How to fix the vulnerability]

## Proof of Concept
```
[Code or curl command demonstrating the vulnerability]
```
"""
    else:
        response_text = f"Processing prompt: {request.prompt}\n\n[Generated content would appear here based on the AI model inference]"
    
    return {
        "prompt": request.prompt,
        "generated_text": response_text[:request.max_tokens * 4],  # Rough char limit
        "tokens_used": min(len(response_text) // 4, request.max_tokens),
        "model": "openmythos_tiny"
    }

@app.get("/agents")
async def list_agents():
    """List available security agents"""
    return {
        "agents": [
            {
                "name": "security_auditor",
                "description": "Analyzes code for security vulnerabilities",
                "capabilities": ["sql_injection", "xss", "command_injection", "idor"]
            },
            {
                "name": "exploit_generator",
                "description": "Generates proof-of-concept exploits",
                "capabilities": ["payloads", "scripts", "automation"]
            },
            {
                "name": "report_writer",
                "description": "Writes HackerOne vulnerability reports",
                "capabilities": ["markdown", "structured", "evidence"]
            }
        ]
    }

@app.get("/")
async def root():
    """API documentation"""
    return {
        "name": "GlassEye Pentesting Agent API",
        "version": "1.0.0",
        "endpoints": {
            "GET /health": "Health check",
            "GET /v1/readiness": "Structured readiness diagnostics",
            "GET /agents": "List available agents",
            "POST /analyze": "Analyze code for vulnerabilities",
            "POST /generate": "Generate security content"
        },
        "docs": "/docs",
        "model": {
            "name": "openmythos_tiny",
            "params": 493962,
            "device": "cpu"
        }
    }

if __name__ == "__main__":
    print("🚀 Starting GlassEye Pentesting Agent Server...")
    print("📡 Server URL: http://localhost:5000")
    print("📚 API Docs: http://localhost:5000/docs")
    print("✅ Model: OpenMythos (tiny, 493K params)")
    print("")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=5000,
        log_level="info"
    )

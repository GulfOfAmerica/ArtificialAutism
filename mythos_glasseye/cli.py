"""
Glasseye CLI - User-friendly command-line interface

Usage:
    glasseye build --size tiny --device cpu
    glasseye train --dataset fineweb-edu --steps 1000
    glasseye serve --model artifacts/model.pt --port 5000
    glasseye monitor --log-dir artifacts/runs
"""

import json
import shutil

import click
import logging
from pathlib import Path

from open_mythos import __version__ as RELEASE_VERSION

from mythos_glasseye.registry import AgentRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version=RELEASE_VERSION, prog_name="glasseye")
def cli():
    """Mythos Glasseye - Agent-driven AI pipeline"""
    pass


@cli.command()
@click.option("--size", type=click.Choice(["tiny", "1b", "3b"]), default="tiny", help="Model size")
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cpu", help="Device to build for")
@click.option("--output", "-o", type=click.Path(), help="Output path for checkpoint")
@click.option("--force", is_flag=True, help="Overwrite --output if it already exists")
def build(size, device, output, force):
    """Build a Mythos Glasseye model checkpoint"""
    click.echo(f"🔨 Building {size} model for {device}...")
    
    registry = AgentRegistry()
    builder = registry.get("model_builder")
    
    result = builder.run(
        model_name=f"glasseye-{size}",
        config={"size": size},
        device=device
    )
    
    if result.success:
        checkpoint = Path(result.output_path) if result.output_path else None
        if output:
            dest = Path(output)
            if dest.is_dir():
                click.echo(f"❌ Output path is a directory: {dest}")
                raise click.Abort()
            if checkpoint is None or not checkpoint.is_file():
                click.echo(f"❌ Build reported no checkpoint to copy to {dest}")
                raise click.Abort()
            same = dest.exists() and dest.resolve() == checkpoint.resolve()
            if dest.exists() and not same and not force:
                click.echo(f"❌ Output already exists: {dest} (use --force to overwrite)")
                raise click.Abort()
            if not same:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(checkpoint, dest)
                except OSError as exc:
                    click.echo(f"❌ Could not write checkpoint to {dest}: {exc}")
                    raise click.Abort()
            checkpoint = dest
        click.echo(f"✅ Model built successfully!")
        click.echo(f"📦 Checkpoint: {checkpoint if output else result.output_path}")
        if result.metadata:
            click.echo(f"📊 Metadata: {result.metadata}")
    else:
        click.echo(f"❌ Build failed: {result.metadata.get('error')}")
        raise click.Abort()


@cli.command()
@click.option("--dataset", default="HuggingFaceFW/fineweb-edu", help="Dataset source")
@click.option("--steps", type=click.IntRange(min=1), default=1000, help="Training steps")
@click.option("--batch-size", type=click.IntRange(min=1), default=4, help="Batch size")
@click.option("--gpus", type=click.IntRange(min=0), default=1, help="Number of GPUs")
@click.option("--ddp", is_flag=True, help="Use DDP for multi-GPU")
def train(dataset, steps, batch_size, gpus, ddp):
    """Train/fine-tune a Mythos Glasseye model"""
    click.echo(f"🚂 Starting training...")
    click.echo(f"  Dataset: {dataset}")
    click.echo(f"  Steps: {steps}")
    click.echo(f"  Batch size: {batch_size}")
    
    registry = AgentRegistry()
    trainer = registry.get("trainer")
    
    result = trainer.run(
        max_steps=steps,
        batch_size=batch_size,
        num_gpus=gpus,
        use_ddp=ddp
    )
    
    if result.success:
        click.echo(f"✅ Training started!")
        click.echo(f"📊 Status: {result.metadata.get('status', 'running')}")
    else:
        click.echo(f"❌ Training failed: {result.metadata.get('error')}")
        raise click.Abort()


@cli.command()
@click.option("--model", "-m", required=True, type=click.Path(exists=True), help="Model checkpoint path")
@click.option("--port", "-p", type=click.IntRange(1, 65535), default=5000, help="Port to serve on")
@click.option("--mode", type=click.Choice(["docker", "fastapi"]), default="fastapi", help="Deployment mode")
def serve(model, port, mode):
    """Deploy inference endpoint"""
    click.echo(f"🚀 Deploying model...")
    click.echo(f"  Model: {model}")
    click.echo(f"  Port: {port}")
    click.echo(f"  Mode: {mode}")
    
    registry = AgentRegistry()
    deployer = registry.get("deployer")
    
    result = deployer.run(
        model_path=model,
        port=port,
        mode=mode
    )
    
    if result.success:
        click.echo(f"✅ Deployment successful!")
        click.echo(f"🌐 Endpoint: {result.metadata.get('endpoint')}")
        if mode == "fastapi":
            click.echo(f"\n📝 To start server, run:")
            click.echo(f"   {result.metadata.get('command')}")
    else:
        click.echo(f"❌ Deployment failed: {result.metadata.get('error')}")
        raise click.Abort()


@cli.command()
@click.option("--log-dir", default="artifacts/runs", help="TensorBoard log directory")
@click.option("--port", type=click.IntRange(1, 65535), default=6006, help="Port for TensorBoard")
def monitor(log_dir, port):
    """Start TensorBoard monitoring"""
    click.echo(f"📊 Starting TensorBoard...")
    
    registry = AgentRegistry()
    monitor_agent = registry.get("monitor")
    
    result = monitor_agent.run(
        log_dir=log_dir,
        port=port
    )
    
    if result.success:
        click.echo(f"✅ TensorBoard running!")
        click.echo(f"🌐 URL: {result.metadata.get('url')}")
        click.echo(f"📂 Logs: {result.metadata.get('log_dir')}")
        click.echo(f"\n⚠️  Keep this terminal open to keep TensorBoard running")
    else:
        click.echo(f"❌ Monitor failed: {result.metadata.get('error')}")
        raise click.Abort()


@cli.command()
@click.option("--source", default="HuggingFaceFW/fineweb-edu", help="Dataset source")
@click.option("--subset", default="sample-10BT", help="Dataset subset")
def prepare(source, subset):
    """Prepare dataset for training"""
    click.echo(f"📦 Preparing dataset...")
    click.echo(f"  Source: {source}")
    click.echo(f"  Subset: {subset}")
    
    registry = AgentRegistry()
    preparer = registry.get("data_preparer")
    
    result = preparer.run(
        source=source,
        subset=subset
    )
    
    if result.success:
        click.echo(f"✅ Dataset ready!")
        click.echo(f"📊 Features: {result.metadata.get('features', 'N/A')}")
    else:
        click.echo(f"❌ Preparation failed: {result.metadata.get('error')}")
        raise click.Abort()


@cli.command()
@click.option("--json", "json_output", is_flag=True, help="Emit the agent list as JSON")
def list_agents(json_output):
    """List all available agents"""
    registry = AgentRegistry()
    agents = registry.list_agents()

    entries = []
    for name, agent_cls in sorted(agents.items()):
        doc = agent_cls.__doc__ or "No description"
        doc_first_line = doc.split("\n")[0].strip()
        entries.append({"name": name, "description": doc_first_line})

    if json_output:
        click.echo(json.dumps({"version": RELEASE_VERSION, "agents": entries}, indent=2))
        return

    click.echo("📋 Available agents:\n")
    for entry in entries:
        click.echo(f"  • {entry['name']}: {entry['description']}")


if __name__ == "__main__":
    cli()

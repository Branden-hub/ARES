"""CLI extension exposing runtime health checks."""

from __future__ import annotations

from typing import Optional

import click

from . import register_cli_plugin


@register_cli_plugin(name="health", description="Inspect plugin health and discovery errors from the CLI.")
def register_health_commands(cli: click.Group) -> None:
    """Register the ``health`` command on the primary CLI group."""

    @cli.command("health", help="Display solver health status for active plugins.")
    @click.option("--plugin", "plugin_key", help="Filter output to a single plugin.")
    @click.option("--json/--no-json", "json_output", default=True, help="Emit structured JSON output.")
    @click.pass_context
    def health_command(ctx: click.Context, plugin_key: Optional[str], json_output: bool) -> None:
        """Render plugin health metrics with optional filtering."""

        context = ctx.obj
        if context is None or not hasattr(context, "ensure_engine"):
            raise click.ClickException("ARES CLI context is not initialised.")
        engine = context.ensure_engine()
        health = engine.health()
        if plugin_key:
            filtered = {plugin_key: health.get(plugin_key, {"status": "unknown"})}
        else:
            filtered = health
        payload = {
            "health": filtered,
            "discovery_errors": getattr(engine, "discovery_errors", {}),
            "plugin_errors": getattr(engine, "plugin_errors", {}),
        }
        if json_output:
            import json

            click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            for key, status in filtered.items():
                click.echo(f"{key}: {status}")

"""CLI for SyncFlow STT transcription service.

This module provides a hybrid CLI that uses Typer for configuration
validation and user interaction, while delegating worker execution
to LiveKit's built-in CLI (worker mode) or running explicitly (explicit mode).
"""

import asyncio
import logging
import signal
import sys
from pathlib import Path

import typer
from livekit import agents
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from .agent import TranscriptionAgent, create_entrypoint
from .config import AppConfig, SyncFlowConfig, load_config
from .preview_server import PreviewServer
from .syncflow_agent import SyncFlowAgentRunner
from .syncflow_service import SyncFlowService

app = typer.Typer(
    name="syncflow-stt",
    help="LiveKit Speech-to-Text transcription service with NVIDIA Riva",
    add_completion=False,
)

console = Console()


def _load_and_validate_config(env_file: str) -> AppConfig | None:
    """Load and validate configuration, returning None on error."""
    env_path = Path(env_file)

    if not env_path.exists():
        console.print(f"[red]Error:[/red] Environment file not found: {env_file}")
        return None

    try:
        config = load_config(env_file)
        return config
    except ValidationError as e:
        console.print("[red]Configuration validation failed:[/red]")
        for error in e.errors():
            field = ".".join(str(loc) for loc in error["loc"])
            console.print(f"  - {field}: {error['msg']}")
        return None


def _apply_overrides(
    config: AppConfig,
    participants: str | None = None,
    room: str | None = None,
) -> AppConfig:
    """Apply CLI overrides to config."""
    overrides = {}
    if participants:
        overrides["participants"] = participants
    if room:
        overrides["room"] = room

    if overrides:
        return AppConfig(**{**config.model_dump(), **overrides})
    return config


def _setup_logging(log_level: str) -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


@app.command()
def start(
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    participants: str | None = typer.Option(
        None,
        "--participants",
        "-p",
        help="Override PARTICIPANTS env var (comma-separated identities)",
    ),
    room: str | None = typer.Option(
        None,
        "--room",
        "-r",
        help="Room name to join directly (explicit mode). If not set, runs in worker mode.",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
) -> None:
    """Start the STT transcription agent.

    Two modes are supported:

    - Worker mode (default): Agent registers with LiveKit and waits for job dispatch.
      Rooms are created externally and the agent is assigned to them.

    - Explicit mode (--room): Agent joins a specific room directly.
      Use this when you want to transcribe a specific, known room.
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    # Apply CLI overrides
    config = _apply_overrides(config, participants, room)

    # Validate participants list
    participant_list = config.get_participant_list()
    if not participant_list:
        console.print(
            "[red]Error:[/red] No participants specified. "
            "Set PARTICIPANTS env var or use --participants flag."
        )
        raise typer.Exit(1)

    # Determine mode - use CLI room override first, then config
    room_name = room if room else (config.room.strip() if config.room else None)
    is_explicit_mode = bool(room_name)

    console.print("[green]Configuration loaded successfully[/green]")
    console.print(f"  Mode: {'Explicit (direct room join)' if is_explicit_mode else 'Worker (job dispatch)'}")
    console.print(f"  LiveKit URL: {config.livekit_url}")
    servers = config.get_riva_server_list()
    if len(servers) > 1:
        console.print(f"  Riva Servers: {', '.join(servers)} (round-robin, {len(servers)} servers)")
    else:
        console.print(f"  Riva Server: {servers[0]}")
    console.print(f"  Language: {config.riva_language_code}")
    console.print(f"  Participants: {', '.join(participant_list)}")
    if is_explicit_mode:
        console.print(f"  Room: {room_name}")
    console.print()

    if is_explicit_mode:
        # Explicit mode: join room directly
        _setup_logging(log_level)
        console.print(f"[cyan]Joining room '{room_name}' directly...[/cyan]")
        _run_explicit_mode(config, room_name)
    else:
        # Worker mode: use LiveKit CLI
        entrypoint = create_entrypoint(config)

        # Clean sys.argv for LiveKit CLI - remove our custom flags
        # LiveKit CLI expects: script_name [start|dev|...] [livekit options]
        clean_argv = [sys.argv[0], "start", "--log-level", log_level]
        sys.argv = clean_argv

        console.print("[cyan]Starting LiveKit worker...[/cyan]")

        agents.cli.run_app(
            agents.WorkerOptions(
                entrypoint_fnc=entrypoint,
            )
        )


def _run_explicit_mode(config: AppConfig, room_name: str) -> None:
    """Run the agent in explicit mode (direct room join)."""
    agent = TranscriptionAgent(config)

    async def run() -> None:
        # Handle graceful shutdown
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def signal_handler() -> None:
            console.print("\n[yellow]Shutting down...[/yellow]")
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, signal_handler)

        # Run agent with cancellation support
        agent_task = asyncio.create_task(agent.run_explicit(room_name))

        # Wait for either agent completion or stop signal
        _, pending = await asyncio.wait(
            [agent_task, asyncio.create_task(stop_event.wait())],
            return_when=asyncio.FIRST_COMPLETED,
        )

        # Cancel pending tasks
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


@app.command("listen-session")
def listen_session(
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    participants: str | None = typer.Option(
        None,
        "--participants",
        "-p",
        help="Override PARTICIPANTS env var (comma-separated identities)",
    ),
    device_name: str | None = typer.Option(
        None,
        "--device-name",
        "-d",
        help="Override SYNCFLOW_DEVICE_NAME env var",
    ),
    device_group: str | None = typer.Option(
        None,
        "--device-group",
        "-g",
        help="Override SYNCFLOW_DEVICE_GROUP env var",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
) -> None:
    """Start STT agent in SyncFlow service mode with RabbitMQ.

    This mode:
    1. Registers as a device with SyncFlow API on startup
    2. Listens to RabbitMQ for session notifications
    3. Generates tokens via SyncFlow API for each session
    4. Spawns transcription agents for active sessions
    5. Cleans up (deletes device) on shutdown

    Requires SYNCFLOW_* and RABBITMQ_URL environment variables.
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    # Apply CLI overrides
    overrides: dict[str, str] = {}
    if participants:
        overrides["participants"] = participants
    if device_name:
        overrides["syncflow_device_name"] = device_name
    if device_group:
        overrides["syncflow_device_group"] = device_group

    if overrides:
        config = AppConfig(**{**config.model_dump(), **overrides})

    # Get SyncFlow config
    syncflow_config = config.get_syncflow_config()
    if syncflow_config is None:
        console.print(
            "[red]Error:[/red] SyncFlow configuration incomplete. "
            "Set SYNCFLOW_SERVER_URL, SYNCFLOW_PROJECT_ID, SYNCFLOW_API_KEY, "
            "SYNCFLOW_API_SECRET, and RABBITMQ_URL environment variables."
        )
        raise typer.Exit(1)

    # Validate participants list
    participant_list = config.get_participant_list()
    if not participant_list:
        console.print(
            "[red]Error:[/red] No participants specified. "
            "Set PARTICIPANTS env var or use --participants flag."
        )
        raise typer.Exit(1)

    _setup_logging(log_level)

    console.print("[green]Configuration loaded successfully[/green]")
    console.print("  Mode: SyncFlow Service (RabbitMQ)")
    console.print(f"  SyncFlow Server: {syncflow_config.server_url}")
    console.print(f"  Device Name: {syncflow_config.device_name}")
    console.print(f"  Device Group: {syncflow_config.device_group}")
    servers = config.get_riva_server_list()
    if len(servers) > 1:
        console.print(f"  Riva Servers: {', '.join(servers)} (round-robin, {len(servers)} servers)")
    else:
        console.print(f"  Riva Server: {servers[0]}")
    console.print(f"  Language: {config.riva_language_code}")
    console.print(f"  Participants: {', '.join(participant_list)}")
    console.print()

    console.print("[cyan]Starting SyncFlow service...[/cyan]")
    _run_syncflow_mode(config, syncflow_config)


def _run_syncflow_mode(config: AppConfig, syncflow_config: SyncFlowConfig) -> None:
    """Run the agent in SyncFlow service mode (RabbitMQ listening)."""

    # Create agent runner
    agent_runner = SyncFlowAgentRunner(config)

    # Create agent factory function
    async def agent_factory(token: str, livekit_url: str, room_name: str) -> None:
        await agent_runner.run_with_token(token, livekit_url, room_name)

    # Create service
    service = SyncFlowService(
        syncflow_config=syncflow_config,
        app_config=config,
        agent_factory=agent_factory,
    )

    async def run() -> None:
        # Handle graceful shutdown
        loop = asyncio.get_running_loop()

        def signal_handler() -> None:
            console.print("\n[yellow]Shutting down SyncFlow service...[/yellow]")
            service.request_shutdown()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, signal_handler)

        await service.start()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


@app.command("preview-transcript")
def preview_transcript(
    session_id: str = typer.Option(
        ...,
        "--session-id",
        "-s",
        help="SyncFlow session ID to preview transcripts for",
    ),
    port: int = typer.Option(
        8080,
        "--port",
        "-p",
        help="Port for the preview server",
    ),
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Don't automatically open browser",
    ),
) -> None:
    """Preview live transcripts in a web browser.

    Starts a local HTTP server that serves a real-time transcript viewer.
    The viewer connects to LiveKit via the browser and displays transcripts
    from all participants in a tabbed interface.

    Requires SYNCFLOW_* environment variables.
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    # Get SyncFlow config
    syncflow_config = config.get_syncflow_config()
    if syncflow_config is None:
        console.print(
            "[red]Error:[/red] SyncFlow configuration incomplete. "
            "Set SYNCFLOW_SERVER_URL, SYNCFLOW_PROJECT_ID, SYNCFLOW_API_KEY, "
            "and SYNCFLOW_API_SECRET environment variables."
        )
        raise typer.Exit(1)

    _setup_logging(log_level)

    console.print("[green]Configuration loaded successfully[/green]")
    console.print(f"  SyncFlow Server: {syncflow_config.server_url}")
    console.print(f"  Session ID: {session_id}")
    console.print(f"  Preview Port: {port}")
    console.print()

    console.print("[cyan]Starting transcript preview server...[/cyan]")
    _run_preview_server(syncflow_config, session_id, port, no_browser)


def _run_preview_server(
    syncflow_config: SyncFlowConfig,
    session_id: str,
    port: int,
    no_browser: bool,
) -> None:
    """Run the preview server."""
    import webbrowser

    server = PreviewServer(
        syncflow_config=syncflow_config,
        session_id=session_id,
        port=port,
    )

    async def run() -> None:
        # Handle graceful shutdown
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def signal_handler() -> None:
            console.print("\n[yellow]Shutting down preview server...[/yellow]")
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, signal_handler)

        await server.start()

        # Open browser
        if not no_browser:
            url = f"http://localhost:{port}"
            console.print(f"[green]Opening browser: {url}[/green]")
            webbrowser.open(url)

        # Wait for shutdown signal
        await stop_event.wait()
        await server.stop()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


@app.command()
def validate(
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
) -> None:
    """Validate environment configuration without starting the worker.

    Use this to verify your configuration is correct before starting.
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    # LiveKit settings
    table.add_row("LiveKit URL", config.livekit_url)
    table.add_row("LiveKit API Key", f"{config.livekit_api_key[:8]}..." if len(config.livekit_api_key) > 8 else "***")
    table.add_row("LiveKit API Secret", "***")

    # Room settings
    room_name = config.room.strip() if config.room else None
    table.add_row(
        "Room",
        room_name if room_name else "[dim]Not set (worker mode)[/dim]",
    )
    table.add_row(
        "Mode",
        "Explicit (direct join)" if room_name else "Worker (job dispatch)",
    )

    # Riva settings
    servers = config.get_riva_server_list()
    if len(servers) > 1:
        table.add_row("Riva Servers", f"{', '.join(servers)} (round-robin)")
    else:
        table.add_row("Riva Server", servers[0])
    table.add_row("Riva SSL", str(config.riva_use_ssl))
    table.add_row("Language Code", config.riva_language_code)

    # Participants
    participant_list = config.get_participant_list()
    table.add_row(
        "Participants",
        ", ".join(participant_list) if participant_list else "[yellow]Not set[/yellow]",
    )

    console.print(table)

    if not participant_list:
        console.print(
            "\n[yellow]Warning:[/yellow] No participants configured. "
            "Set PARTICIPANTS env var before starting."
        )
    else:
        console.print("\n[green]Configuration is valid![/green]")


@app.command()
def version() -> None:
    """Show version information."""
    from . import __version__

    console.print(f"syncflow-tts version {__version__}")


def main() -> None:
    """Main entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()

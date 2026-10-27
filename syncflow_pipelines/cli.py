"""CLI for SyncFlow Pipelines.

This module provides a unified CLI that supports multiple pipeline types
(STT, vision) with a common interface.
"""

import asyncio
import logging
import signal
import sys
from enum import Enum
from pathlib import Path
from typing import Optional
import os

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from .config import AppConfig, SyncFlowConfig, load_config
from .core.participants import ParticipantMapError, ParticipantResolver

app = typer.Typer(
    name="syncflow-pipeline",
    help="LiveKit pipeline framework for STT and vision processing",
    add_completion=False,
)

console = Console()


class PipelineType(str, Enum):
    """Available pipeline types."""

    STT = "stt"
    VISION = "vision"
    FACE = "face"
    EMOTION = "emotion"
    FACE_EMOTION = "face_emotion"


def _load_and_validate_config(env_file: str) -> AppConfig | None:
    """Load and validate configuration, returning None on error."""
    env_path = Path(env_file)

    if not env_path.exists():
        console.print(f"[red]Error:[/red] Environment file not found: {env_file}")
        return None

    try:
        config = load_config(env_file)
        if config.aws_access_key_id and config.aws_secret_access_key:
            # Set Environment variables for AWS credentials
            console.print(
                "[yellow]Warning:[/yellow] AWS credentials detected in config. "
                "Setting AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_SESSION_TOKEN environment variables"
            )
            os.environ["AWS_ACCESS_KEY_ID"] = config.aws_access_key_id
            os.environ["AWS_SECRET_ACCESS_KEY"] = config.aws_secret_access_key
            os.environ["AWS_SESSION_TOKEN"] = config.aws_session_token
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
    participants_map: str | None = None,
    room: str | None = None,
    vision_fps: float | None = None,
    vision_pipeline: str | None = None,
) -> AppConfig:
    """Apply CLI overrides to config."""
    overrides = {}
    if participants:
        overrides["participants"] = participants
    if participants_map:
        overrides["participants_map"] = participants_map
    if room:
        overrides["room"] = room
    if vision_fps is not None:
        overrides["vision_fps"] = vision_fps
    if vision_pipeline:
        overrides["vision_pipeline"] = vision_pipeline

    if overrides:
        return AppConfig(**{**config.model_dump(), **overrides})
    return config


def _build_participant_resolver(config: AppConfig) -> ParticipantResolver:
    """Build the participant resolver, exiting with an error if it is unusable."""
    try:
        resolver = config.build_participant_resolver()
    except ParticipantMapError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from e

    if not resolver:
        console.print(
            "[red]Error:[/red] No participants specified. "
            "Set PARTICIPANTS_MAP or PARTICIPANTS env var, or use "
            "--participants-map / --participants."
        )
        raise typer.Exit(1)
    return resolver


def _setup_logging(log_level: str) -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def _validate_stt_deps(provider: str = "riva") -> bool:
    """Check if STT dependencies are installed for the specified provider."""
    if provider.lower() == "aws":
        try:
            from livekit.plugins import aws  # noqa: F401

            return True
        except ImportError:
            console.print(
                "[red]Error:[/red] AWS Transcribe dependencies not installed.\n"
                "Run: pip install syncflow-pipelines[aws]"
            )
            return False
    else:
        # Default to Riva
        try:
            from livekit.plugins import nvidia  # noqa: F401

            return True
        except ImportError:
            console.print(
                "[red]Error:[/red] NVIDIA Riva dependencies not installed.\n"
                "Run: pip install syncflow-pipelines[stt]"
            )
            return False


def _validate_vision_deps() -> bool:
    """Check if vision dependencies are installed."""
    try:
        import online_face  # noqa: F401
        import online_emotion  # noqa: F401

        return True
    except ImportError:
        console.print(
            "[red]Error:[/red] Vision dependencies not installed.\n"
            "Run: pip install syncflow-pipelines[vision]"
        )
        return False


def _get_vision_pipeline_type(pipeline: PipelineType) -> str:
    """Map CLI pipeline type to vision pipeline config value."""
    return {
        PipelineType.VISION: "face_emotion",
        PipelineType.FACE: "face",
        PipelineType.EMOTION: "emotion",
        PipelineType.FACE_EMOTION: "face_emotion",
    }.get(pipeline, "face_emotion")


@app.command()
def listen(
    pipeline: PipelineType = typer.Option(
        PipelineType.STT,
        "--pipeline",
        "-P",
        help="Pipeline type to run (stt, vision, face, emotion, face_emotion)",
    ),
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    participants: Optional[str] = typer.Option(
        None,
        "--participants",
        "-p",
        help="Override PARTICIPANTS env var (comma-separated identities)",
    ),
    participants_map: Optional[str] = typer.Option(
        None,
        "--participants-map",
        "-m",
        help="Override PARTICIPANTS_MAP env var (JSON file path or http(s) URL "
        "mapping identity prefixes to names). Takes precedence over --participants",
    ),
    device_name: Optional[str] = typer.Option(
        None,
        "--device-name",
        "-d",
        help="Override SYNCFLOW_DEVICE_NAME env var",
    ),
    device_group: Optional[str] = typer.Option(
        None,
        "--device-group",
        "-g",
        help="Override SYNCFLOW_DEVICE_GROUP env var",
    ),
    vision_fps: Optional[float] = typer.Option(
        None,
        "--vision-fps",
        help="Target FPS for vision processing (vision pipelines only)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
) -> None:
    """Start pipeline in SyncFlow service mode (RabbitMQ).

    Listens to RabbitMQ for session notifications and spawns
    pipeline agents for active sessions.

    Examples:
        syncflow-pipeline listen --pipeline stt
        syncflow-pipeline listen --pipeline vision --vision-fps 10
        syncflow-pipeline listen --pipeline face_emotion
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    # Apply CLI overrides
    overrides: dict = {}
    if participants:
        overrides["participants"] = participants
    if participants_map:
        overrides["participants_map"] = participants_map
    if device_name:
        overrides["syncflow_device_name"] = device_name
    if device_group:
        overrides["syncflow_device_group"] = device_group
    if vision_fps is not None:
        overrides["vision_fps"] = vision_fps

    # Set vision pipeline type for vision pipelines
    if pipeline in (
        PipelineType.VISION,
        PipelineType.FACE,
        PipelineType.EMOTION,
        PipelineType.FACE_EMOTION,
    ):
        overrides["vision_pipeline"] = _get_vision_pipeline_type(pipeline)

    if overrides:
        config = AppConfig(**{**config.model_dump(), **overrides})

    # Validate pipeline-specific dependencies
    if pipeline == PipelineType.STT:
        if not _validate_stt_deps(config.stt_provider):
            raise typer.Exit(1)
    else:
        if not _validate_vision_deps():
            raise typer.Exit(1)

    # Get SyncFlow config
    syncflow_config = config.get_syncflow_config()
    if syncflow_config is None:
        console.print(
            "[red]Error:[/red] SyncFlow configuration incomplete. "
            "Set SYNCFLOW_SERVER_URL, SYNCFLOW_PROJECT_ID, SYNCFLOW_API_KEY, "
            "SYNCFLOW_API_SECRET, and RABBITMQ_URL environment variables."
        )
        raise typer.Exit(1)

    participants_resolver = _build_participant_resolver(config)

    _setup_logging(log_level)

    console.print("[green]Configuration loaded successfully[/green]")
    console.print(f"  Mode: SyncFlow Service (RabbitMQ)")
    console.print(f"  Pipeline: {pipeline.value}")
    console.print(f"  SyncFlow Server: {syncflow_config.server_url}")
    console.print(f"  Device Name: {syncflow_config.device_name}")
    console.print(f"  Device Group: {syncflow_config.device_group}")

    if pipeline == PipelineType.STT:
        console.print(f"  STT Provider: {config.stt_provider}")
        if config.stt_provider.lower() == "aws":
            regions = config.get_aws_regions()
            if len(regions) > 1:
                console.print(f"  AWS Regions: {', '.join(regions)} (round-robin)")
            else:
                console.print(f"  AWS Region: {regions[0]}")
            console.print(f"  Language: {config.aws_transcribe_language}")
            if config.aws_transcribe_show_speaker_label:
                console.print("  Speaker Diarization: Enabled")
            if config.aws_transcribe_identify_language:
                console.print("  Language Detection: Single (start of session)")
            elif config.aws_transcribe_identify_multiple_languages:
                console.print("  Language Detection: Multi (mid-stream)")

        else:
            servers = config.get_riva_server_list()
            if len(servers) > 1:
                console.print(f"  Riva Servers: {', '.join(servers)} (round-robin)")
            else:
                console.print(f"  Riva Server: {servers[0]}")
            console.print(f"  Language: {config.riva_language_code}")
    else:
        console.print(f"  Vision Pipeline: {config.vision_pipeline}")
        console.print(f"  Vision FPS: {config.vision_fps}")
        console.print(f"  Vision Mode: {config.vision_mode}")

    console.print(f"  Participants: {participants_resolver.describe()}")
    console.print()

    console.print("[cyan]Starting SyncFlow service...[/cyan]")
    _run_syncflow_mode(config, syncflow_config, pipeline, participants_resolver)


def _run_syncflow_mode(
    config: AppConfig,
    syncflow_config: SyncFlowConfig,
    pipeline: PipelineType,
    participants: ParticipantResolver,
) -> None:
    """Run the agent in SyncFlow service mode (RabbitMQ listening)."""
    from .core.syncflow_service import SessionContext, SyncFlowService

    # Create agent factory based on pipeline type
    if pipeline == PipelineType.STT:
        from .stt.syncflow_agent import SyncFlowAgentRunner

        agent_runner = SyncFlowAgentRunner(config, participants)

        async def agent_factory(
            token: str, livekit_url: str, context: SessionContext
        ) -> None:
            await agent_runner.run_with_token(
                token,
                livekit_url,
                context.session_name,
                session_id=context.session_id,
                context=context,
            )

        pipeline_type = "stt"
    else:
        from .vision.syncflow_agent import SyncFlowVisionAgentRunner

        agent_runner = SyncFlowVisionAgentRunner(config, participants)

        async def agent_factory(
            token: str, livekit_url: str, context: SessionContext
        ) -> None:
            await agent_runner.run_with_token(
                token, livekit_url, context.session_name, session_id=context.session_id
            )

        pipeline_type = "vision"

    # Create service
    service = SyncFlowService(
        syncflow_config=syncflow_config,
        app_config=config,
        agent_factory=agent_factory,
        pipeline_type=pipeline_type,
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


@app.command()
def start(
    pipeline: PipelineType = typer.Option(
        PipelineType.STT,
        "--pipeline",
        "-P",
        help="Pipeline type to run",
    ),
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    participants: Optional[str] = typer.Option(
        None,
        "--participants",
        "-p",
        help="Override PARTICIPANTS env var (comma-separated identities)",
    ),
    participants_map: Optional[str] = typer.Option(
        None,
        "--participants-map",
        "-m",
        help="Override PARTICIPANTS_MAP env var (JSON file path or http(s) URL "
        "mapping identity prefixes to names). Takes precedence over --participants",
    ),
    room: Optional[str] = typer.Option(
        None,
        "--room",
        "-r",
        help="Room name to join directly (explicit mode). If not set, runs in worker mode.",
    ),
    vision_fps: Optional[float] = typer.Option(
        None,
        "--vision-fps",
        help="Target FPS for vision processing (vision pipelines only)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
) -> None:
    """Start pipeline agent.

    Two modes are supported:

    - Worker mode (default): Agent registers with LiveKit and waits for job dispatch.
    - Explicit mode (--room): Agent joins a specific room directly.

    Examples:
        syncflow-pipeline start --pipeline stt --room my-room
        syncflow-pipeline start --pipeline vision --room my-room --vision-fps 5
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)

    # Apply CLI overrides
    vision_pipeline_type = None
    if pipeline in (
        PipelineType.VISION,
        PipelineType.FACE,
        PipelineType.EMOTION,
        PipelineType.FACE_EMOTION,
    ):
        vision_pipeline_type = _get_vision_pipeline_type(pipeline)

    config = _apply_overrides(
        config,
        participants=participants,
        participants_map=participants_map,
        room=room,
        vision_fps=vision_fps,
        vision_pipeline=vision_pipeline_type,
    )

    # Validate pipeline-specific dependencies
    if pipeline == PipelineType.STT:
        if not _validate_stt_deps(config.stt_provider):
            raise typer.Exit(1)
    else:
        if not _validate_vision_deps():
            raise typer.Exit(1)

    participants_resolver = _build_participant_resolver(config)

    # Determine mode - use CLI room override first, then config
    room_name = room if room else (config.room.strip() if config.room else None)
    is_explicit_mode = bool(room_name)

    console.print("[green]Configuration loaded successfully[/green]")
    console.print(
        f"  Mode: {'Explicit (direct room join)' if is_explicit_mode else 'Worker (job dispatch)'}"
    )
    console.print(f"  Pipeline: {pipeline.value}")
    if config.livekit_url:
        console.print(f"  LiveKit URL: {config.livekit_url}")

    if pipeline == PipelineType.STT:
        console.print(f"  STT Provider: {config.stt_provider}")
        if config.stt_provider.lower() == "aws":
            regions = config.get_aws_regions()
            if len(regions) > 1:
                console.print(f"  AWS Regions: {', '.join(regions)} (round-robin)")
            else:
                console.print(f"  AWS Region: {regions[0]}")
            console.print(f"  Language: {config.aws_transcribe_language}")
            if config.aws_transcribe_show_speaker_label:
                console.print("  Speaker Diarization: Enabled")
            if config.aws_transcribe_identify_language:
                console.print("  Language Detection: Single (start of session)")
            elif config.aws_transcribe_identify_multiple_languages:
                console.print("  Language Detection: Multi (mid-stream)")
        else:
            servers = config.get_riva_server_list()
            if len(servers) > 1:
                console.print(f"  Riva Servers: {', '.join(servers)} (round-robin)")
            else:
                console.print(f"  Riva Server: {servers[0]}")
            console.print(f"  Language: {config.riva_language_code}")
    else:
        console.print(f"  Vision Pipeline: {config.vision_pipeline}")
        console.print(f"  Vision FPS: {config.vision_fps}")

    console.print(f"  Participants: {participants_resolver.describe()}")
    if is_explicit_mode:
        console.print(f"  Room: {room_name}")
    console.print()

    if is_explicit_mode:
        # Explicit mode: join room directly
        _setup_logging(log_level)
        console.print(f"[cyan]Joining room '{room_name}' directly...[/cyan]")
        _run_explicit_mode(config, room_name, pipeline, participants_resolver)
    else:
        # Worker mode: use LiveKit CLI (STT only for now)
        if pipeline != PipelineType.STT:
            console.print(
                "[red]Error:[/red] Worker mode is only supported for STT pipeline. "
                "Use --room for explicit mode or 'listen' command for SyncFlow mode."
            )
            raise typer.Exit(1)

        from livekit import agents
        from .stt.agent import create_entrypoint

        entrypoint = create_entrypoint(config, participants_resolver)

        # Clean sys.argv for LiveKit CLI
        clean_argv = [sys.argv[0], "start", "--log-level", log_level]
        sys.argv = clean_argv

        console.print("[cyan]Starting LiveKit worker...[/cyan]")

        agents.cli.run_app(
            agents.WorkerOptions(
                entrypoint_fnc=entrypoint,
            )
        )


def _run_explicit_mode(
    config: AppConfig,
    room_name: str,
    pipeline: PipelineType,
    participants: ParticipantResolver,
) -> None:
    """Run the agent in explicit mode (direct room join)."""
    # Validate LiveKit configuration is present for join command
    try:
        config.require_livekit_config()
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from e

    if pipeline == PipelineType.STT:
        from .stt.agent import TranscriptionAgent

        metrics = None
        if config.metrics_enabled:
            from .core.metrics import SessionMetricsCollector

            metrics = SessionMetricsCollector(
                resolve=lambda identity: participants.resolve(identity) or identity,
                session_name=room_name,
                sample_interval=config.metrics_sample_interval,
            )
        agent = TranscriptionAgent(config, participants=participants, metrics=metrics)
    else:
        metrics = None
        from .vision.agent import VisionAgent

        agent = VisionAgent(config, participants=participants)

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

        if metrics is not None:
            from .core.metrics_upload import local_metrics_key, write_local

            try:
                doc = metrics.finalize(end_reason=agent.end_reason)
                write_local(
                    doc,
                    config.metrics_output_dir,
                    local_metrics_key(room_name),
                )
            except Exception:
                logging.getLogger(__name__).exception("Failed to write metrics")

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

    from .core.preview_server import PreviewServer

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


@app.command("preview-emotion")
def preview_emotion(
    session_id: str = typer.Option(
        ...,
        "--session-id",
        "-s",
        help="SyncFlow session ID to preview emotions for",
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
    """Preview live emotion detection with participant video.

    Starts a local HTTP server that serves a real-time emotion viewer
    with video stream and emotion sidebar.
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

    console.print("[cyan]Starting emotion preview server...[/cyan]")
    _run_emotion_preview_server(syncflow_config, session_id, port, no_browser)


def _run_emotion_preview_server(
    syncflow_config: SyncFlowConfig,
    session_id: str,
    port: int,
    no_browser: bool,
) -> None:
    """Run the emotion preview server."""
    import webbrowser

    from .core.emotion_preview_server import EmotionPreviewServer

    server = EmotionPreviewServer(
        syncflow_config=syncflow_config,
        session_id=session_id,
        port=port,
    )

    async def run() -> None:
        # Handle graceful shutdown
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def signal_handler() -> None:
            console.print("\n[yellow]Shutting down emotion preview server...[/yellow]")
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
    pipeline: Optional[PipelineType] = typer.Option(
        None,
        "--pipeline",
        "-P",
        help="Validate specific pipeline (or all if not specified)",
    ),
    env_file: str = typer.Option(
        ".env",
        "--env-file",
        "-e",
        help="Path to environment file",
    ),
    participants_map: Optional[str] = typer.Option(
        None,
        "--participants-map",
        "-m",
        help="Override PARTICIPANTS_MAP env var (JSON file path or http(s) URL)",
    ),
) -> None:
    """Validate environment configuration without starting the agent.

    Use this to verify your configuration is correct before starting.
    """
    config = _load_and_validate_config(env_file)
    if config is None:
        raise typer.Exit(1)
    config = _apply_overrides(config, participants_map=participants_map)

    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    # LiveKit settings
    table.add_row(
        "LiveKit URL",
        config.livekit_url if config.livekit_url else "[dim]Not set[/dim]",
    )
    table.add_row(
        "LiveKit API Key",
        f"{config.livekit_api_key[:8]}..."
        if config.livekit_api_key and len(config.livekit_api_key) > 8
        else ("***" if config.livekit_api_key else "[dim]Not set[/dim]"),
    )
    table.add_row(
        "LiveKit API Secret",
        "***" if config.livekit_api_secret else "[dim]Not set[/dim]",
    )

    # Room settings
    room_name = config.room.strip() if config.room else None
    table.add_row(
        "Room",
        room_name if room_name else "[dim]Not set (worker mode)[/dim]",
    )

    # Participants
    participants_error: str | None = None
    try:
        participants_resolver = config.build_participant_resolver()
    except ParticipantMapError as e:
        participants_resolver = None
        participants_error = str(e)
    if config.participants_map:
        table.add_row("Participants Map", config.participants_map)
    if participants_error:
        participants_value = f"[red]{participants_error}[/red]"
    elif participants_resolver:
        participants_value = participants_resolver.describe()
    else:
        participants_value = "[yellow]Not set[/yellow]"
    table.add_row("Participants", participants_value)

    console.print(table)
    console.print()

    # Validate dependencies based on pipeline
    if pipeline is None or pipeline == PipelineType.STT:
        console.print("[bold]STT Pipeline:[/bold]")
        stt_table = Table()
        stt_table.add_column("Setting", style="cyan")
        stt_table.add_column("Value", style="green")

        stt_table.add_row("STT Provider", config.stt_provider)

        if config.stt_provider.lower() == "aws":
            regions = config.get_aws_regions()
            if len(regions) > 1:
                stt_table.add_row("AWS Regions", f"{', '.join(regions)} (round-robin)")
            else:
                stt_table.add_row("AWS Region", regions[0])
            stt_table.add_row("Language Code", config.aws_transcribe_language)
            stt_table.add_row(
                "Speaker Diarization", str(config.aws_transcribe_show_speaker_label)
            )
            if config.aws_transcribe_identify_language:
                stt_table.add_row("Language Detection", "Single (start of session)")
            elif config.aws_transcribe_identify_multiple_languages:
                stt_table.add_row("Language Detection", "Multi (mid-stream)")
            else:
                stt_table.add_row("Language Detection", "Disabled")
        else:
            servers = config.get_riva_server_list()
            if len(servers) > 1:
                stt_table.add_row("Riva Servers", f"{', '.join(servers)} (round-robin)")
            else:
                stt_table.add_row("Riva Server", servers[0])
            stt_table.add_row("Riva SSL", str(config.riva_use_ssl))
            stt_table.add_row("Language Code", config.riva_language_code)

        console.print(stt_table)

        if _validate_stt_deps(config.stt_provider):
            console.print("[green]  STT dependencies: OK[/green]")
        console.print()

    if pipeline is None or pipeline in (
        PipelineType.VISION,
        PipelineType.FACE,
        PipelineType.EMOTION,
        PipelineType.FACE_EMOTION,
    ):
        console.print("[bold]Vision Pipeline:[/bold]")
        vision_table = Table()
        vision_table.add_column("Setting", style="cyan")
        vision_table.add_column("Value", style="green")

        vision_table.add_row("Pipeline Type", config.vision_pipeline)
        vision_table.add_row("Target FPS", str(config.vision_fps))
        vision_table.add_row("Mode", config.vision_mode)
        vision_table.add_row(
            "Face Model",
            f"{config.face_detector_model} ({config.face_detector_weights})",
        )
        vision_table.add_row(
            "Emotion Model", f"{config.emotion_model} ({config.emotion_weights})"
        )
        vision_table.add_row("Face Device", config.face_detector_device)
        vision_table.add_row("Emotion Device", config.emotion_device)

        console.print(vision_table)

        if _validate_vision_deps():
            console.print("[green]  Vision dependencies: OK[/green]")
        console.print()

    if participants_error:
        console.print(f"[red]Error:[/red] {participants_error}")
    elif not participants_resolver:
        console.print(
            "[yellow]Warning:[/yellow] No participants configured. "
            "Set PARTICIPANTS_MAP or PARTICIPANTS env var before starting."
        )
    else:
        console.print("[green]Configuration is valid![/green]")


@app.command()
def version() -> None:
    """Show version information."""
    from . import __version__

    console.print(f"syncflow-pipelines version {__version__}")


def main() -> None:
    """Main entry point for the CLI."""
    app()


def main_stt_compat() -> None:
    """Backwards-compatible entry point for syncflow-stt command.

    Deprecated: Use 'syncflow-pipeline --pipeline stt' instead.
    """
    console.print(
        "[yellow]Warning:[/yellow] 'syncflow-stt' is deprecated. "
        "Use 'syncflow-pipeline --pipeline stt' instead.\n"
    )

    # Commands that require --pipeline injection
    pipeline_commands = {"listen", "listen-session", "start", "validate"}

    # Map old commands to new ones
    if len(sys.argv) > 1:
        command = sys.argv[1]

        # Map listen-session to listen
        if command == "listen-session":
            sys.argv[1] = "listen"
            command = "listen"

        # Only inject --pipeline stt for commands that use it
        if command in pipeline_commands:
            if "--pipeline" not in sys.argv and "-P" not in sys.argv:
                sys.argv.insert(2, "--pipeline")
                sys.argv.insert(3, "stt")

    main()


if __name__ == "__main__":
    main()

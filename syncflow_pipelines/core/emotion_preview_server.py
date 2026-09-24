"""HTTP server for emotion preview UI.

Serves the static HTML page and provides a token endpoint
for the browser to connect to LiveKit via the JS SDK.
"""

import json
import logging
from pathlib import Path

from aiohttp import web

from syncflow.project_client import ProjectClient
from syncflow.models import TokenRequest, VideoGrantsWrapper

from ..config import SyncFlowConfig

logger = logging.getLogger(__name__)

# Path to static files directory
STATIC_DIR = Path(__file__).parent.parent / "static"


class EmotionPreviewServer:
    """HTTP server for emotion preview.

    Provides:
    - GET / - Serves emotion.html
    - GET /token - Returns LiveKit token for browser connection (with video subscribe)
    """

    def __init__(
        self,
        syncflow_config: SyncFlowConfig,
        session_id: str,
        port: int = 8080,
    ):
        self.syncflow_config = syncflow_config
        self.session_id = session_id
        self.port = port

        self._client: ProjectClient | None = None
        self._room_name: str | None = None
        self._livekit_url: str | None = None
        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None

    async def start(self) -> None:
        """Start the HTTP server."""
        # Initialize SyncFlow client
        self._client = ProjectClient(
            server_url=self.syncflow_config.server_url,
            project_id=self.syncflow_config.project_id,
            api_key=self.syncflow_config.api_key,
            api_secret=self.syncflow_config.api_secret,
        )

        # Fetch session info to get room name
        session = await self._client.list_session(self.session_id)
        self._room_name = session.name
        logger.info("Session found: %s (room: %s)", self.session_id, self._room_name)

        # Create web app
        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/token", self._handle_token)

        # Start server
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()

        site = web.TCPSite(self._runner, "localhost", self.port)
        await site.start()

        logger.info("Emotion preview server running at http://localhost:%d", self.port)

    async def stop(self) -> None:
        """Stop the HTTP server and cleanup."""
        if self._runner:
            await self._runner.cleanup()

        if self._client:
            await self._client.aclose()

    async def _handle_index(self, request: web.Request) -> web.Response:  # noqa: ARG002
        """Serve the emotion.html file."""
        index_path = STATIC_DIR / "emotion.html"

        if not index_path.exists():
            return web.Response(
                text="emotion.html not found",
                status=404,
            )

        return web.FileResponse(index_path)

    async def _handle_token(self, request: web.Request) -> web.Response:  # noqa: ARG002
        """Generate and return a viewer token with video subscription."""
        if self._client is None or self._room_name is None:
            return web.Response(
                text=json.dumps({"error": "Server not initialized"}),
                status=500,
                content_type="application/json",
            )

        try:
            # Create viewer grants with video subscription (for emotion display with video)
            video_grants = VideoGrantsWrapper(
                room=self._room_name,
                room_join=True,
                can_subscribe=True,  # Subscribe to video and data
                can_publish=False,
                can_publish_data=False,
            )

            token_request = TokenRequest(
                identity="emotion-viewer",
                name="Emotion Viewer",
                video_grants=video_grants,
            )

            # Generate token via SyncFlow API
            token_response = await self._client.generate_session_token(
                self.session_id,
                token_request,
            )

            return web.Response(
                text=json.dumps(
                    {
                        "token": token_response.token,
                        "livekit_url": token_response.livekit_server_url,
                        "room_name": self._room_name,
                    }
                ),
                content_type="application/json",
            )

        except Exception as e:
            logger.exception("Failed to generate token")
            return web.Response(
                text=json.dumps({"error": str(e)}),
                status=500,
                content_type="application/json",
            )

"""Mirror the active browser page into the LiveKit room as a screen-share track.

Uses Chrome's screencast feed, which sends frames as the page repaints, instead
of taking repeated screenshots that interfere with the page.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import os
import time

from browser import BrowserSession
from livekit import rtc
from PIL import Image

logger = logging.getLogger("browser-stream")


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    """Scale ``image`` to fit while preserving aspect ratio, letter-boxed in black."""
    scale = min(width / image.width, height / image.height)
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    resized = image.resize(new_size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width - new_size[0]) // 2, (height - new_size[1]) // 2))
    return canvas


class BrowserVideoStream:
    """Publishes the agent's browser as video."""

    def __init__(
        self,
        session: BrowserSession,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        track_name: str = "browser",
    ) -> None:
        self._session = session
        self._width = width or int(os.getenv("BROWSER_STREAM_WIDTH", "1280"))
        self._height = height or int(os.getenv("BROWSER_STREAM_HEIGHT", "720"))
        self._fps = fps or float(os.getenv("BROWSER_STREAM_FPS", "3"))
        self._interval = 1.0 / max(self._fps, 0.5)

        self._source = rtc.VideoSource(self._width, self._height, is_screencast=True)
        self._track = rtc.LocalVideoTrack.create_video_track(track_name, self._source)
        self._task: asyncio.Task[None] | None = None

        self._page = None
        self._cdp = None
        self._latest: str | None = None  # newest base64 JPEG not yet converted
        self._pending_acks: list[int] = []
        self._frame: rtc.VideoFrame | None = None

    @property
    def track(self) -> rtc.LocalVideoTrack:
        return self._track

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="browser-video-stream")

    def _on_frame(self, event: dict) -> None:
        self._latest = event["data"]
        self._pending_acks.append(event["sessionId"])

    async def _attach(self, page) -> None:
        await self._detach()
        cdp = await page.context.new_cdp_session(page)
        cdp.on("Page.screencastFrame", self._on_frame)
        await cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 70,
                "maxWidth": self._width,
                "maxHeight": self._height,
            },
        )
        self._cdp, self._page = cdp, page

    async def _detach(self) -> None:
        cdp, self._cdp, self._page = self._cdp, None, None
        self._pending_acks.clear()
        if cdp is not None:
            with contextlib.suppress(Exception):
                await cdp.detach()

    async def _tick(self) -> None:
        page = await self._session.active_page()
        if page is None:
            return
        if page is not self._page:
            await self._attach(page)

        data, self._latest = self._latest, None
        if data is not None:
            image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
            canvas = _fit(image, self._width, self._height).convert("RGBA")
            self._frame = rtc.VideoFrame(
                self._width,
                self._height,
                rtc.VideoBufferType.RGBA,
                canvas.tobytes(),
            )

        # Acknowledging here limits Chrome to roughly our frame rate.
        acks, self._pending_acks = self._pending_acks, []
        for session_id in acks:
            await self._cdp.send("Page.screencastFrameAck", {"sessionId": session_id})

        # Resend the last frame so late viewers still see a still page.
        if self._frame is not None:
            self._source.capture_frame(self._frame, timestamp_us=time.perf_counter_ns() // 1000)

    async def _run(self) -> None:
        logger.info(
            "Browser stream started (%dx%d @ %.1f fps)",
            self._width,
            self._height,
            self._fps,
        )
        try:
            while True:
                started = time.monotonic()
                try:
                    await self._tick()
                except Exception:
                    logger.debug("Browser capture failed", exc_info=True)
                    await self._detach()

                elapsed = time.monotonic() - started
                await asyncio.sleep(max(0.0, self._interval - elapsed))
        except asyncio.CancelledError:
            logger.info("Browser stream stopped")
            raise

    async def aclose(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._detach()

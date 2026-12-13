"""Browser automation for JARVIS.

A normal Chromium-family window (Chrome or Edge) is started with its own
profile and a Chrome DevTools Protocol (CDP) port. Playwright (for the video
stream) and the Playwright MCP server (for the ``browser_*`` tools) both attach
to that same window, so they share one set of tabs.

Which browser is launched: ``BROWSER_EXECUTABLE`` if set, otherwise an installed
Google Chrome, then Microsoft Edge, then Playwright's Chromium. Pin one with
``BROWSER_EXECUTABLE`` in ``.env.local`` (e.g. the Edge ``msedge.exe`` path).

The window is VISIBLE by default and is launched lazily, only the first time a
browser tool is called, so no blank window opens when a session starts.
Set BROWSER_HEADLESS=true for headless.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit.agents import mcp
from livekit.agents.llm.tool_context import get_function_info
from playwright.async_api import Browser, Page, Playwright, async_playwright

logger = logging.getLogger("browser")

# Curated, safe subset of the Playwright MCP tools. Anything that can execute
# arbitrary code, touch the filesystem, or manipulate stored credentials is
# intentionally omitted. Override with BROWSER_ALLOWED_TOOLS (comma-separated).
DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = (
    "browser_navigate",
    "browser_navigate_back",
    "browser_click",
    "browser_type",
    "browser_hover",
    "browser_drag",
    "browser_select_option",
    "browser_fill_form",
    "browser_press_key",
    "browser_handle_dialog",
    "browser_resize",
    "browser_emulate_media",
    "browser_snapshot",
    "browser_find",
    "browser_take_screenshot",
    "browser_console_messages",
    "browser_network_requests",
    "browser_network_request",
    "browser_tabs",
    "browser_wait_for",
)

# Hard blocklist that can never be re-enabled via BROWSER_ALLOWED_TOOLS.
ALWAYS_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "browser_run_code_unsafe",
        "browser_evaluate",
        "browser_file_upload",
        "browser_drop",
    }
)

DEFAULT_MCP_PACKAGE = "@playwright/mcp@0.0.86"


def _cdp_port() -> int:
    return int(os.getenv("BROWSER_CDP_PORT", "9222"))


def default_cdp_url() -> str:
    """The CDP endpoint Chrome will listen on once it is launched."""
    return f"http://127.0.0.1:{_cdp_port()}"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _resolve_allowed_tools() -> frozenset[str]:
    raw = os.getenv("BROWSER_ALLOWED_TOOLS", "").strip()
    names = (
        [name.strip() for name in raw.split(",") if name.strip()]
        if raw
        else list(DEFAULT_ALLOWED_TOOLS)
    )
    return frozenset(name for name in names if name not in ALWAYS_BLOCKED_TOOLS)


class BrowserToolset(mcp.MCPToolset):
    """An MCP toolset that only exposes an explicit allowlist of browser tools."""

    def __init__(
        self,
        *,
        toolset_id: str,
        mcp_server: mcp.MCPServer,
        allowed_tools: frozenset[str],
    ) -> None:
        super().__init__(id=toolset_id, mcp_server=mcp_server)
        self._allowed = allowed_tools

    async def setup(self, *, reload: bool = False) -> BrowserToolset:
        await super().setup(reload=reload)
        self.filter_tools(lambda tool: get_function_info(tool).name in self._allowed)
        return self


class LazyMCPServerStdio(mcp.MCPServerStdio):
    """An MCP stdio server that starts the browser just before the first tool call.

    ``@playwright/mcp`` only attaches to its ``--cdp-endpoint`` when a tool actually
    runs, so the expensive, visible Chrome window can stay closed until the user
    asks to browse. ``ensure_browser`` is awaited once per call until it succeeds.
    """

    def __init__(
        self,
        *args: Any,
        ensure_browser: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._ensure_browser = ensure_browser

    async def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: Any = None,
    ) -> Any:
        await self._ensure_browser()
        return await super()._call_tool(name, arguments, progress_callback=progress_callback)


def make_browser_toolset(
    cdp_endpoint: str,
    *,
    ensure_browser: Callable[[], Awaitable[None]] | None = None,
) -> BrowserToolset:
    """Build the MCP toolset that drives the Chrome instance at ``cdp_endpoint``.

    When ``ensure_browser`` is given, it is awaited before each tool call so the
    browser can be launched on demand instead of at session startup.
    """
    package = os.getenv("BROWSER_MCP_PACKAGE", DEFAULT_MCP_PACKAGE)
    args = [
        "-y",
        package,
        "--cdp-endpoint",
        cdp_endpoint,
        "--no-webmcp",
        # We stream the live view ourselves, so don't ship image payloads to the LLM.
        "--image-responses",
        "omit",
    ]

    # NOTE: deliberately not passing --isolated, so the MCP server reuses the
    # default context (and therefore the tab) that is already open.

    if allowed_origins := os.getenv("BROWSER_ALLOWED_ORIGINS"):
        args += ["--allowed-origins", allowed_origins]
    if blocked_origins := os.getenv("BROWSER_BLOCKED_ORIGINS"):
        args += ["--blocked-origins", blocked_origins]

    if ensure_browser is None:
        server: mcp.MCPServer = mcp.MCPServerStdio(
            command="npx",
            args=args,
            client_session_timeout_seconds=60,
        )
    else:
        server = LazyMCPServerStdio(
            command="npx",
            args=args,
            client_session_timeout_seconds=60,
            ensure_browser=ensure_browser,
        )
    return BrowserToolset(
        toolset_id="browser",
        mcp_server=server,
        allowed_tools=_resolve_allowed_tools(),
    )


@dataclass
class BrowserSession:
    """Owns the Chrome instance that both MCP and the video stream use."""

    playwright: Playwright
    browser: Browser
    cdp_url: str
    process: subprocess.Popen | None = None  # None if we reused a running browser

    def is_alive(self) -> bool:
        """Whether the attached browser (and the process we launched) is still up."""
        if self.process is not None and self.process.poll() is not None:
            return False
        try:
            return self.browser.is_connected()
        except Exception:
            return False

    async def active_page(self) -> Page | None:
        """Return the most recently opened page."""
        for context in reversed(self.browser.contexts):
            pages = [page for page in context.pages if not page.is_closed()]
            if pages:
                return pages[-1]
        return None

    async def ensure_page(self) -> Page:
        # Give the startup tab a moment to appear before creating another one.
        for _ in range(30):
            page = await self.active_page()
            if page is not None:
                return page
            await asyncio.sleep(0.1)
        # Use the default context. new_context() would open a second window.
        if self.browser.contexts:
            return await self.browser.contexts[0].new_page()
        return await (await self.browser.new_context()).new_page()

    async def aclose(self) -> None:
        try:
            if self.process is not None:
                with contextlib.suppress(Exception):
                    cdp = await self.browser.new_browser_cdp_session()
                    await cdp.send("Browser.close")  # clean exit, profile saved
                try:
                    await asyncio.to_thread(self.process.wait, 5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
        finally:
            await self.playwright.stop()


def preferred_browser_executable() -> str | None:
    """The browser to drive, in order of preference.

    ``BROWSER_EXECUTABLE`` wins so a user can pin one browser (for example Edge).
    Otherwise an installed Chrome is used, then Edge, then any Chromium-family
    browser we know how to find. Playwright's own Chromium is the last resort.
    """
    custom = os.getenv("BROWSER_EXECUTABLE", "").strip()
    if custom:
        path = Path(custom).expanduser()
        if path.exists():
            return str(path)
        logger.warning("BROWSER_EXECUTABLE=%r does not exist; auto-detecting", custom)

    roots = [
        Path(root)
        for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
        if (root := os.getenv(var))
    ]
    candidates: list[Path] = []
    for root in roots:
        candidates.append(root / "Google/Chrome/Application/chrome.exe")
        candidates.append(root / "Microsoft/Edge/Application/msedge.exe")
    candidates += [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)

    for name in (
        "google-chrome",
        "google-chrome-stable",
        "microsoft-edge",
        "microsoft-edge-stable",
    ):
        if found := shutil.which(name):
            return found

    return None


def _playwright_chromium(playwright: Playwright) -> str | None:
    """Playwright's bundled Chromium, but only if it is actually on disk.

    The Playwright Python package and the downloaded browser builds are
    versioned separately. After an upgrade the package can point at a revision
    that was never downloaded, and launching that path fails with a bare
    FileNotFoundError that says nothing useful.
    """
    exe = Path(playwright.chromium.executable_path)
    if exe.exists():
        return str(exe)

    root = Path(os.getenv("LOCALAPPDATA", "")) / "ms-playwright"
    for pattern in ("chromium-*/chrome-win64/chrome.exe", "chromium-*/chrome-linux/chrome"):
        for candidate in sorted(root.glob(pattern), reverse=True):
            if candidate.exists():
                return str(candidate)
    return None


def _find_chrome(playwright: Playwright) -> str:
    """Return an executable for the Chromium-family browser to launch."""
    if exe := preferred_browser_executable():
        return exe

    if exe := _playwright_chromium(playwright):
        logger.warning("No installed Chrome or Edge found; using Playwright's Chromium")
        return exe

    raise RuntimeError(
        "No Chromium-family browser is available to control. Install Google "
        "Chrome or Microsoft Edge, set BROWSER_EXECUTABLE to its executable, "
        "or run `playwright install chromium`."
    )


async def _port_open(port: int) -> bool:
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        return False
    writer.close()
    await writer.wait_closed()
    return True


async def _wait_for_port(port: int, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not await _port_open(port):
        if loop.time() > deadline:
            raise RuntimeError(f"The browser did not open CDP port {port} within {timeout:.0f}s")
        await asyncio.sleep(0.1)


async def launch_browser() -> BrowserSession:
    """Start the configured browser (or reuse the one already running) and attach to it."""
    port = _cdp_port()
    cdp_url = default_cdp_url()

    playwright = await async_playwright().start()
    process: subprocess.Popen | None = None
    try:
        if not await _port_open(port):
            exe = _find_chrome(playwright)
            # A Chrome profile and an Edge profile are not interchangeable, so
            # keep one directory per browser unless the user pinned one.
            if pinned_profile := os.getenv("BROWSER_PROFILE_DIR"):
                profile = Path(pinned_profile)
            else:
                key = "edge" if "msedge" in Path(exe).name.lower() else "chrome"
                profile = Path.home() / f".jarvis-{key}-profile"
            args = [
                exe,
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--hide-crash-restore-bubble",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--window-size=1280,800",
            ]
            if _env_bool("BROWSER_HEADLESS", False):
                args.append("--headless=new")
            args.append("about:blank")
            process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            await _wait_for_port(port)

        browser = await playwright.chromium.connect_over_cdp(cdp_url)
        session = BrowserSession(playwright, browser, cdp_url, process)
        await session.ensure_page()
    except Exception:
        if process is not None:
            process.terminate()
        await playwright.stop()
        raise

    logger.info("Browser ready, CDP endpoint %s", cdp_url)
    return session

"""Desktop application launcher for CrystalLM (pywebview + Edge WebView2)."""

from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Optional, TextIO
import urllib.error
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "desktop_app.log"
STORAGE_DIR = BASE_DIR / ".webview_data"
INDEX_HTML_PATH = (BASE_DIR / "static" / "index.html").resolve()

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
TARGET_WIDTH = 1440
TARGET_HEIGHT = 900
MIN_WIDTH = 960
MIN_HEIGHT = 640
BACKGROUND_COLOR = "#0f1117"  # Matches --bg-app in static/index.html
SERVER_READY_TIMEOUT = 20.0

_LOG_STREAM: Optional[TextIO] = None


def _setup_stdio_and_logging() -> None:
    """Redirect None/non-TTY stdio (e.g., under pythonw.exe) to desktop_app.log before importing uvicorn."""
    global _LOG_STREAM

    os.chdir(BASE_DIR)

    if _LOG_STREAM is None:
        _LOG_STREAM = open(LOG_PATH, mode="a", encoding="utf-8", errors="replace", buffering=1)

        def _close_log_stream() -> None:
            global _LOG_STREAM
            stream = _LOG_STREAM
            _LOG_STREAM = None
            if stream is not None:
                try:
                    stream.flush()
                    stream.close()
                except Exception:
                    pass

        atexit.register(_close_log_stream)

    if sys.stdout is None or not hasattr(sys.stdout, "isatty"):
        sys.stdout = _LOG_STREAM
    if sys.stderr is None or not hasattr(sys.stderr, "isatty"):
        sys.stderr = _LOG_STREAM

    # Avoid replacing working console handles, while logging all events to desktop_app.log
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not any(
        isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == LOG_PATH
        for h in root_logger.handlers
    ):
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8", errors="replace")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger.addHandler(file_handler)


def _show_message_box(title: str, message: str, flags: int = 0x10) -> int:
    """Show a native Windows dialog box; returns 0 on non-Windows or failure."""
    if os.name != "nt":
        return 0
    try:
        return int(ctypes.windll.user32.MessageBoxW(None, message, title, flags))
    except Exception:
        return 0


def _install_excepthook() -> None:
    def _handle_uncaught(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        detail = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.critical("Uncaught exception:\n%s", detail)
        _show_message_box(
            "CrystalLM - 起動エラー",
            f"予期しないエラーが発生しました。\n\n{exc_type.__name__}: {exc_value}\n\n"
            f"詳細はログファイルを確認してください:\n{LOG_PATH}",
            0x10,  # MB_ICONERROR
        )

    sys.excepthook = _handle_uncaught


def _is_port_available(host: str, port: int) -> bool:
    """Return True if neither an active listener nor an OS reservation occupies (host, port)."""
    # Probe via connect first (detects listeners on 0.0.0.0:<port> or 127.0.0.1:<port>)
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.25)
        if probe.connect_ex((host, port)) == 0:
            return False
    except OSError:
        pass
    finally:
        probe.close()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _find_available_port(host: str = DEFAULT_HOST, preferred_port: int = DEFAULT_PORT) -> int:
    """Use preferred_port when free, otherwise allocate an ephemeral free port on host."""
    if _is_port_available(host, preferred_port):
        return preferred_port

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _get_work_area_size() -> tuple[int, int]:
    """Query the Windows primary monitor work area (excluding taskbar)."""
    if os.name != "nt":
        return TARGET_WIDTH, TARGET_HEIGHT
    try:
        rect = wintypes.RECT()
        spi_get_work_area = 0x0030
        ok = ctypes.windll.user32.SystemParametersInfoW(spi_get_work_area, 0, ctypes.byref(rect), 0)
        if ok:
            work_w = max(1, int(rect.right - rect.left))
            work_h = max(1, int(rect.bottom - rect.top))
            return work_w, work_h
    except Exception:
        pass
    return TARGET_WIDTH, TARGET_HEIGHT


def _compute_window_geometry() -> tuple[int, int, int, int]:
    """Return (width, height, min_width, min_height) clamped safely inside the work area."""
    work_w, work_h = _get_work_area_size()
    margin = 24
    max_w = max(400, work_w - margin)
    max_h = max(300, work_h - margin)
    win_w = min(TARGET_WIDTH, max_w)
    win_h = min(TARGET_HEIGHT, max_h)
    min_w = min(MIN_WIDTH, win_w)
    min_h = min(MIN_HEIGHT, win_h)
    return win_w, win_h, min_w, min_h


def _build_app_url(host: str, port: int) -> str:
    """Build localhost URL with static/index.html mtime query param to bypass WebView2 HTTP cache while preserving localStorage."""
    try:
        version = int(INDEX_HTML_PATH.stat().st_mtime)
    except OSError:
        version = int(time.time())
    return f"http://{host}:{port}/?v={version}"


def _wait_for_server_ready(
    host: str,
    port: int,
    thread: threading.Thread,
    server: Any,
    server_errors: list[BaseException],
    timeout: float = SERVER_READY_TIMEOUT,
) -> None:
    """Poll localhost HTTP readiness (bypassing system proxy) only after our own uvicorn server starts."""
    url = f"http://{host}:{port}/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_err: Optional[BaseException] = None

    while time.monotonic() < deadline:
        if server_errors:
            raise RuntimeError(f"バックグラウンドサーバーの起動に失敗しました: {server_errors[0]}") from server_errors[0]
        if not thread.is_alive():
            raise RuntimeError("バックグラウンドサーバーのスレッドが予期せず終了しました。")
        if not bool(getattr(server, "started", False)):
            time.sleep(0.05)
            continue
        try:
            with opener.open(url, timeout=1.0) as resp:
                if resp.status < 500:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                return
            last_err = exc
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)

    raise TimeoutError(f"サーバー ({url}) が {timeout:.0f} 秒以内に応答しませんでした: {last_err}")


def _offer_browser_fallback(error: BaseException) -> None:
    """Notify user of WebView2/pywebview failure and offer launching start.bat in the default browser."""
    start_bat = BASE_DIR / "start.bat"
    if start_bat.exists():
        msg = (
            "CrystalLM のデスクトップ画面（pywebview / Edge WebView2）の初期化に失敗しました。\n\n"
            f"原因: {type(error).__name__}: {error}\n\n"
            f"詳細ログ: {LOG_PATH}\n\n"
            "代わりに通常のブラウザ版（start.bat）を起動しますか？"
        )
        # MB_YESNO (0x04) | MB_ICONWARNING (0x30)
        choice = _show_message_box("CrystalLM - WebView2 初期化エラー", msg, 0x04 | 0x30)
        if choice == 6:  # IDYES
            try:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(start_bat)],
                    cwd=str(BASE_DIR),
                )
            except Exception as launch_exc:
                logging.error("Failed to launch start.bat fallback: %s", launch_exc)
    else:
        msg = (
            "CrystalLM のデスクトップ画面（pywebview / Edge WebView2）の初期化に失敗しました。\n\n"
            f"原因: {type(error).__name__}: {error}\n\n"
            f"詳細ログ: {LOG_PATH}\n\n"
            "Microsoft Edge WebView2 Runtime がインストールされているか確認してください。"
        )
        _show_message_box("CrystalLM - WebView2 初期化エラー", msg, 0x10)


def main() -> int:
    _setup_stdio_and_logging()
    _install_excepthook()
    logging.info("Starting CrystalLM desktop app (base_dir=%s)", BASE_DIR)

    try:
        import uvicorn
        import main as app_main
    except Exception as exc:
        logging.exception("Failed to import server modules")
        _show_message_box(
            "CrystalLM - 起動エラー",
            f"サーバーモジュールの読み込みに失敗しました。\n\n{type(exc).__name__}: {exc}\n\n"
            f"詳細ログ: {LOG_PATH}",
            0x10,
        )
        return 1

    try:
        import webview
    except Exception as exc:
        logging.exception("Failed to import pywebview")
        _offer_browser_fallback(exc)
        return 1

    host = DEFAULT_HOST
    port = _find_available_port(host, DEFAULT_PORT)
    if port != DEFAULT_PORT:
        logging.info("Port %d is busy; using available port %d", DEFAULT_PORT, port)
    else:
        logging.info("Using default port %d", port)

    base_url = f"http://{host}:{port}"
    window_url = _build_app_url(host, port)
    logging.info("Single-source UI path: %s", INDEX_HTML_PATH)
    config = uvicorn.Config(
        app=app_main.app,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
        use_colors=False,
        lifespan="on",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    # Disable signal handler registration because uvicorn runs in a background thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    server_errors: list[BaseException] = []

    def _run_server() -> None:
        try:
            server.run()
        except BaseException as exc:
            server_errors.append(exc)
            logging.exception("Uvicorn server thread crashed")

    server_thread = threading.Thread(target=_run_server, name="crystallm-uvicorn", daemon=True)
    server_thread.start()

    shutdown_done = threading.Event()

    def _shutdown_server() -> None:
        if shutdown_done.is_set():
            return
        shutdown_done.set()
        logging.info("Shutting down embedded server on %s", base_url)
        try:
            harness = getattr(app_main, "harness", None)
            if harness is not None and harness.is_running():
                harness._stop_event.set()
        except Exception:
            logging.exception("Failed to signal harness stop event")
        server.should_exit = True
        server_thread.join(timeout=3.0)
        if server_thread.is_alive():
            logging.warning("Server thread still alive; forcing exit")
            server.force_exit = True
            server_thread.join(timeout=1.5)
        logging.info("Embedded server shutdown complete")

    try:
        _wait_for_server_ready(host, port, server_thread, server, server_errors, timeout=SERVER_READY_TIMEOUT)
        logging.info("Embedded server ready at %s (window url=%s)", base_url, window_url)

        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True

        win_w, win_h, min_w, min_h = _compute_window_geometry()
        window = webview.create_window(
            title="CrystalLM",
            url=window_url,
            width=win_w,
            height=win_h,
            min_size=(min_w, min_h),
            resizable=True,
            background_color=BACKGROUND_COLOR,
            text_select=True,
        )
        if window is None:
            raise RuntimeError("webview.create_window() returned None")

        def _on_closed() -> None:
            logging.info("Window closed event received")
            _shutdown_server()

        window.events.closed += _on_closed

        logging.info(
            "Launching Edge WebView2 window (%dx%d, min %dx%d, storage=%s)",
            win_w,
            win_h,
            min_w,
            min_h,
            STORAGE_DIR,
        )
        webview.start(
            gui="edgechromium",
            private_mode=False,
            storage_path=str(STORAGE_DIR),
            debug=False,
        )
        return 0
    except Exception as exc:
        logging.exception("Desktop app failed during startup/runtime")
        _shutdown_server()
        _offer_browser_fallback(exc)
        return 1
    finally:
        _shutdown_server()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        _setup_stdio_and_logging()
        logging.exception("Fatal top-level exception")
        _show_message_box(
            "CrystalLM - 起動エラー",
            f"致命的なエラーが発生しました。\n\n{type(exc).__name__}: {exc}\n\n"
            f"詳細ログ: {LOG_PATH}",
            0x10,
        )
        raise SystemExit(1)

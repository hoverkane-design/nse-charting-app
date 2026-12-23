"""
Hardened PyWebView subprocess wrapper & crash-safe logging for NSE Pro Charting Terminal.

Solves four major stability bugs in lightweight-charts 2.1 + pywebview 6.x on Windows:
1. `PyWV.loop()` crashes permanently on Windows WebView2 whenever ANY JS error occurs,
   because `lightweight_charts` runs `eval(str(e))` and indexes `msg['line']` / `msg['column']`
   (which EdgeChromium Error objects do not have -> KeyError kills the loop thread).
2. Under `pythonw.exe` (Desktop shortcut launch with no console window), `sys.stdout` and
   `sys.stderr` are `None`, which can crash libraries that write to stdout/stderr.
3. Unhandled errors on `_~_~RETURN~_~_` JS calls leave the parent deadlocked waiting on
   `return_queue.get()`.
4. Launching on smaller laptop screens (e.g. 1366x768) can clip a fixed 1480x890 window.
"""

from __future__ import annotations

import io
import logging
import multiprocessing as mp
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
LOG_DIR = APP_DIR / "logs"


class _StreamToLogger(io.TextIOBase):
    """Redirect stdout/stderr safely into logging when launched via pythonw.exe."""

    def __init__(self, logger: logging.Logger, level: int) -> None:
        self._logger = logger
        self._level = level
        self._buf = ""

    def write(self, message: str) -> int:
        if not message:
            return 0
        self._buf += message
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                self._logger.log(self._level, line)
        return len(message)

    def flush(self) -> None:
        if self._buf.strip():
            self._logger.log(self._level, self._buf.strip())
            self._buf = ""

    def isatty(self) -> bool:
        return False


def setup_crash_logging(process_name: str = "nse_chart_app", log_dir: Path = LOG_DIR) -> Path:
    """Configure rotating file logging and guard None stdout/stderr under pythonw.exe."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{process_name}.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    has_file = any(
        isinstance(h, RotatingFileHandler) and Path(getattr(h, "baseFilename", "")) == log_file
        for h in root.handlers
    )
    if not has_file:
        fh = RotatingFileHandler(
            log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)

    # Keep console logging only when a real console stream exists
    if sys.stderr is not None:
        has_stream = any(
            isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
            for h in root.handlers
        )
        if not has_stream:
            sh = logging.StreamHandler(sys.stderr)
            sh.setFormatter(fmt)
            root.addHandler(sh)

    # Under pythonw.exe, sys.stdout and sys.stderr are None -> redirect safely to file logger
    stdio_logger = logging.getLogger(f"{process_name}.stdio")
    if sys.stdout is None:
        sys.stdout = _StreamToLogger(stdio_logger, logging.INFO)  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _StreamToLogger(stdio_logger, logging.WARNING)  # type: ignore[assignment]

    def _excepthook(exc_type, exc_val, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            return
        root.critical(
            "Unhandled exception in %s:\n%s",
            process_name,
            "".join(traceback.format_exception(exc_type, exc_val, exc_tb)),
        )

    def _thread_excepthook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        root.error(
            "Unhandled thread exception (%s):\n%s",
            args.thread.name if args.thread else "unknown",
            "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)),
        )

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    return log_file


def show_error_dialog(title: str, message: str) -> None:
    """Display a native Windows message box if a fatal startup error occurs with no console."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, str(message), str(title), 0x10)  # MB_ICONERROR
    except Exception:
        pass


def run_safe_pywv(q: Any, emit_q: Any, return_q: Any, loaded_event: Any) -> None:
    """
    Spawn-safe top-level multiprocessing entry point for the hardened PyWebView subprocess.
    """
    setup_crash_logging("nse_webview")
    wv_logger = logging.getLogger("nse_webview")

    import webview
    from lightweight_charts import abstract
    from lightweight_charts.chart import CallbackAPI, PyWV
    from webview.errors import JavascriptException

    class _SafePyWV(PyWV):
        def create_window(
            self,
            width,
            height,
            x,
            y,
            screen=None,
            on_top=False,
            maximize=False,
            title="",
        ):
            try:
                screens = webview.screens
                target_screen = screens[screen] if (screen is not None and screen < len(screens)) else (screens[0] if screens else None)
                if target_screen is not None:
                    max_w = max(800, int(target_screen.width) - 40)
                    max_h = max(600, int(target_screen.height) - 70)
                    if maximize:
                        width, height = max_w, max_h
                    else:
                        width = min(int(width), max_w)
                        height = min(int(height), max_h)
            except Exception as exc:
                wv_logger.warning("Screen size query failed, using default dimensions: %s", exc)
                target_screen = None

            win = webview.create_window(
                title,
                url=abstract.INDEX,
                js_api=self.callback_api,
                width=width,
                height=height,
                x=x,
                y=y,
                screen=target_screen if screen is not None else None,
                on_top=on_top,
                background_color="#0d1117",
            )
            self.windows.append(win)
            win.events.loaded += lambda: self.loaded_event.set()
            win.events.closed += self._on_window_closed

        def _on_window_closed(self) -> None:
            self.is_alive = False
            try:
                self.emit_queue.put_nowait("exit")
            except Exception:
                pass
            try:
                # Unblock self.queue.get() so the loop thread exits cleanly
                self.queue.put_nowait(("shutdown", None))
            except Exception:
                pass

        def loop(self):
            while self.is_alive:
                try:
                    i, arg = self.queue.get()
                except (EOFError, OSError, ValueError):
                    break

                if i == "shutdown":
                    break

                if i == "start":
                    try:
                        webview.start(debug=arg, func=self.loop)
                    except Exception as exc:
                        wv_logger.exception("webview.start exited with error: %s", exc)
                    finally:
                        self.is_alive = False
                        try:
                            self.emit_queue.put_nowait("exit")
                        except Exception:
                            pass
                    return

                if i == "create_window":
                    try:
                        self.create_window(*arg)
                    except Exception as exc:
                        wv_logger.exception("create_window failed: %s", exc)
                    continue

                if not isinstance(i, int) or i < 0 or i >= len(self.windows):
                    continue

                window = self.windows[i]
                if arg == "show":
                    try:
                        window.show()
                    except Exception as exc:
                        wv_logger.warning("window.show failed: %s", exc)
                    continue
                if arg == "hide":
                    try:
                        window.hide()
                    except Exception as exc:
                        wv_logger.warning("window.hide failed: %s", exc)
                    continue

                wants_return = isinstance(arg, str) and "_~_~RETURN~_~_" in arg
                script = arg[14:] if wants_return else arg
                try:
                    res = window.evaluate_js(script)
                    if wants_return:
                        self.return_queue.put(res)
                except JavascriptException as exc:
                    # NEVER kill the PyWV loop thread on a JS exception!
                    preview = (script[:220] + "...") if isinstance(script, str) and len(script) > 220 else script
                    wv_logger.warning("Caught JS exception (recovered): %s | script=%r", exc, preview)
                    if wants_return:
                        self.return_queue.put(None)
                except KeyError:
                    # Window already destroyed
                    if wants_return:
                        self.return_queue.put(None)
                    self.is_alive = False
                    return
                except Exception as exc:
                    wv_logger.warning("evaluate_js error (recovered): %s", exc)
                    if wants_return:
                        self.return_queue.put(None)
                    if not self.is_alive:
                        return

    # Instantiate hardened PyWV (runs loop() in __init__)
    _SafePyWV(q, emit_q, return_q, loaded_event)


def install_safe_webview() -> None:
    """
    Patch lightweight_charts.Chart.WV so it always spawns `run_safe_pywv` instead of
    the upstream `PyWV` (which crashes permanently on any JS error on EdgeChromium).
    Must be called BEFORE instantiating `Chart(...)`.
    """
    from lightweight_charts.chart import Chart, WebviewHandler

    def _safe_reset(self: WebviewHandler) -> None:
        self.loaded_event = mp.Event()
        self.return_queue = mp.Queue()
        self.function_call_queue = mp.Queue()
        self.emit_queue = mp.Queue()
        self.wv_process = mp.Process(
            target=run_safe_pywv,
            args=(
                self.function_call_queue,
                self.emit_queue,
                self.return_queue,
                self.loaded_event,
            ),
            daemon=True,
        )
        self.max_window_num = -1

    WebviewHandler._reset = _safe_reset  # type: ignore[method-assign]
    Chart.WV._reset()

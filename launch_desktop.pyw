"""
Desktop Launcher for NSE Pro Charting Terminal (no console window).

Run via `.venv/Scripts/pythonw.exe launch_desktop.pyw` from the Desktop shortcut.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _set_windows_app_id() -> None:
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "NSE.ProChartingTerminal.Desktop.1"
        )
    except Exception:
        pass


if __name__ == "__main__":
    _set_windows_app_id()
    from app import main

    main()

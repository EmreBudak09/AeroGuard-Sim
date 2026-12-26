"""Entry point for the AeroGuard-Sim PySide6 desktop application."""

from __future__ import annotations

import sys

# Pre-import NumPy/Matplotlib/PyTorch before PySide6 to avoid Shiboken
# import-hook conflicts with dateutil/six inside Qt applications.
import matplotlib.figure  # noqa: F401
import numpy  # noqa: F401
import torch  # noqa: F401
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from ui.theme import LIGHT_STYLESHEET


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AeroGuard-Sim")
    app.setStyleSheet(LIGHT_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

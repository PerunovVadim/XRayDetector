from __future__ import annotations

import sys
from pathlib import Path

from PySide6 import QtGui, QtWidgets


ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR

if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from lmmed.app.ui_qt.app_shell import AppShell


def run() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("LMMed")
    app.setWindowIcon(QtGui.QIcon())

    window = AppShell()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run())

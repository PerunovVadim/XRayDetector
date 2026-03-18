from __future__ import annotations

import sys
from pathlib import Path

import uvicorn


ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR

if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))


def run() -> int:
    uvicorn.run("lmmed.server.app:app", host="127.0.0.1", port=8000, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

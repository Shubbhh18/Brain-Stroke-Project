from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> int:
    p = subprocess.run(cmd, check=False)
    return int(p.returncode)


def main() -> None:
    req = Path("requirements.txt")
    if not req.exists():
        print("requirements.txt not found in project root.")
        sys.exit(2)

    print("## Installing project dependencies")
    rc = _run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    if rc != 0:
        sys.exit(rc)

    rc = _run([sys.executable, "-m", "pip", "install", "-r", str(req)])
    if rc != 0:
        sys.exit(rc)

    # Torch is installed separately so GPU/CPU build choice stays explicit.
    code = "import cv2, numpy, pandas, sklearn, albumentations, timm; print('deps_ok')"
    rc = _run([sys.executable, "-c", code])
    sys.exit(rc)


if __name__ == "__main__":
    main()


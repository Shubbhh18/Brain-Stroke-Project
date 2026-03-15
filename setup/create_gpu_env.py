from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple


ENV_NAME = "stroke_gpu_env"


def _run(cmd: list[str]) -> int:
    p = subprocess.run(cmd, check=False)
    return int(p.returncode)


def _find_preferred_python() -> tuple[list[str], str]:
    """
    Prefer Python 3.11 for CUDA PyTorch wheels on Windows if available via the `py` launcher.
    Returns (command_prefix, description).
    """
    if platform.system().lower().startswith("win"):
        # Try the Windows python launcher first
        rc = subprocess.run(["py", "-3.11", "-c", "import sys; print(sys.version)"], capture_output=True, text=True).returncode
        if rc == 0:
            return ["py", "-3.11"], "py -3.11"
    # Fallback to current interpreter
    return [sys.executable], sys.executable


def main() -> None:
    root = Path(".").resolve()
    env_dir = (root / ENV_NAME).resolve()

    if env_dir.exists():
        print(f"Virtual environment already exists at: {env_dir}")
    else:
        py_cmd, py_desc = _find_preferred_python()
        print(f"Creating virtual environment '{ENV_NAME}' using: {py_desc}")
        rc = _run([*py_cmd, "-m", "venv", str(env_dir)])
        if rc != 0:
            print("Failed to create venv.")
            sys.exit(rc)

    print("")
    if platform.system().lower().startswith("win"):
        print("Activation (Windows PowerShell):")
        print(f"{ENV_NAME}\\Scripts\\Activate.ps1")
        print("")
        print("Activation (Windows cmd):")
        print(f"{ENV_NAME}\\Scripts\\activate.bat")
    else:
        print("Activation (Linux/macOS):")
        print(f"source {ENV_NAME}/bin/activate")

    sys.exit(0)


if __name__ == "__main__":
    main()


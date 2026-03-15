from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


ENV_NAME = "stroke_gpu_env"


def _run(cmd: List[str], cwd: Path | None = None) -> int:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    return int(p.returncode)


def _venv_python(root: Path) -> Path:
    if platform.system().lower().startswith("win"):
        return root / ENV_NAME / "Scripts" / "python.exe"
    return root / ENV_NAME / "bin" / "python"


def _create_env(root: Path) -> int:
    env_dir = root / ENV_NAME
    if env_dir.exists():
        print(f"Virtual environment already exists: {env_dir}")
        return 0
    # Prefer Python 3.11 via py launcher on Windows, else local project Python 3.11, else current python
    if platform.system().lower().startswith("win"):
        try:
            rc = subprocess.run(["py", "-3.11", "-c", "import sys; print(sys.version)"], capture_output=True, text=True).returncode
            if rc == 0:
                return _run(["py", "-3.11", "-m", "venv", str(env_dir)])
        except Exception:
            pass
        local_py = (root / ".python311" / "python.exe")
        if local_py.exists():
            return _run([str(local_py), "-m", "venv", str(env_dir)])
        user_py = Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe"
        if user_py.exists():
            return _run([str(user_py), "-m", "venv", str(env_dir)])
    return _run([sys.executable, "-m", "venv", str(env_dir)])


def main() -> None:
    root = Path(".").resolve()

    print("Step 1 -> Python compatibility check")
    _run([sys.executable, "setup/check_python_compatibility.py"], cwd=root)

    print("")
    print("Step 2 -> Create virtual environment:", ENV_NAME)
    rc = _create_env(root)
    if rc != 0 and platform.system().lower().startswith("win"):
        # Attempt to install local Python 3.11 into the project folder, then retry.
        print("")
        print("Python 3.11 not found. Installing local Python 3.11 into .python311 and retrying venv creation...")
        rc_py = _run([sys.executable, "setup/install_local_python311.py"], cwd=root)
        if rc_py == 0:
            rc = _create_env(root)
    if rc != 0:
        raise SystemExit(rc)

    vpy = _venv_python(root)
    if not vpy.exists():
        raise SystemExit(f"Venv python not found at: {vpy}")

    print("")
    print("Step 3 -> Install project dependencies into venv")
    rc = _run([str(vpy), "setup/install_project_dependencies.py"], cwd=root)
    if rc != 0:
        raise SystemExit(rc)

    print("")
    print("Step 4 -> Install CUDA-enabled PyTorch into venv")
    rc = _run([str(vpy), "setup/install_cuda_pytorch.py"], cwd=root)
    if rc != 0:
        raise SystemExit(rc)

    print("")
    print("Step 5 -> GPU diagnostic + readiness tests")
    _run([str(vpy), "utils/diagnose_gpu.py"], cwd=root)
    rc = _run([str(vpy), "utils/check_gpu.py"], cwd=root)
    if rc != 0:
        raise SystemExit(rc)
    rc = _run([str(vpy), "utils/test_training_gpu.py"], cwd=root)
    if rc != 0:
        raise SystemExit(rc)

    print("")
    print("---")
    print("")
    print("## Environment Setup Complete")
    print("")
    # Show interpreter used
    ver_out = subprocess.run([str(vpy), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"], capture_output=True, text=True)
    py_ver = (ver_out.stdout or "").strip()
    print("Python Version:", py_ver)
    print("Device Ready: GPU (if CUDA checks above passed)")
    print("-----------------")

    print("")
    print("Activate the environment, then train:")
    if platform.system().lower().startswith("win"):
        print(f"{ENV_NAME}\\Scripts\\Activate.ps1")
    else:
        print(f"source {ENV_NAME}/bin/activate")
    print("python training/train_classifier.py --model efficientnet_b4")


if __name__ == "__main__":
    main()


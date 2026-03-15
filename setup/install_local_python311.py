from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


PY311_VERSION = "3.11.9"
PYTHON_ORG_URL = f"https://www.python.org/ftp/python/{PY311_VERSION}/python-{PY311_VERSION}-amd64.exe"


def _known_python311_paths(root: Path) -> list[Path]:
    local_appdata = Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe"
    return [
        (root / ".python311" / "python.exe").resolve(),
        local_appdata.resolve(),
    ]


def main() -> None:
    if not platform.system().lower().startswith("win"):
        raise SystemExit("This installer currently supports Windows only.")

    root = Path(".").resolve()
    target_dir = (root / ".python311").resolve()
    installer_path = (root / "setup" / f"python-{PY311_VERSION}-amd64.exe").resolve()

    for known_python in _known_python311_paths(root):
        if known_python.exists():
            print(f"Python 3.11 already present: {known_python}")
            sys.exit(0)

    target_dir.mkdir(parents=True, exist_ok=True)

    print("## Downloading Python 3.11 installer")
    print("URL:", PYTHON_ORG_URL)
    print("To:", installer_path)

    # Use PowerShell Invoke-WebRequest (present by default on Windows)
    dl_cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        f"Invoke-WebRequest -Uri '{PYTHON_ORG_URL}' -OutFile '{installer_path}'",
    ]
    rc = subprocess.run(dl_cmd, check=False).returncode
    if rc != 0 or not installer_path.exists():
        raise SystemExit("Failed to download Python installer.")

    print("")
    print("## Installing Python 3.11 locally (project folder)")
    print("TargetDir:", str(target_dir))

    # Per-user install into a custom directory (no PATH modifications).
    # Note: the official installer supports TargetDir; InstallAllUsers=0 avoids admin.
    install_cmd = [
        str(installer_path),
        "/quiet",
        "InstallAllUsers=0",
        "PrependPath=0",
        "Include_test=0",
        "SimpleInstall=1",
        f"TargetDir={target_dir}",
    ]
    rc2 = subprocess.run(install_cmd, check=False).returncode
    if rc2 != 0:
        raise SystemExit(f"Python installer failed with exit code {rc2}")

    target_python = None
    for known_python in _known_python311_paths(root):
        if known_python.exists():
            target_python = known_python
            break
    if target_python is None:
        raise SystemExit("Install finished but python.exe was not found in an expected Python 3.11 location.")

    # Verify
    ver = subprocess.run([str(target_python), "-c", "import sys; print(sys.version)"], capture_output=True, text=True, check=False)
    print("")
    print("## Local Python 3.11 installed")
    print(ver.stdout.strip() or ver.stderr.strip())


if __name__ == "__main__":
    main()


from __future__ import annotations

import subprocess
import sys


CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu121"


def _run(cmd: list[str]) -> int:
    p = subprocess.run(cmd, check=False)
    return int(p.returncode)


def main() -> None:
    print("## Installing CUDA-enabled PyTorch (cu121)")
    print("Python:", sys.version.replace("\n", " "))
    print("")

    _run([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"])

    rc = _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "torch",
            "torchvision",
            "torchaudio",
            "--index-url",
            CUDA_INDEX_URL,
        ]
    )
    if rc != 0:
        print("")
        print("CUDA PyTorch installation failed.")
        print("Common cause on Windows: using Python 3.13 (CUDA wheels may not be available).")
        print("Recommended: install Python 3.11 and rerun setup_full_environment.py.")
        sys.exit(rc)

    print("")
    print("## Verifying CUDA")
    verify = "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('cuda_version', torch.version.cuda)"
    rc2 = _run([sys.executable, "-c", verify])
    sys.exit(rc2)


if __name__ == "__main__":
    main()


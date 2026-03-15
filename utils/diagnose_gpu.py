from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple


def _run(cmd: list[str], timeout_s: int = 15) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or "").strip() if e.stdout else "", (e.stderr or "").strip() if e.stderr else "timeout"


@dataclass
class GpuDiagnosis:
    os: str
    python: str
    nvidia_smi_found: bool
    nvidia_smi_ok: bool
    nvidia_smi_output: str
    nvcc_found: bool
    nvcc_ok: bool
    nvcc_output: str
    cuda_path_env: Optional[str]
    pytorch_version: str
    pytorch_cuda_available: bool
    pytorch_cuda_version: Optional[str]
    pytorch_gpu_name: Optional[str]
    pytorch_gpu_total_mem_gb: Optional[float]


def diagnose() -> GpuDiagnosis:
    os_name = f"{platform.system()} {platform.release()} ({platform.version()})"
    py = sys.version.replace("\n", " ")

    nvidia_smi_path = shutil.which("nvidia-smi")
    nvidia_smi_found = nvidia_smi_path is not None
    smi_rc, smi_out, smi_err = _run(["nvidia-smi"]) if nvidia_smi_found else (127, "", "nvidia-smi not found")
    nvidia_smi_ok = smi_rc == 0
    nvidia_smi_output = smi_out if smi_out else smi_err

    nvcc_path = shutil.which("nvcc")
    nvcc_found = nvcc_path is not None
    nvcc_rc, nvcc_out, nvcc_err = _run(["nvcc", "--version"]) if nvcc_found else (127, "", "nvcc not found")
    nvcc_ok = nvcc_rc == 0
    nvcc_output = nvcc_out if nvcc_out else nvcc_err

    cuda_path_env = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")

    try:
        import torch  # type: ignore

        torch_ver = getattr(torch, "__version__", "unknown")
        cuda_avail = bool(torch.cuda.is_available())
        cuda_ver = getattr(torch.version, "cuda", None)

        gpu_name = None
        total_gb = None
        if cuda_avail:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                total_gb = float(props.total_memory) / (1024**3)
            except Exception:
                gpu_name = None
                total_gb = None
    except Exception as e:
        torch_ver = f"import_error: {e}"
        cuda_avail = False
        cuda_ver = None
        gpu_name = None
        total_gb = None

    return GpuDiagnosis(
        os=os_name,
        python=py,
        nvidia_smi_found=nvidia_smi_found,
        nvidia_smi_ok=nvidia_smi_ok,
        nvidia_smi_output=nvidia_smi_output,
        nvcc_found=nvcc_found,
        nvcc_ok=nvcc_ok,
        nvcc_output=nvcc_output,
        cuda_path_env=cuda_path_env,
        pytorch_version=str(torch_ver),
        pytorch_cuda_available=bool(cuda_avail),
        pytorch_cuda_version=str(cuda_ver) if cuda_ver is not None else None,
        pytorch_gpu_name=gpu_name,
        pytorch_gpu_total_mem_gb=total_gb,
    )


def main() -> None:
    d = diagnose()
    print("## GPU Diagnostic")
    print("")
    print(f"OS: {d.os}")
    print(f"Python: {d.python}")
    print("")
    print(f"NVIDIA GPU/Driver (nvidia-smi) found: {d.nvidia_smi_found}")
    print(f"nvidia-smi OK: {d.nvidia_smi_ok}")
    if d.nvidia_smi_output:
        print("--- nvidia-smi output ---")
        print(d.nvidia_smi_output)
        print("-------------------------")
    print("")
    print(f"CUDA Toolkit (nvcc) found: {d.nvcc_found}")
    print(f"nvcc OK: {d.nvcc_ok}")
    if d.nvcc_output:
        print("--- nvcc output ---")
        print(d.nvcc_output)
        print("-------------------")
    print("")
    print("CUDA_PATH/CUDA_HOME:", d.cuda_path_env)
    print("")
    print("PyTorch version:", d.pytorch_version)
    print("CUDA available:", d.pytorch_cuda_available)
    if d.pytorch_cuda_available:
        print("GPU Name:", d.pytorch_gpu_name)
        print("PyTorch CUDA version:", d.pytorch_cuda_version)
        if d.pytorch_gpu_total_mem_gb is not None:
            print(f"Total GPU memory: {d.pytorch_gpu_total_mem_gb:.2f} GB")

    # machine-readable output for setup script
    print("")
    print("## JSON")
    print(json.dumps(asdict(d), indent=2))


if __name__ == "__main__":
    main()


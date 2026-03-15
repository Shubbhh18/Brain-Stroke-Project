from __future__ import annotations

import sys


SUPPORTED = {(3, 10), (3, 11), (3, 12)}


def main() -> None:
    v = sys.version_info
    current = f"{v.major}.{v.minor}.{v.micro}"
    major_minor = (v.major, v.minor)

    ok = major_minor in SUPPORTED
    status = "Supported for CUDA PyTorch wheels" if ok else "Not recommended for CUDA PyTorch"
    recommended = "Python 3.11"

    print("---")
    print("")
    print("## Python Compatibility Check")
    print("")
    print(f"Current Python Version: {v.major}.{v.minor}")
    print(f"Full Version: {current}")
    print(f"Status: {status}")
    if not ok:
        print(f"Recommended Version: {recommended}")
    print("--------------------------------")

    # exit code: 0 = supported, 2 = not recommended
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()


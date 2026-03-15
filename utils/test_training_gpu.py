from __future__ import annotations

import torch
import torch.nn as nn


def main() -> None:
    print("## Training Readiness Test (GPU)")
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in PyTorch. Run setup/setup_full_environment.py first.")

    device = torch.device("cuda")
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 3, 1),
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    x = torch.randn(4, 3, 128, 128, device=device)
    target = torch.randn(4, 3, 128, 128, device=device)

    model.train()
    optim.zero_grad(set_to_none=True)
    out = model(x)
    loss = criterion(out, target)
    loss.backward()
    optim.step()
    torch.cuda.synchronize()

    print("Forward/backward step: OK")
    print("Loss:", float(loss.item()))


if __name__ == "__main__":
    main()


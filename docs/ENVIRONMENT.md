# Environment (verified 2026-10-13)

## Hardware
- Host: Windows 11 PC running WSL2 (kernel 6.6.87.2-microsoft-standard-WSL2), Ubuntu 24.04.4 LTS
- CPU: AMD Ryzen 7 9800X3D (8 cores / 16 threads), about 45 GB RAM visible to WSL
- GPU: NVIDIA GeForce RTX 5070, 12 GB (Blackwell, compute capability 12.0), Windows driver 617.42. An Ollama service may hold 1-2 GB of GPU memory.

## Software (exact versions in `uv.lock`)
- uv 0.11.7, Python 3.12.3 (pinned in `.python-version`)
- torch 2.11.0+cu128 (from the PyTorch cu128 index, set in `pyproject.toml`). Its arch list includes `sm_120`, which the RTX 5070 needs; older builds without `sm_120` do not run on this GPU.
- vmas 1.5.2, numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2, pyyaml 6.0.3, pytest 9.1.1 (gym 0.26.2 comes in as a VMAS dependency)

## Checks that were run
- `torch.cuda.is_available()` is True; device name RTX 5070, capability (12, 0); a 4096x4096 matmul on the GPU runs.
- `uv run python scripts/smoke_vmas.py`: VMAS balance with 4 agents, observation size 16, action space Box(-1, 1, (2,)). Random-action stepping with 600 environments: about 61k env-steps/s on the GPU and about 103k env-steps/s on the CPU. VMAS is bound by Python overhead at this size, so environments run on the **CPU** and networks train on the **GPU** (`env_device: cpu`, `train_device: cuda`).
- Training smoke test (300k frames): about 2.6 s per 600-episode iteration after warm-up.

## Setup from scratch
```bash
uv sync                 # creates .venv from uv.lock
uv run pytest -q        # unit tests
uv run python scripts/smoke_vmas.py
```

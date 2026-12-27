import torch
from torch import nn
from pathlib import Path
from datetime import datetime


def get_device() -> torch.device:
    """Best available device: CUDA if present, else MPS (Apple Silicon), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_run_name(model_name: str, hidden_size: int, num_layers: int,
                  lr: float, seed: int, with_timestamp: bool = True) -> str:
    name = f"{model_name}_h{hidden_size}_l{num_layers}_lr{lr}_s{seed}"
    if with_timestamp:
        name += f"_{datetime.now():%Y%m%d-%H%M%S}"
    return name


def save_model(model: nn.Module, path: str | Path) -> None:
    """Save only the weights (state_dict): small file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    run_name: str,
    best_f1: float,
) -> None:
    """Save a full training checkpoint (weights + optimizer + epoch + history) to resume later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "run_name": run_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_f1": best_f1,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load a checkpoint; restores model/optimizer if provided, returns the full dict."""
    ckpt = torch.load(path, map_location=map_location)
    if model is not None:
        model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt
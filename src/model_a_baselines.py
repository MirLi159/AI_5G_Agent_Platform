import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.live_pm_adapter import MODEL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBUST_MODEL_PATH = PROJECT_ROOT / "models" / "model_a_robust_zscore.joblib"
AUTOENCODER_MODEL_PATH = PROJECT_ROOT / "models" / "model_a_autoencoder.pt"
TRAINING_QUANTILE = 0.98


def _numeric_matrix(data: pd.DataFrame) -> np.ndarray:
    return data[MODEL_FEATURES].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)


def _impute(matrix: np.ndarray, medians: np.ndarray) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float32).copy()
    invalid = ~np.isfinite(result)
    if invalid.any():
        result[invalid] = np.broadcast_to(medians, result.shape)[invalid]
    return result


def fit_robust_zscore(
    train: pd.DataFrame,
    path: str | Path = ROBUST_MODEL_PATH,
) -> tuple[dict[str, Any], dict[str, float]]:
    started = time.perf_counter()
    matrix = _numeric_matrix(train)
    medians = np.nanmedian(matrix, axis=0)
    matrix = _impute(matrix, medians)
    mad_scale = 1.4826 * np.median(np.abs(matrix - medians), axis=0)
    q25, q75 = np.quantile(matrix, [0.25, 0.75], axis=0)
    iqr_scale = (q75 - q25) / 1.349
    std_scale = np.std(matrix, axis=0)
    scales = np.where(mad_scale > 1e-6, mad_scale, iqr_scale)
    scales = np.where(scales > 1e-6, scales, std_scale)
    scales = np.where(scales > 1e-6, scales, 1.0).astype(np.float32)
    medians = medians.astype(np.float32)
    train_scores = np.max(np.abs((matrix - medians) / scales), axis=1)
    threshold = float(np.quantile(train_scores, TRAINING_QUANTILE))
    bundle = {
        "model_key": "robust_zscore",
        "algorithm": "Median/MAD robust Z-score; maximum absolute feature score",
        "features": list(MODEL_FEATURES),
        "medians": medians,
        "scales": scales,
        "threshold": threshold,
        "threshold_policy": "98th percentile of chronological training scores",
        "training_rows": len(train),
        "has_ground_truth_labels": False,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    return bundle, {
        "training_seconds": time.perf_counter() - started,
        "threshold": threshold,
    }


def load_robust_zscore(
    path: str | Path = ROBUST_MODEL_PATH,
) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Robust Z-score model not found: {source}")
    return joblib.load(source)


def robust_zscore_scores(
    data: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
) -> np.ndarray:
    model = bundle or load_robust_zscore()
    medians = np.asarray(model["medians"], dtype=np.float32)
    scales = np.asarray(model["scales"], dtype=np.float32)
    matrix = _impute(_numeric_matrix(data), medians)
    return np.max(np.abs((matrix - medians) / scales), axis=1).astype(np.float32)


class KPIAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 16, hidden_dims: tuple[int, ...] = (12, 6, 3)):
        super().__init__()
        encoder_layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            encoder_layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        decoder_layers: list[nn.Module] = []
        for width in reversed(hidden_dims[:-1]):
            decoder_layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        decoder_layers.append(nn.Linear(previous, input_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


def _autoencoder_preprocessor(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(matrix, axis=0)
    filled = _impute(matrix, medians)
    q25, q75 = np.quantile(filled, [0.25, 0.75], axis=0)
    scales = q75 - q25
    std_scale = np.std(filled, axis=0)
    scales = np.where(scales > 1e-6, scales, std_scale)
    scales = np.where(scales > 1e-6, scales, 1.0)
    return medians.astype(np.float32), scales.astype(np.float32)


def _normalize_autoencoder(
    matrix: np.ndarray,
    medians: np.ndarray,
    scales: np.ndarray,
    clip_value: float,
) -> np.ndarray:
    filled = _impute(matrix, medians)
    normalized = (filled - medians) / scales
    return np.clip(normalized, -clip_value, clip_value).astype(np.float32)


def _resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _mean_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    rows = 0
    with torch.inference_mode():
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            loss = torch.mean((model(batch) - batch) ** 2, dim=1)
            total += float(loss.sum().item())
            rows += len(batch)
    return total / rows if rows else float("nan")


def train_autoencoder(
    train: pd.DataFrame,
    path: str | Path = AUTOENCODER_MODEL_PATH,
    *,
    epochs: int = 40,
    batch_size: int = 512,
    patience: int = 6,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(train) < 100:
        raise ValueError("Autoencoder requires at least 100 chronological training rows")
    started = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    target_device = _resolve_device(device)
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    raw_matrix = _numeric_matrix(train)
    medians, scales = _autoencoder_preprocessor(raw_matrix)
    clip_value = 10.0
    matrix = _normalize_autoencoder(raw_matrix, medians, scales, clip_value)
    holdout_start = max(int(len(matrix) * 0.90), 1)
    fit_matrix = matrix[:holdout_start]
    validation_matrix = matrix[holdout_start:]
    if not len(validation_matrix):
        validation_matrix = fit_matrix[-1:]

    generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(
        TensorDataset(torch.from_numpy(fit_matrix)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=target_device.type == "cuda",
        num_workers=0,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_matrix)),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=target_device.type == "cuda",
        num_workers=0,
    )
    hidden_dims = (12, 6, 3)
    model = KPIAutoencoder(len(MODEL_FEATURES), hidden_dims).to(target_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=1e-5
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_rows = 0
        for (batch,) in fit_loader:
            batch = batch.to(target_device, non_blocking=target_device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(batch) - batch) ** 2)
            loss.backward()
            optimizer.step()
            train_total += float(loss.item()) * len(batch)
            train_rows += len(batch)
        validation_loss = _mean_loss(model, validation_loader, target_device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_total / train_rows,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("Autoencoder training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    runtime = AutoencoderRuntime(
        model=model,
        device=target_device,
        medians=medians,
        scales=scales,
        threshold=float("inf"),
        clip_value=clip_value,
    )
    train_scores = autoencoder_scores(train, runtime, batch_size=max(batch_size, 2048))
    threshold = float(np.quantile(train_scores, TRAINING_QUANTILE))
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(target_device) / 1024**2
        if target_device.type == "cuda"
        else 0.0
    )
    bundle: dict[str, Any] = {
        "model_key": "autoencoder",
        "algorithm": "Robust scaling + 16-12-6-3-6-12-16 reconstruction autoencoder",
        "features": list(MODEL_FEATURES),
        "hidden_dims": list(hidden_dims),
        "state_dict": best_state,
        "medians": medians.tolist(),
        "scales": scales.tolist(),
        "clip_value": clip_value,
        "threshold": threshold,
        "threshold_policy": "98th percentile of chronological training reconstruction error",
        "training_rows": len(train),
        "fit_rows": len(fit_matrix),
        "internal_validation_rows": len(validation_matrix),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": history,
        "has_ground_truth_labels": False,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, destination)
    return bundle, {
        "training_seconds": time.perf_counter() - started,
        "threshold": threshold,
        "device": str(target_device),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "history": history,
    }


def load_autoencoder(
    path: str | Path = AUTOENCODER_MODEL_PATH,
) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Autoencoder model not found: {source}")
    return torch.load(source, map_location="cpu", weights_only=False)


@dataclass
class AutoencoderRuntime:
    model: KPIAutoencoder
    device: torch.device
    medians: np.ndarray
    scales: np.ndarray
    threshold: float
    clip_value: float


def create_autoencoder_runtime(
    bundle: dict[str, Any] | None = None,
    *,
    device: str | torch.device | None = None,
) -> AutoencoderRuntime:
    payload = bundle or load_autoencoder()
    target_device = _resolve_device(device)
    hidden_dims = tuple(int(value) for value in payload["hidden_dims"])
    model = KPIAutoencoder(len(payload["features"]), hidden_dims)
    model.load_state_dict(payload["state_dict"])
    model.to(target_device).eval()
    return AutoencoderRuntime(
        model=model,
        device=target_device,
        medians=np.asarray(payload["medians"], dtype=np.float32),
        scales=np.asarray(payload["scales"], dtype=np.float32),
        threshold=float(payload["threshold"]),
        clip_value=float(payload["clip_value"]),
    )


def autoencoder_scores(
    data: pd.DataFrame,
    runtime: AutoencoderRuntime | None = None,
    *,
    batch_size: int = 8192,
) -> np.ndarray:
    active = runtime or create_autoencoder_runtime()
    matrix = _normalize_autoencoder(
        _numeric_matrix(data),
        active.medians,
        active.scales,
        active.clip_value,
    )
    results = []
    active.model.eval()
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            batch = torch.from_numpy(matrix[start : start + batch_size]).to(
                active.device, non_blocking=active.device.type == "cuda"
            )
            errors = torch.mean((active.model(batch) - batch) ** 2, dim=1)
            results.append(errors.detach().cpu().numpy())
    return (
        np.concatenate(results).astype(np.float32)
        if results
        else np.array([], dtype=np.float32)
    )

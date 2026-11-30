from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import DataLoader

from src.dataset import TARGET_COLS
from src.model import CRMF, soft_winsorize

VIDEO_LAYER_RE = re.compile(r"encoder\.layer\.(\d+)\.")

PAPER_TARGET: Dict[str, float] = {
    "spearman_rho": 0.5682,
    "kendall_tau_b": 0.4069,
    "c_index": 0.7183,
    "pearson_r": 0.5475,
    "mse": 0.6864,
}


class CRMFCollator:
    """Паддит аудио с маской и токенизирует тексты внутри батча."""

    def __init__(self, tokenizer: Any, max_text_len: int = 512) -> None:
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        videos = torch.stack([sample["pixel_values"] for sample in batch])
        targets = torch.stack([sample["targets"] for sample in batch])

        waveforms = [sample["audio_values"] for sample in batch]
        max_audio_len = max(max(wav.numel(), 400) for wav in waveforms)
        audios = torch.zeros((len(batch), max_audio_len), dtype=torch.float32)
        audio_mask = torch.zeros((len(batch), max_audio_len), dtype=torch.long)

        for idx, wav in enumerate(waveforms):
            length = wav.numel()
            audios[idx, :length] = wav
            audio_mask[idx, :length] = 1

        encoded = self.tokenizer(
            [sample["text"] or "" for sample in batch],
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        return {
            "pixel_values": videos,
            "audio_values": audios,
            "audio_attention_mask": audio_mask,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "targets": targets,
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    for col_idx, col_name in enumerate(TARGET_COLS):
        yt = y_true[:, col_idx].astype(np.float64)
        yp = y_pred[:, col_idx].astype(np.float64)

        is_const = (
            (not np.isfinite(yp).all())
            or np.ptp(yt) < 1e-12
            or np.ptp(yp) < 1e-12
            or np.std(yt) < 1e-12
            or np.std(yp) < 1e-12
        )
        rho = 0.0 if is_const else float(spearmanr(yt, yp).statistic)
        tau = 0.0 if is_const else float(kendalltau(yt, yp, variant="b").statistic)
        pearson = 0.0 if is_const else float(pearsonr(yt, yp).statistic)

        valid_pairs = (yt[:, None] - yt[None, :]) > 0
        pred_diffs = yp[:, None] - yp[None, :]
        if valid_pairs.any():
            concordant = (pred_diffs[valid_pairs] > 0).sum() + 0.5 * (pred_diffs[valid_pairs] == 0).sum()
            c_index = float(concordant / valid_pairs.sum())
        else:
            c_index = 0.5

        rows.append({
            "target": col_name,
            "spearman_rho": 0.0 if np.isnan(rho) else rho,
            "kendall_tau_b": 0.0 if np.isnan(tau) else tau,
            "c_index": c_index,
            "pearson_r": 0.0 if np.isnan(pearson) else pearson,
            "mse": float(np.mean((yt - yp) ** 2)),
        })

    per_target_df = pd.DataFrame(rows)
    metric_cols = ["spearman_rho", "kendall_tau_b", "c_index", "pearson_r", "mse"]
    macro = {col: float(val) for col, val in per_target_df[metric_cols].mean().items()}
    return macro, per_target_df


@torch.inference_mode()
def evaluate(model: CRMF, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    router_all: List[np.ndarray] = []
    modality_mass_accum: Dict[str, List[float]] = {"text": [], "audio": [], "video": []}

    for batch in loader:
        preds, _, router_weights, modality_mass = model(
            pixel_values=batch["pixel_values"].to(device, non_blocking=True),
            audio_values=batch["audio_values"].to(device, non_blocking=True),
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            audio_attention_mask=batch["audio_attention_mask"].to(device, non_blocking=True),
        )
        preds_all.append(preds.cpu().numpy())
        targets_all.append(batch["targets"].numpy())
        router_all.append(router_weights.cpu().numpy())
        for name in modality_mass_accum:
            modality_mass_accum[name].append(modality_mass[name])

    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    y_true_win = soft_winsorize(torch.from_numpy(y_true)).numpy()

    macro_raw, per_target = compute_metrics(y_true, y_pred)
    macro_win, _ = compute_metrics(y_true_win, y_pred)
    router_mean = np.concatenate(router_all, axis=0).mean(axis=0)

    return {
        "macro": macro_raw,
        "macro_win": macro_win,
        "per_target": per_target,
        "router_weights": {
            "H": float(router_mean[0]),
            "S": float(router_mean[1]),
            "E": float(router_mean[2]),
        },
        "modality_mass": {
            name: round(float(np.mean(values)), 3)
            for name, values in modality_mass_accum.items()
        },
    }


def get_video_layer_lr(name: str, base_lr: float, num_layers: int, layer_decay: float) -> float:
    if layer_decay >= 1.0:
        return base_lr
    match = VIDEO_LAYER_RE.search(name)
    if match is not None:
        layer_idx = int(match.group(1))
        depth = max(0, (num_layers - 1) - layer_idx)
        return base_lr * (layer_decay ** depth)
    if "layernorm" in name.lower():
        return base_lr
    return base_lr * (layer_decay ** num_layers)


def build_optimizer(
    model: nn.Module,
    criterion: Optional[nn.Module] = None,
    text_lr: float = 1e-5,
    audio_lr: float = 1e-5,
    video_lr: float = 2e-5,
    head_lr: float = 1e-4,
    backbone_wd: float = 0.05,
    head_wd: float = 0.05,
    video_layer_decay: float = 1.0,
) -> Tuple[torch.optim.Optimizer, List[float]]:
    no_decay_keys = ("bias", "norm", "layernorm", "layer_norm", "modality_embeddings", "scale", "log_tau")
    num_video_layers = int(getattr(model.extractor.video.backbone.config, "num_hidden_layers", 12))

    buckets: Dict[Tuple[float, float], List[nn.Parameter]] = defaultdict(list)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or any(k in name.lower() for k in no_decay_keys)

        if name.startswith("extractor.text.backbone."):
            lr, wd = text_lr, (0.0 if is_no_decay else backbone_wd)
        elif name.startswith("extractor.audio.backbone."):
            lr, wd = audio_lr, (0.0 if is_no_decay else backbone_wd)
        elif name.startswith("extractor.video.backbone."):
            lr = get_video_layer_lr(name, video_lr, num_video_layers, video_layer_decay)
            wd = 0.0 if is_no_decay else backbone_wd
        else:
            lr, wd = head_lr, (0.0 if is_no_decay else head_wd)

        if lr <= 0.0:
            continue
        buckets[(round(lr, 12), wd)].append(param)

    if criterion is not None:
        crit_params = [p for p in criterion.parameters() if p.requires_grad]
        if crit_params and head_lr > 0.0:
            buckets[(round(head_lr, 12), 0.0)].extend(crit_params)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in buckets.items()
        if params
    ]
    optimizer = torch.optim.AdamW(param_groups)
    max_lrs = [group["lr"] for group in param_groups]
    return optimizer, max_lrs


вот код файла collator.py
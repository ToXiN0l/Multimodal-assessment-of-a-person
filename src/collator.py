from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import DataLoader

from src.dataset import TARGET_COLS
from src.model import CRMF, CRMFLoss, soft_winsorize

PAPER_TARGET: Dict[str, float] = {
    "spearman_rho": 0.5682,
    "kendall_tau_b": 0.4069,
    "c_index": 0.7183,
    "pearson_r": 0.5475,
    "mse": 0.6864,
}


class CRMFCollator:
    """Паддит аудио с маской, собирает TTA-ракурсы и токенизирует тексты внутри батча."""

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
        out: Dict[str, torch.Tensor] = {
            "pixel_values": videos,
            "audio_values": audios,
            "audio_attention_mask": audio_mask,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "targets": targets,
        }
        if "pixel_values_tta" in batch[0]:
            out["pixel_values_tta"] = torch.stack([sample["pixel_values_tta"] for sample in batch])
        return out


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
        audio_values = batch["audio_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        audio_attention_mask = batch["audio_attention_mask"].to(device, non_blocking=True)

        if "pixel_values_tta" in batch:
            tta_videos = batch["pixel_values_tta"].to(device, non_blocking=True)  # (B, V, T, C, H, W)
            num_views = tta_videos.shape[1]
            preds_views: List[torch.Tensor] = []
            router_views: List[torch.Tensor] = []
            mass_views: Dict[str, List[float]] = {"text": [], "audio": [], "video": []}

            for view_idx in range(num_views):
                p_v, _, r_v, m_v = model(
                    pixel_values=tta_videos[:, view_idx],
                    audio_values=audio_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    audio_attention_mask=audio_attention_mask,
                )
                preds_views.append(p_v)
                router_views.append(r_v)
                for name in mass_views:
                    mass_views[name].append(m_v[name])

            preds = torch.stack(preds_views, dim=0).mean(dim=0)
            router_weights = torch.stack(router_views, dim=0).mean(dim=0)
            modality_mass = {name: float(np.mean(vals)) for name, vals in mass_views.items()}
        else:
            preds, _, router_weights, modality_mass = model(
                pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                audio_values=audio_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                audio_attention_mask=audio_attention_mask,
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


def build_optimizer(
    model: CRMF,
    criterion: CRMFLoss,
    text_lr: float,
    audio_lr: float,
    video_lr: float,
    head_lr: float,
    backbone_wd: float = 0.05,
    head_wd: float = 0.10,
) -> Tuple[torch.optim.Optimizer, List[float]]:
    """Разбивает параметры по ветвям и отключает weight_decay на нормах, bias и скалярах."""
    no_decay_keys = ("bias", "norm", "layernorm", "layer_norm", "modality_embeddings", "scale", "log_tau")
    lr_map = {"text": text_lr, "audio": audio_lr, "video": video_lr, "other": head_lr}
    wd_map = {"text": backbone_wd, "audio": backbone_wd, "video": backbone_wd, "other": head_wd}

    buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {
        (group_name, use_decay): []
        for group_name in lr_map
        for use_decay in (True, False)
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("extractor.text.backbone"):
            group_name = "text"
        elif name.startswith("extractor.audio.backbone"):
            group_name = "audio"
        elif name.startswith("extractor.video.backbone"):
            group_name = "video"
        else:
            group_name = "other"

        use_decay = param.ndim > 1 and not any(key in name.lower() for key in no_decay_keys)
        buckets[(group_name, use_decay)].append(param)

    param_groups: List[Dict[str, Any]] = []
    for (group_name, use_decay), params in buckets.items():
        if params:
            param_groups.append({
                "params": params,
                "lr": lr_map[group_name],
                "weight_decay": wd_map[group_name] if use_decay else 0.0,
            })

    loss_params = [param for param in criterion.parameters() if param.requires_grad]
    if loss_params:
        param_groups.append({
            "params": loss_params,
            "lr": head_lr * 2.0,
            "weight_decay": 0.0,
        })

    optimizer = torch.optim.AdamW(param_groups)
    max_lrs = [float(group["lr"]) for group in param_groups]
    return optimizer, max_lrs
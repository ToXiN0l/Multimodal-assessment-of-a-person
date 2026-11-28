import os
import json
import shutil
import random
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dataset import RecruitViewDataset
from src.model import CRMF, CRMFLoss, soft_winsorize
from src.collator import CRMFCollator, PAPER_TARGET, build_optimizer, compute_metrics, evaluate


UNIMODAL_PAPER: Dict[str, float] = {
    "text": 0.4247,
    "audio": 0.3792,
    "video": 0.4516,
}


def gather_all_ranks(tensor: torch.Tensor) -> torch.Tensor:
    """Собирает тензоры со всех GPU в один глобальный батч с сохранением градиентов."""
    return torch.cat(dist_nn.all_gather(tensor.contiguous()), dim=0)


class UnimodalRegressor(nn.Module):
    """Одиночный энкодер модальности + лёгкая регрессионная голова для Этапа 1."""

    def __init__(
        self,
        encoder: nn.Module,
        modality: str,
        d_model: int = 768,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.modality = modality
        self.attn_pool = nn.Linear(d_model, 1, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 12),
        )

    def forward(self, batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
        if self.modality == "text":
            hidden, mask = self.encoder(
                batch["input_ids"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
            )
        elif self.modality == "audio":
            hidden, mask = self.encoder(
                batch["audio_values"].to(device, non_blocking=True),
                batch["audio_attention_mask"].to(device, non_blocking=True),
            )
        else:
            hidden, mask = self.encoder(batch["pixel_values"].to(device, non_blocking=True))

        scores = self.attn_pool(hidden).squeeze(-1).masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores.float(), dim=1).to(hidden.dtype)
        pooled = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)
        return self.head(pooled)


@torch.inference_mode()
def evaluate_unimodal(
    model: UnimodalRegressor,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    for batch in loader:
        if model.modality == "video" and "pixel_values_tta" in batch:
            tta_videos = batch["pixel_values_tta"]  # (B, V, T, C, H, W)
            preds_views = [
                model({"pixel_values": tta_videos[:, view_idx]}, device)
                for view_idx in range(tta_videos.shape[1])
            ]
            preds = torch.stack(preds_views, dim=0).mean(dim=0)
        else:
            preds = model(batch, device)

        preds_all.append(preds.cpu().numpy())
        targets_all.append(batch["targets"].numpy())

    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    macro, _ = compute_metrics(y_true, y_pred)
    return macro, y_pred, y_true


def train_unimodal_branch(
    modality: str,
    encoder: nn.Module,
    train_loader: DataLoader,
    train_sampler: DistributedSampler,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    rank: int,
    local_rank: int,
    save_dir: Path,
    epochs: int,
    backbone_lr: float,
    head_lr: float,
    backbone_wd: float,
    head_wd : float,
    patience: int,
) -> Tuple[Path, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Dict[str, float]]:
    model = UnimodalRegressor(encoder=encoder, modality=modality).to(device)
    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    no_decay_keys = ("bias", "norm", "layernorm", "layer_norm")
    bb_decay: List[nn.Parameter] = []
    bb_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or any(key in name.lower() for key in no_decay_keys)
        if name.startswith("encoder.backbone"):
            (bb_no_decay if is_no_decay else bb_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    param_groups = [
        group
        for group in (
            {"params": bb_decay, "lr": backbone_lr, "weight_decay": backbone_wd},
            {"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": head_lr, "weight_decay": head_wd},
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
        )
        if group["params"]
    ]
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in param_groups],
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    best_rho = -float("inf")
    no_improve = 0
    ckpt_path = save_dir / f"unimodal_{modality}.pt"
    encoder_path = save_dir / f"encoder_{modality}.pt"

    if rank == 0:
        print(f"\n=== Stage 1: Unimodal [{modality.upper()}] (paper rho={UNIMODAL_PAPER[modality]:.4f}) ===")

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        train_preds: List[np.ndarray] = []
        train_targets: List[np.ndarray] = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            preds = ddp_model(batch, device)
            targets = soft_winsorize(batch["targets"].to(device, non_blocking=True))

            loss_huber = F.huber_loss(preds, targets, delta=1.0)
            loss_corr = CRMFLoss.correlation_loss(gather_all_ranks(preds), gather_all_ranks(targets))
            loss = loss_huber + 0.35 * loss_corr

            loss.backward()
            nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if rank == 0:
                train_preds.append(preds.detach().cpu().numpy())
                train_targets.append(targets.detach().cpu().numpy())

        stop_flag = torch.tensor(0, device=device)
        if rank == 0:
            train_macro, _ = compute_metrics(np.concatenate(train_targets), np.concatenate(train_preds))
            val_macro, _, _ = evaluate_unimodal(model, val_loader, device)
            print(
                f"[{modality}] Ep {epoch:02d}/{epochs} | tr_rho={train_macro['spearman_rho']:.4f} | "
                f"val_rho={val_macro['spearman_rho']:.4f} | r={val_macro['pearson_r']:.4f} | MSE={val_macro['mse']:.3f}"
            )
            if val_macro["spearman_rho"] > best_rho:
                best_rho = val_macro["spearman_rho"]
                no_improve = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= patience:
                    stop_flag.fill_(1)

        dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break

    dist.barrier()

    val_pred: Optional[np.ndarray] = None
    val_true: Optional[np.ndarray] = None
    test_pred: Optional[np.ndarray] = None
    test_true: Optional[np.ndarray] = None
    branch_metrics: Dict[str, float] = {}

    if rank == 0:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        _, val_pred, val_true = evaluate_unimodal(model, val_loader, device)
        test_macro, test_pred, test_true = evaluate_unimodal(model, test_loader, device)
        branch_metrics = {
            "val_rho": round(float(best_rho), 4),
            "test_rho": round(float(test_macro["spearman_rho"]), 4),
            "pearson_r": round(float(test_macro["pearson_r"]), 4),
            "mse": round(float(test_macro["mse"]), 4),
        }
        print(
            f"--> [{modality.upper()} BEST] val_rho={best_rho:.4f} | "
            f"test_rho={test_macro['spearman_rho']:.4f} (paper {UNIMODAL_PAPER[modality]:.4f}) | "
            f"r={test_macro['pearson_r']:.4f} | MSE={test_macro['mse']:.4f}"
        )
        torch.save(model.encoder.state_dict(), encoder_path)

    dist.barrier()
    model.cpu()
    torch.cuda.empty_cache()
    return encoder_path, val_pred, val_true, test_pred, test_true, branch_metrics


def fit_crmf_stage(
    crmf: CRMF,
    criterion: CRMFLoss,
    train_loader: DataLoader,
    train_sampler: DistributedSampler,
    val_loader: DataLoader,
    device: torch.device,
    rank: int,
    local_rank: int,
    world_size: int,
    save_path: Path,
    stage_name: str,
    epochs: int,
    patience: int,
    optimizer: torch.optim.Optimizer,
    max_lrs: List[float],
    freeze_extractor: bool,
    best_rho: float,
    epoch_offset: int = 0,
) -> Tuple[float, List[Dict[str, Any]]]:
    ddp_model = DDP(crmf, device_ids=[local_rank], output_device=local_rank)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    no_improve = 0
    stage_history = []
    if rank == 0:
        print(f"\n=== Stage 2: {stage_name} ({epochs} epochs) ===")

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch_offset + epoch)
        ddp_model.train()
        if freeze_extractor:
            crmf.extractor.eval()
        criterion.train()

        epoch_losses: List[float] = []
        train_preds: List[np.ndarray] = []
        train_targets: List[np.ndarray] = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            preds, router_reg, _, _ = ddp_model(
                pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                audio_values=batch["audio_values"].to(device, non_blocking=True),
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                audio_attention_mask=batch["audio_attention_mask"].to(device, non_blocking=True),
            )
            targets = soft_winsorize(batch["targets"].to(device, non_blocking=True))

            loss, task_raw, stats = criterion(
                preds_live=preds,
                targets_live=targets,
                preds_global=gather_all_ranks(preds),
                targets_global=gather_all_ranks(targets),
                router_reg_loss=router_reg,
                head_reg_loss=crmf.head.adapter_reg_loss(),
                world_size=world_size,
            )
            loss.backward()

            # Синхронизируем градиенты log_vars и EMA-статистики между всеми 8 GPU
            if criterion.log_vars.grad is not None:
                dist.all_reduce(criterion.log_vars.grad, op=dist.ReduceOp.AVG)
            dist.all_reduce(task_raw, op=dist.ReduceOp.AVG)

            trainable_params = [
                param
                for param in list(ddp_model.parameters()) + list(criterion.parameters())
                if param.requires_grad
            ]
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            criterion.update_ema(task_raw)

            if rank == 0:
                epoch_losses.append(stats["loss_total"])
                train_preds.append(preds.detach().cpu().numpy())
                train_targets.append(targets.detach().cpu().numpy())

        stop_flag = torch.tensor(0, device=device)
        if rank == 0:
            train_macro, _ = compute_metrics(np.concatenate(train_targets), np.concatenate(train_preds))
            val_res = evaluate(crmf, val_loader, device)
            val_raw = val_res["macro"]
            val_win = val_res["macro_win"]
            print(
                f"{stage_name[:6]} {epoch:02d}/{epochs} | loss={np.mean(epoch_losses):.4f} | "
                f"tr_rho={train_macro['spearman_rho']:.4f} | val_rho={val_raw['spearman_rho']:.4f} | "
                f"r={val_raw['pearson_r']:.4f} | MSE(raw/win)={val_raw['mse']:.3f}/{val_win['mse']:.3f} | "
                f"mod={val_res['modality_mass']}"
            )
            stage_history.append({
                "epoch": epoch,
                "loss": round(float(np.mean(epoch_losses)), 4),
                "tr_rho": round(float(train_macro["spearman_rho"]), 4),
                "val_rho": round(float(val_raw["spearman_rho"]), 4),
                "pearson_r": round(float(val_raw["pearson_r"]), 4),
                "mse_raw": round(float(val_raw["mse"]), 4),
                "mse_win": round(float(val_win["mse"]), 4),
                "modality_mass": val_res["modality_mass"],
            })
            if val_raw["spearman_rho"] > best_rho:
                best_rho = val_raw["spearman_rho"]
                no_improve = 0
                torch.save(crmf.state_dict(), save_path)
            else:
                no_improve += 1
                if no_improve >= patience:
                    stop_flag.fill_(1)

        dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break

    dist.barrier()
    return best_rho, stage_history


def record_run_results(
    save_dir: Path,
    seed: int,
    stage1_summary: Dict[str, Dict[str, float]],
    ensemble_macro: Dict[str, float],
    stage2_history: Dict[str, List[Dict[str, Any]]],
    test_res: Dict[str, Any],
    comparison_df: pd.DataFrame,
    best_checkpoint_path: Path,
) -> None:
    """Сохраняет все метрики прогона в файлы и проверяет, побит ли лучший spearman_rho."""
    current_rho = float(test_res["macro"]["spearman_rho"])
    current_mse_raw = float(test_res["macro"]["mse"])
    current_mse_win = float(test_res["macro_win"]["mse"])

    run_payload: Dict[str, Any] = {
        "run_dir": str(save_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "stage1_unimodal": stage1_summary,
        "stage1_ensemble": {k: round(float(v), 4) for k, v in ensemble_macro.items()},
        "stage2_history": stage2_history,
        "final_test_macro_raw": {k: round(float(v), 4) for k, v in test_res["macro"].items()},
        "final_test_macro_win": {k: round(float(v), 4) for k, v in test_res["macro_win"].items()},
        "per_target_raw": test_res["per_target"].round(4).to_dict(orient="records"),
        "router_weights": test_res["router_weights"],
        "modality_mass": test_res["modality_mass"],
    }

    # 1. Полный JSON и читаемый текстовый отчёт внутри папки текущего запуска
    (save_dir / "results.json").write_text(
        json.dumps(run_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines: List[str] = [
        f"Run: {save_dir} | Seed: {seed} | Time: {run_payload['timestamp']}",
        "",
        "=== Stage 1: Unimodal Best Metrics ===",
    ]
    for mod_name, mod_metrics in stage1_summary.items():
        lines.append(
            f"  {mod_name.upper():<6} | val_rho={mod_metrics['val_rho']:.4f} | "
            f"test_rho={mod_metrics['test_rho']:.4f} | r={mod_metrics['pearson_r']:.4f} | "
            f"MSE={mod_metrics['mse']:.4f}"
        )
    lines.append(
        f"  ENS    | test_rho={ensemble_macro['spearman_rho']:.4f} | "
        f"r={ensemble_macro['pearson_r']:.4f} | MSE={ensemble_macro['mse']:.4f}"
    )

    lines.extend(["", "=== Stage 2: Fusion & Polish History ==="])
    for phase_name, epochs_list in stage2_history.items():
        for row in epochs_list:
            lines.append(
                f"  {phase_name} Ep {row['epoch']:02d} | loss={row['loss']:.4f} | "
                f"tr_rho={row['tr_rho']:.4f} | val_rho={row['val_rho']:.4f} | "
                f"MSE(raw/win)={row['mse_raw']:.3f}/{row['mse_win']:.3f} | mod={row['modality_mass']}"
            )

    lines.extend([
        "",
        "=== Final Comparison vs Paper ===",
        comparison_df.to_string(index=False),
        "",
        "=== Per-Target Test Metrics (Raw) ===",
        test_res["per_target"].round(4).to_string(index=False),
        "",
        f"Router Weights (H / S / E): {test_res['router_weights']}",
        f"PreFusion Modality Mass (T / A / V): {test_res['modality_mass']}",
    ])
    (save_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Общая таблица всех прогонов runs/experiments_history.csv
    runs_root = save_dir.parent
    history_csv = runs_root / "experiments_history.csv"
    history_row = pd.DataFrame([{
        "timestamp": run_payload["timestamp"],
        "run_dir": str(save_dir),
        "seed": seed,
        "text_rho": stage1_summary.get("text", {}).get("test_rho"),
        "audio_rho": stage1_summary.get("audio", {}).get("test_rho"),
        "video_rho": stage1_summary.get("video", {}).get("test_rho"),
        "ensemble_rho": round(float(ensemble_macro["spearman_rho"]), 4),
        "crmf_spearman_rho": round(current_rho, 4),
        "crmf_kendall_tau_b": round(float(test_res["macro"]["kendall_tau_b"]), 4),
        "crmf_c_index": round(float(test_res["macro"]["c_index"]), 4),
        "crmf_pearson_r": round(float(test_res["macro"]["pearson_r"]), 4),
        "crmf_mse_raw": round(current_mse_raw, 4),
        "crmf_mse_win": round(current_mse_win, 4),
    }])
    if history_csv.exists():
        prev_df = pd.read_csv(history_csv)
        pd.concat([prev_df, history_row], ignore_index=True).to_csv(history_csv, index=False)
    else:
        history_row.to_csv(history_csv, index=False)

    # 3. Проверка и обновление глобального рекорда runs/best_run.json
    best_file = runs_root / "best_run.json"
    prev_best_rho: Optional[float] = None
    if best_file.exists():
        prev_data = json.loads(best_file.read_text(encoding="utf-8"))
        prev_best_rho = float(prev_data["final_test_macro_raw"]["spearman_rho"])

    print(f"\nSaved run logs to: {save_dir / 'results.json'} and {save_dir / 'summary.txt'}")
    if prev_best_rho is None or current_rho > prev_best_rho:
        delta_str = f" (+{current_rho - prev_best_rho:.4f})" if prev_best_rho is not None else " (first run)"
        best_file.write_text(
            json.dumps(run_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if best_checkpoint_path.exists():
            shutil.copy2(best_checkpoint_path, runs_root / "best_overall_crmf.pt")
        print(f"*** NEW BEST SPEARMAN RHO: {current_rho:.4f}{delta_str} -> updated {best_file} ***")
    else:
        print(
            f"Best spearman_rho remains {prev_best_rho:.4f} "
            f"(current: {current_rho:.4f}, diff: {current_rho - prev_best_rho:+.4f})"
        )


def run_staged(
    seed: int = 42,
    batch_size: int = 4,
    num_workers: int = 4,
) -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    # dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)

    run_name: List[Optional[str]] = (
        [f"runs/two_stage_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"]
        if rank == 0
        else [None]
    )
    dist.broadcast_object_list(run_name, src=0)
    save_dir = Path(str(run_name[0]))
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    dataset_kwargs: Dict[str, Any] = dict(
        metadata_source="datasets/RecruitView/metadata.jsonl",
        video_root="datasets/RecruitView/videos",
        cache_dir="cache/recruitview_pt_v2",
        include_question=True,
        seed=seed,
    )
    train_ds = RecruitViewDataset(split="train", augment=True, **dataset_kwargs)
    val_ds = RecruitViewDataset(split="val", augment=False, **dataset_kwargs)
    test_ds = RecruitViewDataset(split="test", augment=False, **dataset_kwargs)

    crmf = CRMF(
        d_model=768,
        unfreeze_layers=6,
        video_unfreeze_layers=4,
        num_audio_tokens=8,
        video_model_name="MCG-NJU/videomae-base",
    )
    collator = CRMFCollator(crmf.extractor.tokenizer, max_text_len=512)
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=seed, drop_last=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

    if rank == 0:
        print(
            f"Run: {save_dir} | GPUs={world_size} | eff_batch={batch_size * world_size} | "
            f"seed={seed} | splits={len(train_ds)}/{len(val_ds)}/{len(test_ds)}"
        )

    # Этап 1: Независимое дообучение трёх модальностей
    unimodal_configs = [
        ("video", crmf.extractor.video, 14, 8.0e-6, 4.0e-5, 0.08, 0.15, 5),
        ("text",  crmf.extractor.text,  10, 1.5e-5, 2.0e-4, 0.05, 0.05, 4),
        ("audio", crmf.extractor.audio, 14, 5.0e-6, 1.0e-4, 0.05, 0.05, 4),
        
    ]
    encoder_paths: Dict[str, Path] = {}
    unimodal_val_preds: List[np.ndarray] = []
    unimodal_test_preds: List[np.ndarray] = []
    val_targets_ref: Optional[np.ndarray] = None
    test_targets_ref: Optional[np.ndarray] = None
    stage1_summary: Dict[str, Dict[str, float]] = {}
    for modality, encoder, epochs, bb_lr, hd_lr, bb_wd, hd_wd, patience in unimodal_configs:
        enc_path, val_pred, val_true, test_pred, test_true, branch_metrics = train_unimodal_branch(
            modality=modality,
            encoder=encoder,
            train_loader=train_loader,
            train_sampler=train_sampler,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            rank=rank,
            local_rank=local_rank,
            save_dir=save_dir,
            epochs=epochs,
            backbone_lr=bb_lr,
            head_lr=hd_lr,
            backbone_wd=bb_wd,
            head_wd=hd_wd,
            patience=patience,
        )
        encoder_paths[modality] = enc_path
        if (
            rank == 0
            and val_pred is not None
            and val_true is not None
            and test_pred is not None
            and test_true is not None
            and branch_metrics is not None
        ):
            unimodal_val_preds.append(val_pred)
            unimodal_test_preds.append(test_pred)
            val_targets_ref = val_true
            test_targets_ref = test_true
            stage1_summary[modality] = branch_metrics

    ensemble_macro: Dict[str, float] = {}
    if rank == 0 and val_targets_ref is not None and test_targets_ref is not None:
        val_ensemble_pred = np.mean(unimodal_val_preds, axis=0)
        test_ensemble_pred = np.mean(unimodal_test_preds, axis=0)
        val_ensemble_macro, _ = compute_metrics(val_targets_ref, val_ensemble_pred)
        ensemble_macro, _ = compute_metrics(test_targets_ref, test_ensemble_pred)
        print(
            f"\n=== Stage 1 Unimodal Ensemble === "
            f"val_rho={val_ensemble_macro['spearman_rho']:.4f} | "
            f"test_rho={ensemble_macro['spearman_rho']:.4f} | "
            f"test_r={ensemble_macro['pearson_r']:.4f} | test_MSE={ensemble_macro['mse']:.4f}"
        )

    # Этап 2A: Обучение геометрического слияния CRMF при замороженных энкодерах
    for modality, enc_path in encoder_paths.items():
        getattr(crmf.extractor, modality).load_state_dict(
            torch.load(enc_path, map_location="cpu", weights_only=True)
        )

    crmf = crmf.to(device)
    criterion = CRMFLoss(lambda_corr=0.5, lambda_cov=0.15).to(device)
    save_path = save_dir / "best_crmf.pt"

    for param in crmf.extractor.parameters():
        param.requires_grad = False

    opt_fusion, lrs_fusion = build_optimizer(
        model=crmf,
        criterion=criterion,
        text_lr=0.0,
        audio_lr=0.0,
        video_lr=0.0,
        head_lr=3e-5,
        backbone_wd=0.0,
        head_wd=0.15,
    )
    best_rho, fusion_history = fit_crmf_stage(
        crmf=crmf,
        criterion=criterion,
        train_loader=train_loader,
        train_sampler=train_sampler,
        val_loader=val_loader,
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        save_path=save_path,
        stage_name="Fusion",
        epochs=12,
        patience=5,
        optimizer=opt_fusion,
        max_lrs=lrs_fusion,
        freeze_extractor=True,
        best_rho=-float("inf"),
        epoch_offset=0,
    )

    # Этап 2B: Мягкая сквозная полировка (верхние 2 слоя + проекции каждого энкодера)
    crmf.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    for mod_encoder in (crmf.extractor.text, crmf.extractor.audio, crmf.extractor.video):
        mod_encoder.unfreeze_layers = 2
        mod_encoder.set_backbone_trainable(True)
        for param in mod_encoder.proj.parameters():
            param.requires_grad = True

    opt_polish, lrs_polish = build_optimizer(
        model=crmf,
        criterion=criterion,
        text_lr=3e-6,
        audio_lr=3e-6,
        video_lr=3e-6,
        head_lr=2e-5,
        backbone_wd=0.05,
        head_wd=0.10,
    )
    _, polish_history = fit_crmf_stage(
        crmf=crmf,
        criterion=criterion,
        train_loader=train_loader,
        train_sampler=train_sampler,
        val_loader=val_loader,
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        save_path=save_path,
        stage_name="Polish",
        epochs=8,
        patience=4,
        optimizer=opt_polish,
        max_lrs=lrs_polish,
        freeze_extractor=False,
        best_rho=best_rho,
        epoch_offset=100,
    )

    # Финальная оценка на test
    if rank == 0:
        crmf.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        test_res = evaluate(crmf, test_loader, device)

        comparison = pd.DataFrame([
            {"model": "CRMF (VMAE+w2v2) [Paper]", **PAPER_TARGET},
            {"model": "Stage 1 Unimodal Ensemble", **{k: round(v, 4) for k, v in ensemble_macro.items()}},
            {"model": "CRMF Two-Stage (raw)", **{k: round(v, 4) for k, v in test_res["macro"].items()}},
            {"model": "CRMF Two-Stage (win)", **{k: round(v, 4) for k, v in test_res["macro_win"].items()}},
        ])
        print("\n=== Final Comparison vs Paper ===")
        print(comparison.to_string(index=False))
        print("\n=== Per-Target Test Metrics (Raw) ===")
        print(test_res["per_target"].round(4).to_string(index=False))
        print("\n=== Router Weights (H / S / E) ===", test_res["router_weights"])
        print("=== PreFusion Modality Mass (T / A / V) ===", test_res["modality_mass"])
        record_run_results(
            save_dir=save_dir,
            seed=seed,
            stage1_summary=stage1_summary,
            ensemble_macro=ensemble_macro,
            stage2_history={"Fusion": fusion_history, "Polish": polish_history},
            test_res=test_res,
            comparison_df=comparison,
            best_checkpoint_path=save_path,
        )

    # dist.destroy_process_group()


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    run_staged(seed=752)
    dist.destroy_process_group()
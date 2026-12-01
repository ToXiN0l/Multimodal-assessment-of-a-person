import argparse
import gc
import json
import os
import random
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.collator import CRMFCollator, PAPER_TARGET, build_optimizer, compute_metrics, evaluate
from src.dataset import RecruitViewDataset
from src.model import CRMF, CRMFLoss, soft_winsorize


def gather_all_ranks(tensor: torch.Tensor) -> torch.Tensor:
    """Собирает тензоры со всех GPU в один глобальный батч с сохранением градиентов."""
    return torch.cat(dist_nn.all_gather(tensor.contiguous()), dim=0)


def record_e2e_results(
    save_dir: Path,
    seed: int,
    video_only: bool,
    history: List[Dict[str, Any]],
    test_res: Dict[str, Any],
    comparison_df: pd.DataFrame,
    best_checkpoint_path: Path,
) -> None:
    """Сохраняет логи прогона и обновляет общий рекорд в runs/best_run.json."""
    current_rho = float(test_res["macro"]["spearman_rho"])
    current_mse_raw = float(test_res["macro"]["mse"])
    current_mse_win = float(test_res["macro_win"]["mse"])

    run_payload: Dict[str, Any] = {
        "mode": "video_only" if video_only else "end_to_end",
        "run_dir": str(save_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "history": history,
        "final_test_macro_raw": {k: round(float(v), 4) for k, v in test_res["macro"].items()},
        "final_test_macro_win": {k: round(float(v), 4) for k, v in test_res["macro_win"].items()},
        "per_target_raw": test_res["per_target"].round(4).to_dict(orient="records"),
        "router_weights": test_res["router_weights"],
        "modality_mass": test_res["modality_mass"],
    }

    (save_dir / "results.json").write_text(
        json.dumps(run_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines: List[str] = [
        f"Run ({run_payload['mode']}): {save_dir} | Seed: {seed} | Time: {run_payload['timestamp']}",
        "",
        "=== Training History ===",
    ]
    for row in history:
        lines.append(
            f"  Ep {row['epoch']:02d} | loss={row['loss']:.4f} | betas={row['betas']} | "
            f"tr_rho={row['tr_rho']:.4f} | val_rho={row['val_rho']:.4f} | "
            f"r={row['pearson_r']:.4f} | MSE(raw/win)={row['mse_raw']:.3f}/{row['mse_win']:.3f} | "
            f"mod={row['modality_mass']}"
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

    runs_root = save_dir.parent
    history_csv = runs_root / "experiments_history.csv"
    history_row = pd.DataFrame([{
        "timestamp": run_payload["timestamp"],
        "run_dir": str(save_dir),
        "seed": seed,
        "text_rho": np.nan,
        "audio_rho": np.nan,
        "video_rho": round(current_rho, 4) if video_only else np.nan,
        "ensemble_rho": np.nan,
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

    print(f"\nSaved run logs to: {save_dir / 'results.json'} and {save_dir / 'summary.txt'}")
    if video_only:
        return

    best_file = runs_root / "best_run.json"
    prev_best_rho: Optional[float] = None
    if best_file.exists():
        prev_data = json.loads(best_file.read_text(encoding="utf-8"))
        prev_best_rho = float(prev_data["final_test_macro_raw"]["spearman_rho"])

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


def run_end_to_end(
    seed: int = 752,
    epochs: int = 30,
    patience: int = 5,
    batch_size: int = 4,
    num_workers: int = 0,
    unfreeze_layers: int = 6,
    video_unfreeze_layers: Optional[int] = None,
    num_audio_tokens: int = 32,
    video_model_name: str = "MCG-NJU/videomae-base",
    balanced_pool: bool = False,
    video_only: bool = False,
    no_augment: bool = False,
    cov_mode: str = "corr",
    text_lr: float = 1.0e-5,
    audio_lr: float = 1.0e-5,
    video_lr: float = 2.0e-5,
    head_lr: float = 1.0e-4,
    backbone_wd: float = 0.05,
    head_wd: float = 0.05,
    video_layer_decay: float = 1.0,
    lambda_corr: float = 0.5,
    lambda_cov: float = 0.15,
    keep_checkpoint: bool = False,
) -> float:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)

    prefix = "video_only" if video_only else "e2e"
    run_name: List[Optional[str]] = (
        [f"runs/{prefix}_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"]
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
        cache_dir="cache/recruitview_pt",
        include_question=True,
        seed=seed,
    )
    train_ds = RecruitViewDataset(split="train", augment=not no_augment, **dataset_kwargs)
    val_ds = RecruitViewDataset(split="val", augment=False, **dataset_kwargs)
    test_ds = RecruitViewDataset(split="test", augment=False, **dataset_kwargs)

    # Загружаем веса сначала на rank 0, чтобы 8 процессов не бились за .lock кэша HF
    if rank == 0:
        print("Loading DeBERTa / Wav2Vec2 / VideoMAE on rank 0...", flush=True)
    if rank != 0:
        dist.barrier()

    v_layers = video_unfreeze_layers if video_unfreeze_layers is not None else unfreeze_layers
    crmf = CRMF(
        d_model=768,
        unfreeze_layers=unfreeze_layers,
        video_unfreeze_layers=v_layers,
        num_audio_tokens=num_audio_tokens,
        video_model_name=video_model_name,
        balanced_pool=balanced_pool,
        video_only=video_only,
    )

    if rank == 0:
        dist.barrier()
        print("All 8 ranks initialized.", flush=True)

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
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

    crmf = crmf.to(device)
    ddp_model = DDP(
        crmf,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=video_only and balanced_pool,
        broadcast_buffers=False,
    )
    criterion = CRMFLoss(lambda_corr=lambda_corr, lambda_cov=lambda_cov, cov_mode=cov_mode).to(device)

    optimizer, max_lrs = build_optimizer(
        model=crmf,
        criterion=criterion,
        text_lr=text_lr,
        audio_lr=audio_lr,
        video_lr=video_lr,
        head_lr=head_lr,
        backbone_wd=backbone_wd,
        head_wd=head_wd,
        video_layer_decay=video_layer_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    save_path = save_dir / "best_crmf.pt"
    best_rho = -float("inf")
    no_improve = 0
    history: List[Dict[str, Any]] = []

    if rank == 0:
        total_params = sum(p.numel() for p in crmf.parameters())
        trainable_params = sum(p.numel() for p in crmf.parameters() if p.requires_grad)
        print(
            f"\nRun ({prefix}): {save_dir} | GPUs={world_size} | "
            f"eff_batch={batch_size * world_size} | seed={seed} | "
            f"splits={len(train_ds)}/{len(val_ds)}/{len(test_ds)} | "
            f"unfreeze=(T/A={unfreeze_layers}, V={v_layers}) | "
            f"params={trainable_params / 1e6:.1f}M / {total_params / 1e6:.1f}M",
            flush=True,
        )

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        criterion.train()

        epoch_losses: List[float] = []
        last_betas: List[float] = [0.333, 0.333, 0.333]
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

            if criterion.log_vars.grad is not None:
                dist.all_reduce(criterion.log_vars.grad, op=dist.ReduceOp.AVG)
            dist.all_reduce(task_raw, op=dist.ReduceOp.AVG)

            trainable = [
                param
                for param in list(ddp_model.parameters()) + list(criterion.parameters())
                if param.requires_grad
            ]
            nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            criterion.update_ema(task_raw)

            if rank == 0:
                epoch_losses.append(stats["loss_total"])
                last_betas = stats["betas"]
                train_preds.append(preds.detach().cpu().numpy())
                train_targets.append(targets.detach().cpu().numpy())

        stop_flag = torch.tensor(0, device=device)
        if rank == 0:
            train_macro, _ = compute_metrics(np.concatenate(train_targets), np.concatenate(train_preds))
            val_res = evaluate(crmf, val_loader, device)
            val_raw = val_res["macro"]
            val_win = val_res["macro_win"]

            print(
                f"Ep {epoch:02d}/{epochs} | loss={np.mean(epoch_losses):.4f} | betas={last_betas} | "
                f"tr_rho={train_macro['spearman_rho']:.4f} | val_rho={val_raw['spearman_rho']:.4f} | "
                f"r={val_raw['pearson_r']:.4f} | MSE(raw/win)={val_raw['mse']:.3f}/{val_win['mse']:.3f} | "
                f"mod={val_res['modality_mass']}",
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "loss": round(float(np.mean(epoch_losses)), 4),
                "betas": last_betas,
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

    test_rho = 0.0
    if rank == 0:
        crmf.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        test_res = evaluate(crmf, test_loader, device)
        test_rho = float(test_res["macro"]["spearman_rho"])

        paper_ref = (
            {"model": "Video Only (VMAE) [Paper]", "spearman_rho": 0.4516, "kendall_tau_b": 0.2974, "c_index": 0.6521, "pearson_r": 0.4138, "mse": 0.8847}
            if video_only
            else {"model": "CRMF (VMAE+w2v2) [Paper]", **PAPER_TARGET}
        )
        label = "CRMF Video-Only" if video_only else "CRMF End-to-End"
        comparison = pd.DataFrame([
            paper_ref,
            {"model": f"{label} (raw)", **{k: round(v, 4) for k, v in test_res["macro"].items()}},
            {"model": f"{label} (win)", **{k: round(v, 4) for k, v in test_res["macro_win"].items()}},
        ])
        print("\n=== Final Comparison vs Paper ===")
        print(comparison.to_string(index=False))
        print("\n=== Per-Target Test Metrics (Raw) ===")
        print(test_res["per_target"].round(4).to_string(index=False))
        print("\n=== Router Weights (H / S / E) ===", test_res["router_weights"])
        print("=== PreFusion Modality Mass (T / A / V) ===", test_res["modality_mass"])

        record_e2e_results(
            save_dir=save_dir,
            seed=seed,
            video_only=video_only,
            history=history,
            test_res=test_res,
            comparison_df=comparison,
            best_checkpoint_path=save_path,
        )
        if not keep_checkpoint and save_path.exists():
            save_path.unlink()

    del train_loader, val_loader, test_loader
    dist.barrier()
    del ddp_model, crmf, optimizer, scheduler, criterion
    gc.collect()
    torch.cuda.empty_cache()
    return test_rho


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[752])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--cov-mode", type=str, default="corr", choices=["corr", "cov_frob"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--unfreeze-layers", type=int, default=6)
    parser.add_argument("--video-unfreeze-layers", type=int, default=None)
    parser.add_argument("--num-audio-tokens", type=int, default=32)
    parser.add_argument("--video-model", type=str, default="MCG-NJU/videomae-base")
    parser.add_argument("--balanced-pool", action="store_true")
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--text-lr", type=float, default=1.0e-5)
    parser.add_argument("--audio-lr", type=float, default=1.0e-5)
    parser.add_argument("--video-lr", type=float, default=2.0e-5)
    parser.add_argument("--head-lr", type=float, default=1.0e-4)
    parser.add_argument("--backbone-wd", type=float, default=0.05)
    parser.add_argument("--head-wd", type=float, default=0.05)
    parser.add_argument("--video-layer-decay", type=float, default=1.0)
    parser.add_argument("--lambda-corr", type=float, default=0.5)
    parser.add_argument("--lambda-cov", type=float, default=0.15)
    parser.add_argument("--keep-checkpoint", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))

    rhos: List[float] = []
    for seed in args.seeds:
        rho = run_end_to_end(
            seed=seed,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            unfreeze_layers=args.unfreeze_layers,
            video_unfreeze_layers=args.video_unfreeze_layers,
            num_audio_tokens=args.num_audio_tokens,
            video_model_name=args.video_model,
            balanced_pool=args.balanced_pool,
            video_only=args.video_only,
            text_lr=args.text_lr,
            audio_lr=args.audio_lr,
            no_augment=args.no_augment,
            cov_mode=args.cov_mode,
            video_lr=args.video_lr,
            head_lr=args.head_lr,
            backbone_wd=args.backbone_wd,
            head_wd=args.head_wd,
            video_layer_decay=args.video_layer_decay,
            lambda_corr=args.lambda_corr,
            lambda_cov=args.lambda_cov,
            keep_checkpoint=args.keep_checkpoint,
        )
        if dist.get_rank() == 0:
            rhos.append(rho)

    if dist.get_rank() == 0 and len(rhos) > 1:
        print(
            f"\n=== MULTI-SEED SUMMARY ({args.seeds}) === "
            f"test_rho = {np.mean(rhos):.4f} ± {np.std(rhos):.4f} ({[round(x, 4) for x in rhos]})",
            flush=True,
        )

    dist.destroy_process_group()
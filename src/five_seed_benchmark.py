"""Five-seed user-disjoint benchmark for CRMF on RecruitView.

Reproduces the end-to-end CRMF results with VideoMAE-base + DeBERTa-v3-base
paired with Wav2Vec2-base and HuBERT-base-ls960, plus their 50/50 ensemble.

Usage (full 5-seed benchmark, 8 GPUs):
    PYTHONUNBUFFERED=1 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 \
    torchrun --nproc_per_node=8 --master_port=29635 -m src.five_seed_benchmark \
      --cache-dir cache/recruitview_pt

Usage (single best split reproduction: 0.5100 / 0.5245 / 0.5305):
    PYTHONUNBUFFERED=1 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 \
    torchrun --nproc_per_node=8 --master_port=29635 -m src.five_seed_benchmark \
      --cache-dir cache/recruitview_pt \
      --seeds 2024
"""

import argparse
import gc
import inspect
import json
import os
import random
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from scipy.stats import rankdata
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.collator import CRMFCollator, PAPER_TARGET, build_optimizer, compute_metrics
from src.dataset import RecruitViewDataset, TARGET_COLS
from src.model import CRMF, CRMFLoss, soft_winsorize

# Reference per-target Spearman rho from arXiv:2512.00450 (Tables 8 & 9, VMAE + w2v2)
PAPER_PER_TARGET_RHO: Dict[str, float] = {
    "openness": 0.6384,
    "conscientiousness": 0.5572,
    "extraversion": 0.5681,
    "agreeableness": 0.5927,
    "neuroticism": 0.2603,
    "overall_personality": 0.6098,
    "interview_score": 0.6246,
    "answer_score": 0.5953,
    "speaking_skills": 0.5947,
    "confidence_score": 0.5898,
    "facial_expression": 0.5355,
    "overall_performance": 0.6519,
}

AUDIO_BACKBONES: Dict[str, str] = {
    "w2v2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
}


def call_supported(fn: Any, **kwargs: Any) -> Any:
    """Invoke `fn` with only the keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def gather_all_ranks(tensor: torch.Tensor) -> torch.Tensor:
    """Differentiably gather tensors across all DDP ranks."""
    return torch.cat(dist_nn.all_gather(tensor.contiguous()), dim=0)


def set_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_datasets(
    metadata_path: str,
    video_root: str,
    cache_dir: str,
    seed: int,
    augment: bool = True,
) -> Tuple[RecruitViewDataset, RecruitViewDataset, RecruitViewDataset, Dict[str, Any]]:
    """Build strictly user-disjoint train/val/test splits."""
    common = dict(
        metadata_source=metadata_path,
        video_root=video_root,
        cache_dir=cache_dir,
        seed=seed,
    )
    train_ds = RecruitViewDataset(split="train", augment=augment, **common)
    val_ds = RecruitViewDataset(split="val", augment=False, **common)
    test_ds = RecruitViewDataset(split="test", augment=False, **common)

    overlap = len(set(train_ds.df["user_no"]) & set(test_ds.df["user_no"]))
    assert overlap == 0, f"Detected user leakage across splits: {overlap} overlapping users."

    split_info = {
        "split_mode": "user_disjoint",
        "sizes": (len(train_ds), len(val_ds), len(test_ds)),
        "train_test_user_overlap": overlap,
        "test_unique_users": int(test_ds.df["user_no"].nunique()),
    }
    return train_ds, val_ds, test_ds, split_info


@torch.inference_mode()
def evaluate_with_preds(model: CRMF, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    """Evaluate CRMF and return raw/winsorized metrics alongside predictions."""
    model.eval()
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    router_all: List[np.ndarray] = []
    mod_accum: Dict[str, List[float]] = {"text": [], "audio": [], "video": []}

    for batch in loader:
        preds, _, router_weights, mod_mass = model(
            pixel_values=batch["pixel_values"].to(device, non_blocking=True),
            audio_values=batch["audio_values"].to(device, non_blocking=True),
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            audio_attention_mask=batch["audio_attention_mask"].to(device, non_blocking=True),
        )
        preds_all.append(preds.cpu().numpy())
        targets_all.append(batch["targets"].numpy())
        router_all.append(router_weights.cpu().numpy())
        for k in mod_accum:
            mod_accum[k].append(float(mod_mass[k]))

    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    y_true_win = soft_winsorize(torch.from_numpy(y_true)).numpy()

    macro_raw, per_target = compute_metrics(y_true, y_pred)
    macro_win, _ = compute_metrics(y_true_win, y_pred)
    router_mean = np.concatenate(router_all, axis=0).mean(axis=0)

    return {
        "y_pred": y_pred,
        "y_true": y_true,
        "macro": macro_raw,
        "macro_win": macro_win,
        "per_target": per_target,
        "router_weights": {
            "H": round(float(router_mean[0]), 4),
            "S": round(float(router_mean[1]), 4),
            "E": round(float(router_mean[2]), 4),
        },
        "modality_mass": {k: round(float(np.mean(v)), 3) for k, v in mod_accum.items()},
    }


def compute_ensemble_metrics(
    val_preds_list: Sequence[np.ndarray],
    val_true: np.ndarray,
    test_preds_list: Sequence[np.ndarray],
    test_true: np.ndarray,
) -> Dict[str, Any]:
    """Compute equal-weight (50/50), val-weighted, and rank-averaged ensemble metrics."""
    y_true_win = soft_winsorize(torch.from_numpy(test_true)).numpy()

    # 1. Equal-weight average (50/50)
    avg_pred = np.mean(test_preds_list, axis=0)
    avg_raw, avg_pt = compute_metrics(test_true, avg_pred)
    avg_win, _ = compute_metrics(y_true_win, avg_pred)

    # 2. Validation-weighted average
    best_w, best_v = 0.5, -1.0
    for w in np.linspace(0.1, 0.9, 17):
        vp = w * val_preds_list[0] + (1.0 - w) * val_preds_list[1]
        v = compute_metrics(val_true, vp)[0]["spearman_rho"]
        if v > best_v:
            best_v, best_w = v, float(w)
    weights = [best_w, 1.0 - best_w]

    w_pred = weights[0] * test_preds_list[0] + weights[1] * test_preds_list[1]
    w_raw, _ = compute_metrics(test_true, w_pred)
    w_win, _ = compute_metrics(y_true_win, w_pred)

    # 3. Rank average
    rank_stack = [
        np.column_stack([rankdata(p[:, j]) / len(p) for j in range(p.shape[1])])
        for p in test_preds_list
    ]
    rank_pred = np.mean(rank_stack, axis=0)
    rank_raw, _ = compute_metrics(test_true, rank_pred)

    return {
        "weights": [round(float(w), 3) for w in weights],
        "simple_avg_raw": {k: round(float(v), 4) for k, v in avg_raw.items()},
        "simple_avg_win": {k: round(float(v), 4) for k, v in avg_win.items()},
        "val_weighted_raw": {k: round(float(v), 4) for k, v in w_raw.items()},
        "val_weighted_win": {k: round(float(v), 4) for k, v in w_win.items()},
        "rank_avg_rho": round(float(rank_raw["spearman_rho"]), 4),
        "simple_avg_per_target": avg_pt.to_dict(orient="records"),
    }


def run_experiment(
    *,
    tag: str,
    output_dir: Path,
    weights_dir: Path,
    metadata_path: str,
    video_root: str,
    cache_dir: str,
    seed: int,
    audio_model_name: str,
    epochs: int = 30,
    patience: int = 5,
    batch_size: int = 4,
    unfreeze_layers: int = 6,
    video_unfreeze_layers: int = 6,
    num_audio_tokens: int = 32,
    text_lr: float = 1e-5,
    audio_lr: float = 1e-5,
    video_lr: float = 2e-5,
    head_lr: float = 1e-4,
    backbone_wd: float = 0.05,
    head_wd: float = 0.10,
    lambda_corr: float = 0.5,
    lambda_cov: float = 0.15,
    augment: bool = True,
    device: torch.device,
    rank: int,
    local_rank: int,
) -> Optional[Dict[str, Any]]:
    """Train and evaluate one CRMF configuration, saving best weights under `weights_dir/<tag>/`."""
    set_seeds(seed + rank)

    run_dir = output_dir / tag
    exp_weights_dir = weights_dir / tag
    best_ckpt_path = exp_weights_dir / "best_model.pt"

    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        exp_weights_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    train_ds, val_ds, test_ds, split_info = build_datasets(
        metadata_path=metadata_path,
        video_root=video_root,
        cache_dir=cache_dir,
        seed=seed,
        augment=augment,
    )

    # Download/load HuggingFace checkpoints on rank 0 first to avoid cache races
    if rank != 0:
        dist.barrier()
    model = call_supported(
        CRMF,
        d_model=768,
        unfreeze_layers=unfreeze_layers,
        video_unfreeze_layers=video_unfreeze_layers,
        num_audio_tokens=num_audio_tokens,
        audio_model_name=audio_model_name,
        video_model_name="MCG-NJU/videomae-base",
        balanced_pool=False,
        video_only=False,
    ).to(device)
    if rank == 0:
        dist.barrier()

    if hasattr(model, "pre_fusion"):
        model.pre_fusion.modality_dropout = 0.30
        model.pre_fusion.balance_weight = 1.0

    collator = CRMFCollator(model.extractor.tokenizer, max_text_len=512)
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=seed, drop_last=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collator,
    )

    criterion = call_supported(
        CRMFLoss,
        lambda_corr=lambda_corr,
        lambda_cov=lambda_cov,
        cov_mode="corr",
    ).to(device)

    ddp_model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
    )

    optimizer, max_lrs = call_supported(
        build_optimizer,
        model=model,
        criterion=criterion,
        text_lr=text_lr,
        audio_lr=audio_lr,
        video_lr=video_lr,
        head_lr=head_lr,
        backbone_wd=backbone_wd,
        head_wd=head_wd,
        video_layer_decay=1.0,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    if rank == 0:
        n_total = sum(p.numel() for p in model.parameters()) / 1e6
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(
            f"\n==================== [{tag}] ====================\n"
            f"audio={audio_model_name} | seed={seed} | splits={split_info['sizes']} | "
            f"user_overlap={split_info['train_test_user_overlap']} | "
            f"params={n_train:.1f}M / {n_total:.1f}M | weights={best_ckpt_path}",
            flush=True,
        )

    best_val_rho = -float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        criterion.train()

        epoch_losses: List[float] = []
        last_betas: List[float] = []
        tr_preds: List[np.ndarray] = []
        tr_targets: List[np.ndarray] = []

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
            preds_g = gather_all_ranks(preds)
            targets_g = gather_all_ranks(targets)

            loss, task_raw, betas = call_supported(
                criterion,
                preds_live=preds,
                targets_live=targets,
                preds_global=preds_g,
                targets_global=targets_g,
                router_reg_loss=router_reg,
                head_reg_loss=model.head.adapter_reg_loss(),
                world_size=1,
            )
            loss.backward()

            if hasattr(criterion, "log_vars") and criterion.log_vars.grad is not None:
                dist.all_reduce(criterion.log_vars.grad, op=dist.ReduceOp.AVG)
            dist.all_reduce(task_raw, op=dist.ReduceOp.AVG)

            trainable = [
                p for p in list(ddp_model.parameters()) + list(criterion.parameters()) if p.requires_grad
            ]
            nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            criterion.update_ema(task_raw)

            if rank == 0:
                raw_b = betas.get("betas", []) if isinstance(betas, dict) else betas
                loss_val = betas.get("loss_total", loss.detach()) if isinstance(betas, dict) else loss.detach()
                epoch_losses.append(float(loss_val))
                if torch.is_tensor(raw_b):
                    last_betas = [round(float(x), 3) for x in raw_b.detach().cpu()]
                else:
                    last_betas = [round(float(x), 3) for x in raw_b]
                tr_preds.append(preds.detach().cpu().numpy())
                tr_targets.append(targets.detach().cpu().numpy())

        stop_flag = torch.tensor(0, device=device)
        if rank == 0:
            tr_macro, _ = compute_metrics(np.concatenate(tr_targets), np.concatenate(tr_preds))
            val_res = evaluate_with_preds(model, val_loader, device)
            val_rho = float(val_res["macro"]["spearman_rho"])
            mean_loss = float(np.mean(epoch_losses))

            history.append({
                "epoch": epoch,
                "loss": round(mean_loss, 4),
                "betas": last_betas,
                "tr_rho": round(float(tr_macro["spearman_rho"]), 4),
                "val_rho": round(val_rho, 4),
                "val_r": round(float(val_res["macro"]["pearson_r"]), 4),
                "val_mse_raw": round(float(val_res["macro"]["mse"]), 4),
                "val_mse_win": round(float(val_res["macro_win"]["mse"]), 4),
                "mod": val_res["modality_mass"],
            })
            print(
                f"[{tag}] Ep {epoch:02d}/{epochs} | loss={mean_loss:.4f} | betas={last_betas} | "
                f"tr_rho={tr_macro['spearman_rho']:.4f} | val_rho={val_rho:.4f} | "
                f"r={val_res['macro']['pearson_r']:.4f} | "
                f"MSE(raw/win)={val_res['macro']['mse']:.3f}/{val_res['macro_win']['mse']:.3f} | "
                f"mod={val_res['modality_mass']}",
                flush=True,
            )

            if val_rho > best_val_rho:
                best_val_rho = val_rho
                best_epoch = epoch
                no_improve = 0
                torch.save(model.state_dict(), best_ckpt_path)
            else:
                no_improve += 1
                if no_improve >= patience:
                    stop_flag.fill_(1)

        dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break

    dist.barrier()

    result: Optional[Dict[str, Any]] = None
    if rank == 0:
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
        val_best = evaluate_with_preds(model, val_loader, device)
        test_best = evaluate_with_preds(model, test_loader, device)

        np.save(run_dir / "val_preds.npy", val_best["y_pred"])
        np.save(run_dir / "val_targets.npy", val_best["y_true"])
        np.save(run_dir / "test_preds.npy", test_best["y_pred"])
        np.save(run_dir / "test_targets.npy", test_best["y_true"])

        result = {
            "tag": tag,
            "audio_model": audio_model_name,
            "seed": seed,
            "split_info": split_info,
            "best_epoch": best_epoch,
            "stopped_epoch": len(history),
            "val_rho": round(float(val_best["macro"]["spearman_rho"]), 4),
            "test_raw": {k: round(float(v), 4) for k, v in test_best["macro"].items()},
            "test_win": {k: round(float(v), 4) for k, v in test_best["macro_win"].items()},
            "router_weights": test_best["router_weights"],
            "modality_mass": test_best["modality_mass"],
            "per_target": test_best["per_target"].to_dict(orient="records"),
            "history": history,
            "pred_dir": str(run_dir),
            "weights_path": str(best_ckpt_path),
        }

        with open(exp_weights_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(
            f"--> [{tag} DONE] best_ep={best_epoch}/{len(history)} | val_rho={result['val_rho']:.4f} | "
            f"test_rho={result['test_raw']['spearman_rho']:.4f} | "
            f"tau={result['test_raw']['kendall_tau_b']:.4f} | "
            f"c_idx={result['test_raw']['c_index']:.4f} | "
            f"r={result['test_raw']['pearson_r']:.4f} | "
            f"MSE(raw/win)={result['test_raw']['mse']:.4f}/{result['test_win']['mse']:.4f} | "
            f"mod={result['modality_mass']} | router={result['router_weights']} | "
            f"saved={best_ckpt_path}",
            flush=True,
        )

    dist.barrier()

    del ddp_model, model, criterion, optimizer, scheduler, train_loader, val_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _format_single_backbone_section(title: str, runs: List[Dict[str, Any]]) -> List[str]:
    lines = [f"=== {title} ==="]
    for r in runs:
        lines.append(
            f"  seed={r['seed']:4d} | val={r['val_rho']:.4f} | "
            f"test_rho={r['test_raw']['spearman_rho']:.4f} | tau={r['test_raw']['kendall_tau_b']:.4f} | "
            f"c_idx={r['test_raw']['c_index']:.4f} | r={r['test_raw']['pearson_r']:.4f} | "
            f"MSE(raw/win)={r['test_raw']['mse']:.4f}/{r['test_win']['mse']:.4f} | "
            f"mod={r['modality_mass']} | ckpt={r['weights_path']}"
        )

    rhos = [r["test_raw"]["spearman_rho"] for r in runs]
    taus = [r["test_raw"]["kendall_tau_b"] for r in runs]
    cidx = [r["test_raw"]["c_index"] for r in runs]
    rs = [r["test_raw"]["pearson_r"] for r in runs]
    mse_r = [r["test_raw"]["mse"] for r in runs]
    mse_w = [r["test_win"]["mse"] for r in runs]
    lines.append(
        f"  --> MEAN ± STD ({len(runs)} seeds): "
        f"rho={np.mean(rhos):.4f}±{np.std(rhos):.4f} | "
        f"tau={np.mean(taus):.4f}±{np.std(taus):.4f} | "
        f"c_idx={np.mean(cidx):.4f}±{np.std(cidx):.4f} | "
        f"r={np.mean(rs):.4f}±{np.std(rs):.4f} | "
        f"MSE_raw={np.mean(mse_r):.4f}±{np.std(mse_r):.4f} | "
        f"MSE_win={np.mean(mse_w):.4f}±{np.std(mse_w):.4f}\n"
    )
    return lines


def write_report(output_dir: Path, state: Dict[str, Any]) -> None:
    """Persist structured JSON and human-readable benchmark report."""
    with open(output_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    lines: List[str] = [
        "========================================================================",
        f"CRMF USER-DISJOINT BENCHMARK REPORT | Updated: {datetime.now().isoformat(timespec='seconds')}",
        f"Weights Directory: {state['weights_dir']}",
        f"Paper Target CRMF (VMAE+w2v2): rho={PAPER_TARGET['spearman_rho']}, "
        f"tau={PAPER_TARGET['kendall_tau_b']}, c_idx={PAPER_TARGET['c_index']}, "
        f"r={PAPER_TARGET['pearson_r']}, mse={PAPER_TARGET['mse']}",
        "========================================================================\n",
    ]

    if state["w2v2"]:
        lines.extend(_format_single_backbone_section("CRMF (VideoMAE + Wav2Vec2)", state["w2v2"]))

        pt_rows = []
        for t_name in TARGET_COLS:
            vals = [
                next(x["spearman_rho"] for x in r["per_target"] if x["target"] == t_name)
                for r in state["w2v2"]
            ]
            p_val = PAPER_PER_TARGET_RHO[t_name]
            pt_rows.append({
                "target": t_name,
                "our_mean": round(float(np.mean(vals)), 4),
                "our_std": round(float(np.std(vals)), 4),
                "paper": p_val,
                "gap": round(float(np.mean(vals) - p_val), 4),
            })
        lines.append("--- Per-Target Mean vs Paper (Tables 8 & 9, VMAE + Wav2Vec2) ---")
        lines.append(pd.DataFrame(pt_rows).to_string(index=False))
        lines.append("")

    if state["hubert"]:
        lines.extend(_format_single_backbone_section("CRMF (VideoMAE + HuBERT)", state["hubert"]))

    if state["ensembles"]:
        lines.append("=== Ensemble: CRMF (VMAE+Wav2Vec2) + CRMF (VMAE+HuBERT) ===")
        ens_rhos: List[float] = []
        ens_mse_w: List[float] = []
        for e in state["ensembles"]:
            rho_50 = e["simple_avg_raw"]["spearman_rho"]
            ens_rhos.append(rho_50)
            ens_mse_w.append(e["simple_avg_win"]["mse"])
            gain = rho_50 - max(e["w2v2_rho"], e["hubert_rho"])
            lines.append(
                f"  seed={e['seed']:4d} | w2v2={e['w2v2_rho']:.4f} | hubert={e['hubert_rho']:.4f} | "
                f"ENS_50/50={rho_50:.4f} (gain={gain:+.4f}) | "
                f"ENS_valW({e['weights']})={e['val_weighted_raw']['spearman_rho']:.4f} | "
                f"ENS_rank={e['rank_avg_rho']:.4f} | "
                f"MSE(raw/win)={e['simple_avg_raw']['mse']:.4f}/{e['simple_avg_win']['mse']:.4f}"
            )
        lines.append(
            f"  --> ENSEMBLE 50/50 MEAN ± STD ({len(ens_rhos)} seeds): "
            f"rho={np.mean(ens_rhos):.4f}±{np.std(ens_rhos):.4f} | "
            f"MSE_win={np.mean(ens_mse_w):.4f}±{np.std(ens_mse_w):.4f}\n"
        )

    (output_dir / "BENCHMARK_REPORT.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce CRMF 5-seed user-disjoint benchmark (Wav2Vec2, HuBERT, and 50/50 Ensemble)."
    )
    parser.add_argument("--metadata", type=str, default="datasets/RecruitView/metadata.jsonl")
    parser.add_argument("--video-root", type=str, default="datasets/RecruitView/videos")
    parser.add_argument("--cache-dir", type=str, default="cache/recruitview_pt")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for logs, predictions, and report.")
    parser.add_argument("--weights-dir", type=str, default="crmf_best_weights", help="Root directory for per-experiment weights.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 752, 2024, 2025])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU batch size (eff_batch = batch_size * world_size).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()

    try:
        out_box: List[Optional[str]] = [None]
        if rank == 0:
            default_out = f"runs/benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            out_box[0] = args.output_dir or default_out
        dist.broadcast_object_list(out_box, src=0)

        output_dir = Path(str(out_box[0]))
        weights_dir = Path(args.weights_dir)
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            weights_dir.mkdir(parents=True, exist_ok=True)
            print(f"Output dir:  {output_dir}\nWeights dir: {weights_dir}", flush=True)
        dist.barrier()

        state: Dict[str, Any] = {
            "output_dir": str(output_dir),
            "weights_dir": str(weights_dir),
            "seeds": args.seeds,
            "w2v2": [],
            "hubert": [],
            "ensembles": [],
        }

        w2v2_by_seed: Dict[int, Dict[str, Any]] = {}

        # 1. CRMF (VideoMAE + Wav2Vec2)
        for seed in args.seeds:
            res = run_experiment(
                tag=f"crmf_w2v2_seed{seed}",
                output_dir=output_dir,
                weights_dir=weights_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                seed=seed,
                audio_model_name=AUDIO_BACKBONES["w2v2"],
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                device=device,
                rank=rank,
                local_rank=local_rank,
            )
            if rank == 0 and res is not None:
                state["w2v2"].append(res)
                w2v2_by_seed[seed] = res
                write_report(output_dir, state)

        # 2. CRMF (VideoMAE + HuBERT) + 50/50 Ensemble
        for seed in args.seeds:
            res = run_experiment(
                tag=f"crmf_hubert_seed{seed}",
                output_dir=output_dir,
                weights_dir=weights_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                seed=seed,
                audio_model_name=AUDIO_BACKBONES["hubert"],
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                device=device,
                rank=rank,
                local_rank=local_rank,
            )
            if rank == 0 and res is not None:
                state["hubert"].append(res)
                if seed in w2v2_by_seed:
                    p_w2v = Path(w2v2_by_seed[seed]["pred_dir"])
                    p_hub = Path(res["pred_dir"])
                    ens = compute_ensemble_metrics(
                        val_preds_list=[np.load(p_w2v / "val_preds.npy"), np.load(p_hub / "val_preds.npy")],
                        val_true=np.load(p_w2v / "val_targets.npy"),
                        test_preds_list=[np.load(p_w2v / "test_preds.npy"), np.load(p_hub / "test_preds.npy")],
                        test_true=np.load(p_w2v / "test_targets.npy"),
                    )
                    ens["seed"] = seed
                    ens["w2v2_rho"] = w2v2_by_seed[seed]["test_raw"]["spearman_rho"]
                    ens["hubert_rho"] = res["test_raw"]["spearman_rho"]
                    state["ensembles"].append(ens)
                write_report(output_dir, state)

        if rank == 0:
            print("\n" + (output_dir / "BENCHMARK_REPORT.txt").read_text(encoding="utf-8"), flush=True)

        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)


if __name__ == "__main__":
    main()
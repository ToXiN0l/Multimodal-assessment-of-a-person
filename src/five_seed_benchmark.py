import argparse
import gc
import inspect
import json
import os
import random
import shutil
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
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from src.collator import CRMFCollator, PAPER_TARGET, build_optimizer, compute_metrics
from src.dataset import RecruitViewDataset, TARGET_COLS
from src.model import CRMF, CRMFLoss, soft_winsorize

# Таблицы 8 и 9 статьи arXiv:2512.00450 для CRMF (VMAE + w2v2)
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


def call_supported(fn: Any, **kwargs: Any) -> Any:
    """Передаёт только те именованные аргументы, которые поддерживает текущая сигнатура fn."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def gather_all_ranks(tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat(dist_nn.all_gather(tensor.contiguous()), dim=0)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_icc_table(metadata_path: str, video_root: str, cache_dir: str) -> pd.DataFrame:
    """Считает ICC(1) и Eta^2 по user_no для всех 12 шкал."""
    ds_all = RecruitViewDataset(
        metadata_source=metadata_path,
        video_root=video_root,
        cache_dir=cache_dir,
        split="all",
        augment=False,
    )
    df = ds_all.df.copy()
    rows: List[Dict[str, Any]] = []
    for col in TARGET_COLS:
        g = df.groupby("user_no")[col]
        n_groups = g.ngroups
        n_total = len(df)
        k_bar = (n_total - (g.size() ** 2).sum() / n_total) / (n_groups - 1)
        grand_mean = df[col].mean()
        ss_between = (g.size() * (g.mean() - grand_mean) ** 2).sum()
        ss_within = ((df[col] - g.transform("mean")) ** 2).sum()
        msb = ss_between / (n_groups - 1)
        msw = ss_within / (n_total - n_groups)
        icc1 = (msb - msw) / (msb + (k_bar - 1.0) * msw)
        eta_sq = ss_between / (ss_between + ss_within)
        rows.append({
            "target": col,
            "icc1": round(float(icc1), 4),
            "eta_sq": round(float(eta_sq), 4),
            "within_std": round(float(g.std().mean()), 4),
            "between_std": round(float(g.mean().std()), 4),
        })
    return pd.DataFrame(rows)


def build_datasets(
    metadata_path: str,
    video_root: str,
    cache_dir: str,
    split_seed: int,
    split_mode: str = "user_disjoint",  # "user_disjoint" или "clip_random"
    augment: bool = True,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    common = dict(
        metadata_source=metadata_path,
        video_root=video_root,
        cache_dir=cache_dir,
        seed=split_seed,
    )
    if split_mode == "user_disjoint":
        train_ds = RecruitViewDataset(split="train", augment=augment, **common)
        val_ds = RecruitViewDataset(split="val", augment=False, **common)
        test_ds = RecruitViewDataset(split="test", augment=False, **common)
        overlap = len(set(train_ds.df["user_no"]) & set(test_ds.df["user_no"]))
        info = {
            "split_mode": split_mode,
            "sizes": (len(train_ds), len(val_ds), len(test_ds)),
            "train_test_user_overlap": overlap,
            "test_unique_users": int(test_ds.df["user_no"].nunique()),
        }
        return train_ds, val_ds, test_ds, info

    # Clip-level random split (70/15/15) для проверки гипотезы утечки идентичности
    full_train = RecruitViewDataset(split="all", augment=augment, **common)
    full_eval = RecruitViewDataset(split="all", augment=False, **common)
    n = len(full_eval)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    n_tr = int(round(n * 0.70))
    n_va = int(round(n * 0.15))
    tr_idx = perm[:n_tr].tolist()
    va_idx = perm[n_tr : n_tr + n_va].tolist()
    te_idx = perm[n_tr + n_va :].tolist()

    tr_users = set(full_eval.df.iloc[tr_idx]["user_no"])
    te_users = set(full_eval.df.iloc[te_idx]["user_no"])
    info = {
        "split_mode": split_mode,
        "sizes": (len(tr_idx), len(va_idx), len(te_idx)),
        "train_test_user_overlap": len(tr_users & te_users),
        "test_unique_users": len(te_users),
    }
    return Subset(full_train, tr_idx), Subset(full_eval, va_idx), Subset(full_eval, te_idx), info


@torch.inference_mode()
def evaluate_with_preds(model: CRMF, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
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
    """Считает простое среднее, взвешенное по val_rho и ранговое усреднение."""
    # 1. Простое среднее предсказаний (сохраняет масштаб и MSE)
    avg_pred = np.mean(test_preds_list, axis=0)
    avg_raw, avg_pt = compute_metrics(test_true, avg_pred)
    avg_win, _ = compute_metrics(soft_winsorize(torch.from_numpy(test_true)).numpy(), avg_pred)

    # 2. Взвешенное по val_rho (подбор весов на сетке для 2 моделей, иначе пропорционально val_rho^2)
    val_rhos = [max(0.01, compute_metrics(val_true, vp)[0]["spearman_rho"]) for vp in val_preds_list]
    if len(val_preds_list) == 2:
        best_w, best_v = 0.5, -1.0
        for w in np.linspace(0.1, 0.9, 17):
            vp = w * val_preds_list[0] + (1.0 - w) * val_preds_list[1]
            v = compute_metrics(val_true, vp)[0]["spearman_rho"]
            if v > best_v:
                best_v, best_w = v, float(w)
        weights = [best_w, 1.0 - best_w]
    else:
        w_arr = np.array(val_rhos, dtype=np.float64) ** 2
        weights = (w_arr / w_arr.sum()).tolist()

    w_pred = sum(w * p for w, p in zip(weights, test_preds_list))
    w_raw, _ = compute_metrics(test_true, w_pred)
    w_win, _ = compute_metrics(soft_winsorize(torch.from_numpy(test_true)).numpy(), w_pred)

    # 3. Ранговое усреднение (оптимизирует именно ранговые метрики)
    rank_stack = []
    for p in test_preds_list:
        r_mat = np.column_stack([rankdata(p[:, j]) / len(p) for j in range(p.shape[1])])
        rank_stack.append(r_mat)
    rank_pred = np.mean(rank_stack, axis=0)
    rank_raw, _ = compute_metrics(test_true, rank_pred)

    return {
        "weights": [round(float(w), 3) for w in weights],
        "simple_avg_raw": avg_raw,
        "simple_avg_win": avg_win,
        "val_weighted_raw": w_raw,
        "val_weighted_win": w_win,
        "rank_avg_rho": round(float(rank_raw["spearman_rho"]), 4),
        "simple_avg_per_target": avg_pt.to_dict(orient="records"),
    }


def run_single_experiment(
    *,
    tag: str,
    suite_dir: Path,
    metadata_path: str,
    video_root: str,
    cache_dir: str,
    split_seed: int,
    train_seed: int,
    split_mode: str = "user_disjoint",
    audio_model_name: str = "facebook/wav2vec2-base",
    video_only: bool = False,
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
    world_size: int,
) -> Optional[Dict[str, Any]]:
    set_seeds(train_seed + rank)
    run_dir = suite_dir / tag
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    train_ds, val_ds, test_ds, split_info = build_datasets(
        metadata_path=metadata_path,
        video_root=video_root,
        cache_dir=cache_dir,
        split_seed=split_seed,
        split_mode=split_mode,
        augment=augment,
    )

    # Сначала грузит rank 0, чтобы кэш HF (вкл. HuBERT) скачался без гонок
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
        video_only=video_only,
    ).to(device)
    if rank == 0:
        dist.barrier()

    if hasattr(model, "pre_fusion"):
        model.pre_fusion.modality_dropout = 0.30
        model.pre_fusion.balance_weight = 1.0

    collator = CRMFCollator(model.extractor.tokenizer, max_text_len=512)
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=train_seed, drop_last=True)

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
        find_unused_parameters=video_only,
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
            f"mode={'video_only' if video_only else 'e2e'} | audio={audio_model_name} | "
            f"split={split_mode} (s={split_seed}, tr_s={train_seed}) | "
            f"sizes={split_info['sizes']} | user_overlap={split_info['train_test_user_overlap']} | "
            f"params={n_train:.1f}M / {n_total:.1f}M",
            flush=True,
        )

    best_val_rho = -float("inf")
    best_epoch = 0
    no_improve = 0
    tmp_ckpt = run_dir / "_tmp_best.pt"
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
                torch.save(model.state_dict(), tmp_ckpt)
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
        model.load_state_dict(torch.load(tmp_ckpt, map_location=device, weights_only=True))
        val_best = evaluate_with_preds(model, val_loader, device)
        test_best = evaluate_with_preds(model, test_loader, device)

        # Сохраняем лёгкие предсказания для ансамблей
        np.save(run_dir / "val_preds.npy", val_best["y_pred"])
        np.save(run_dir / "val_targets.npy", val_best["y_true"])
        np.save(run_dir / "test_preds.npy", test_best["y_pred"])
        np.save(run_dir / "test_targets.npy", test_best["y_true"])

        result = {
            "tag": tag,
            "audio_model": audio_model_name,
            "video_only": video_only,
            "split_mode": split_mode,
            "split_seed": split_seed,
            "train_seed": train_seed,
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
            "tmp_ckpt": str(tmp_ckpt),
        }

        print(
            f"--> [{tag} DONE] best_ep={best_epoch}/{len(history)} | val_rho={result['val_rho']:.4f} | "
            f"test_rho={result['test_raw']['spearman_rho']:.4f} | "
            f"tau={result['test_raw']['kendall_tau_b']:.4f} | "
            f"c_idx={result['test_raw']['c_index']:.4f} | "
            f"r={result['test_raw']['pearson_r']:.4f} | "
            f"MSE(raw/win)={result['test_raw']['mse']:.4f}/{result['test_win']['mse']:.4f} | "
            f"mod={result['modality_mass']} | router={result['router_weights']}",
            flush=True,
        )

    dist.barrier()

    # Освобождаем GPU память перед следующим прогоном
    del ddp_model, model, criterion, optimizer, scheduler, train_loader, val_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def write_report(suite_dir: Path, state: Dict[str, Any]) -> None:
    """Пишет обновляемый сводный отчёт после каждого завершённого блока."""
    with open(suite_dir / "overnight_results.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    lines: List[str] = [
        "========================================================================",
        f"CRMF OVERNIGHT SUITE REPORT | Updated: {datetime.now().isoformat(timespec='seconds')}",
        f"Paper Target CRMF (VMAE+w2v2): rho={PAPER_TARGET['spearman_rho']}, "
        f"tau={PAPER_TARGET['kendall_tau_b']}, c_idx={PAPER_TARGET['c_index']}, "
        f"r={PAPER_TARGET['pearson_r']}, mse={PAPER_TARGET['mse']}",
        "========================================================================\n",
    ]

    # Блок 1: ICC + Leakage
    if "icc" in state:
        icc_df = pd.DataFrame(state["icc"])
        lines.append("=== [STEP 3A] ICC(1) & Eta^2 by user_no ===")
        lines.append(icc_df.to_string(index=False))
        lines.append(f"Mean ICC(1) = {icc_df['icc1'].mean():.4f} | Mean Eta^2 = {icc_df['eta_sq'].mean():.4f}\n")

    if "step3_leakage" in state and state["step3_leakage"]:
        lines.append("=== [STEP 3B] Clip-Level Split Leakage Test (seed=42) ===")
        for item in state["step3_leakage"]:
            lines.append(
                f"  {item['tag']:26s} | user_overlap={item['split_info']['train_test_user_overlap']:3d} | "
                f"val_rho={item['val_rho']:.4f} | test_rho={item['test_raw']['spearman_rho']:.4f} | "
                f"r={item['test_raw']['pearson_r']:.4f} | "
                f"MSE(raw/win)={item['test_raw']['mse']:.4f}/{item['test_win']['mse']:.4f} | "
                f"mod={item['modality_mass']}"
            )
        lines.append("")

    # Блок 2: 5-seed w2v2
    if "step1_w2v2_5seeds" in state and state["step1_w2v2_5seeds"]:
        runs = state["step1_w2v2_5seeds"]
        lines.append("=== [STEP 1] 5-Seed User-Disjoint Benchmark: CRMF (VMAE + Wav2Vec2) ===")
        for r in runs:
            lines.append(
                f"  seed={r['split_seed']:4d} | val={r['val_rho']:.4f} | "
                f"test_rho={r['test_raw']['spearman_rho']:.4f} | tau={r['test_raw']['kendall_tau_b']:.4f} | "
                f"c_idx={r['test_raw']['c_index']:.4f} | r={r['test_raw']['pearson_r']:.4f} | "
                f"MSE(raw/win)={r['test_raw']['mse']:.4f}/{r['test_win']['mse']:.4f} | "
                f"mod={r['modality_mass']}"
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

        # Попризнаковая сводка против Таблиц 8 и 9 статьи
        pt_rows = []
        for t_name in TARGET_COLS:
            vals = [
                next(x["spearman_rho"] for x in r["per_target"] if x["target"] == t_name)
                for r in runs
            ]
            p_val = PAPER_PER_TARGET_RHO[t_name]
            pt_rows.append({
                "target": t_name,
                "our_mean": round(float(np.mean(vals)), 4),
                "our_std": round(float(np.std(vals)), 4),
                "paper": p_val,
                "gap": round(float(np.mean(vals) - p_val), 4),
            })
        lines.append("--- Per-Target 5-Seed Mean vs Paper (Tables 8 & 9) ---")
        lines.append(pd.DataFrame(pt_rows).to_string(index=False))
        lines.append("")

    # Блок 3A: HuBERT + Ансамбль w2v2 + HuBERT
    if "step2_hubert" in state and state["step2_hubert"]:
        h_runs = state["step2_hubert"]
        lines.append("=== [STEP 2A] CRMF (VMAE + HuBERT) ===")
        for r in h_runs:
            lines.append(
                f"  seed={r['split_seed']:4d} | val={r['val_rho']:.4f} | "
                f"test_rho={r['test_raw']['spearman_rho']:.4f} | r={r['test_raw']['pearson_r']:.4f} | "
                f"MSE(raw/win)={r['test_raw']['mse']:.4f}/{r['test_win']['mse']:.4f} | "
                f"mod={r['modality_mass']}"
            )
        h_rhos = [r["test_raw"]["spearman_rho"] for r in h_runs]
        lines.append(f"  --> HuBERT MEAN ± STD: rho={np.mean(h_rhos):.4f}±{np.std(h_rhos):.4f}\n")

    if "step2_w2v2_hubert_ensembles" in state and state["step2_w2v2_hubert_ensembles"]:
        lines.append("=== [STEP 2A] Ensemble: VMAE+w2v2 + VMAE+HuBERT ===")
        ens_rhos = []
        for e in state["step2_w2v2_hubert_ensembles"]:
            ens_rhos.append(e["simple_avg_raw"]["spearman_rho"])
            lines.append(
                f"  seed={e['split_seed']:4d} | w2v2={e['w2v2_rho']:.4f} | hubert={e['hubert_rho']:.4f} | "
                f"ENS_50/50={e['simple_avg_raw']['spearman_rho']:.4f} (gain={e['simple_avg_raw']['spearman_rho'] - max(e['w2v2_rho'], e['hubert_rho']):+.4f}) | "
                f"ENS_valW({e['weights']})={e['val_weighted_raw']['spearman_rho']:.4f} | "
                f"ENS_rank={e['rank_avg_rho']:.4f} | "
                f"MSE(raw/win)={e['simple_avg_raw']['mse']:.4f}/{e['simple_avg_win']['mse']:.4f}"
            )
        lines.append(f"  --> ENSEMBLE 50/50 MEAN: rho={np.mean(ens_rhos):.4f}±{np.std(ens_rhos):.4f}\n")

    # Блок 3B: Фиксированный сплит 752 (разделение шума обучения + 4-модельный ансамбль)
    if state.get("step2_fixed_split_752", {}).get("models"):
        fs = state["step2_fixed_split_752"]
        lines.append("=== [STEP 2B] Fixed split_seed=752 (Train-Seed Variance & 4-Model Ensemble) ===")
        for m in fs["models"]:
            lines.append(
                f"  {m['tag']:26s} | train_seed={m['train_seed']:4d} | val={m['val_rho']:.4f} | "
                f"test_rho={m['test_raw']['spearman_rho']:.4f} | MSE(raw/win)={m['test_raw']['mse']:.4f}/{m['test_win']['mse']:.4f}"
            )
        w2v_rhos = [m["test_raw"]["spearman_rho"] for m in fs["models"] if "w2v2" in m["tag"]]
        lines.append(
            f"  --> Same-split w2v2 train-seed std ({len(w2v_rhos)} seeds): "
            f"{np.mean(w2v_rhos):.4f} ± {np.std(w2v_rhos):.4f}"
        )
        if "ens_3w2v2" in fs:
            e3 = fs["ens_3w2v2"]
            lines.append(
                f"  --> 3x w2v2 Ensemble:      rho={e3['simple_avg_raw']['spearman_rho']:.4f} | "
                f"rank_rho={e3['rank_avg_rho']:.4f} | "
                f"MSE(raw/win)={e3['simple_avg_raw']['mse']:.4f}/{e3['simple_avg_win']['mse']:.4f}"
            )
        if "ens_3w2v2_1hubert" in fs:
            e4 = fs["ens_3w2v2_1hubert"]
            lines.append(
                f"  --> 3x w2v2 + 1x HuBERT:   rho={e4['simple_avg_raw']['spearman_rho']:.4f} | "
                f"valW_rho={e4['val_weighted_raw']['spearman_rho']:.4f} | "
                f"rank_rho={e4['rank_avg_rho']:.4f} | "
                f"MSE(raw/win)={e4['simple_avg_raw']['mse']:.4f}/{e4['simple_avg_win']['mse']:.4f}"
            )
        lines.append("")

    report_text = "\n".join(lines)
    (suite_dir / "OVERNIGHT_REPORT.txt").write_text(report_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str, default="datasets/RecruitView/metadata.jsonl")
    parser.add_argument("--video-root", type=str, default="datasets/RecruitView/videos")
    parser.add_argument("--cache-dir", type=str, default="cache/recruitview_pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 752, 2024, 2025])
    parser.add_argument("--hubert-seeds", type=int, nargs="+", default=[42, 123, 752])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        suite_box: List[Optional[str]] = (
            [f"runs/overnight_{datetime.now().strftime('%Y%m%d_%H%M%S')}"]
            if rank == 0
            else [None]
        )
        dist.broadcast_object_list(suite_box, src=0)
        suite_dir = Path(str(suite_box[0]))
        if rank == 0:
            suite_dir.mkdir(parents=True, exist_ok=True)
            print(f"Overnight suite directory: {suite_dir}", flush=True)
        dist.barrier()

        state: Dict[str, Any] = {
            "suite_dir": str(suite_dir),
            "step3_leakage": [],
            "step1_w2v2_5seeds": [],
            "step2_hubert": [],
            "step2_w2v2_hubert_ensembles": [],
            "step2_fixed_split_752": {"models": []},
        }
        best_overall_rho = -1.0

        def finalize_ckpt(res: Optional[Dict[str, Any]], allow_record: bool = True) -> None:
            nonlocal best_overall_rho
            if rank != 0 or res is None:
                return
            tmp_path = Path(res.pop("tmp_ckpt"))
            rho = res["test_raw"]["spearman_rho"]
            if allow_record and rho > best_overall_rho and tmp_path.exists():
                best_overall_rho = rho
                shutil.copy2(tmp_path, suite_dir / "best_overnight_crmf.pt")
                state["best_single_model"] = {"tag": res["tag"], "test_rho": rho}
            if tmp_path.exists():
                tmp_path.unlink()

        # =====================================================================
        # БЛОК 1 (ШАГ 3): ICC по user_no + проверка clip-level утечки
        # =====================================================================
        if rank == 0:
            icc_df = compute_icc_table(args.metadata, args.video_root, args.cache_dir)
            state["icc"] = icc_df.to_dict(orient="records")
            print("\n=== ICC(1) by user_no ===\n" + icc_df.to_string(index=False), flush=True)
            write_report(suite_dir, state)
        dist.barrier()

        for leak_tag, is_vid_only in [
            ("step3_clip_video_only_s42", True),
            ("step3_clip_e2e_w2v2_s42", False),
        ]:
            res = run_single_experiment(
                tag=leak_tag,
                suite_dir=suite_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                split_seed=42,
                train_seed=42,
                split_mode="clip_random",
                audio_model_name="facebook/wav2vec2-base",
                video_only=is_vid_only,
                epochs=args.epochs,
                patience=args.patience,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            if rank == 0 and res is not None:
                finalize_ckpt(res, allow_record=False)  # не пишем clip-level в честный рекорд
                state["step3_leakage"].append(res)
                write_report(suite_dir, state)

        # =====================================================================
        # БЛОК 2 (ШАГ 1): 5-сидовый user-disjoint бенчмарк CRMF (VMAE + w2v2)
        # =====================================================================
        w2v2_by_seed: Dict[int, Dict[str, Any]] = {}
        for s in args.seeds:
            res = run_single_experiment(
                tag=f"step1_w2v2_s{s}",
                suite_dir=suite_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                split_seed=s,
                train_seed=s,
                split_mode="user_disjoint",
                audio_model_name="facebook/wav2vec2-base",
                video_only=False,
                epochs=args.epochs,
                patience=args.patience,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            if rank == 0 and res is not None:
                finalize_ckpt(res, allow_record=True)
                state["step1_w2v2_5seeds"].append(res)
                w2v2_by_seed[s] = res
                write_report(suite_dir, state)

        # =====================================================================
        # БЛОК 3A (ШАГ 2): CRMF (VMAE + HuBERT) + Ансамбль (w2v2 + HuBERT)
        # =====================================================================
        hubert_by_seed: Dict[int, Dict[str, Any]] = {}
        for s in args.hubert_seeds:
            res = run_single_experiment(
                tag=f"step2_hubert_s{s}",
                suite_dir=suite_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                split_seed=s,
                train_seed=s,
                split_mode="user_disjoint",
                audio_model_name="facebook/hubert-base-ls960",
                video_only=False,
                epochs=args.epochs,
                patience=args.patience,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            if rank == 0 and res is not None:
                finalize_ckpt(res, allow_record=True)
                state["step2_hubert"].append(res)
                hubert_by_seed[s] = res

                if s in w2v2_by_seed:
                    p_w2v = Path(w2v2_by_seed[s]["pred_dir"])
                    p_hub = Path(res["pred_dir"])
                    ens = compute_ensemble_metrics(
                        val_preds_list=[np.load(p_w2v / "val_preds.npy"), np.load(p_hub / "val_preds.npy")],
                        val_true=np.load(p_w2v / "val_targets.npy"),
                        test_preds_list=[np.load(p_w2v / "test_preds.npy"), np.load(p_hub / "test_preds.npy")],
                        test_true=np.load(p_w2v / "test_targets.npy"),
                    )
                    ens["split_seed"] = s
                    ens["w2v2_rho"] = w2v2_by_seed[s]["test_raw"]["spearman_rho"]
                    ens["hubert_rho"] = res["test_raw"]["spearman_rho"]
                    state["step2_w2v2_hubert_ensembles"].append(ens)
                write_report(suite_dir, state)

        # =====================================================================
        # БЛОК 3B (ШАГ 2): Фикс. split_seed=752, разные train_seed + 4-модельный ансамбль
        # =====================================================================
        if rank == 0 and 752 in w2v2_by_seed:
            state["step2_fixed_split_752"]["models"].append(w2v2_by_seed[752])

        extra_752_models: List[Dict[str, Any]] = []
        for tr_s in (101, 202):
            res = run_single_experiment(
                tag=f"step2_w2v2_s752_tr{tr_s}",
                suite_dir=suite_dir,
                metadata_path=args.metadata,
                video_root=args.video_root,
                cache_dir=args.cache_dir,
                split_seed=752,
                train_seed=tr_s,
                split_mode="user_disjoint",
                audio_model_name="facebook/wav2vec2-base",
                video_only=False,
                epochs=args.epochs,
                patience=args.patience,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            if rank == 0 and res is not None:
                finalize_ckpt(res, allow_record=True)
                extra_752_models.append(res)
                state["step2_fixed_split_752"]["models"].append(res)
                write_report(suite_dir, state)

        if rank == 0 and 752 in w2v2_by_seed:
            w2v_752_dirs = [Path(w2v2_by_seed[752]["pred_dir"])] + [
                Path(m["pred_dir"]) for m in extra_752_models
            ]
            state["step2_fixed_split_752"]["ens_3w2v2"] = compute_ensemble_metrics(
                val_preds_list=[np.load(d / "val_preds.npy") for d in w2v_752_dirs],
                val_true=np.load(w2v_752_dirs[0] / "val_targets.npy"),
                test_preds_list=[np.load(d / "test_preds.npy") for d in w2v_752_dirs],
                test_true=np.load(w2v_752_dirs[0] / "test_targets.npy"),
            )
            if 752 in hubert_by_seed:
                all4_dirs = w2v_752_dirs + [Path(hubert_by_seed[752]["pred_dir"])]
                state["step2_fixed_split_752"]["models"].append(hubert_by_seed[752])
                state["step2_fixed_split_752"]["ens_3w2v2_1hubert"] = compute_ensemble_metrics(
                    val_preds_list=[np.load(d / "val_preds.npy") for d in all4_dirs],
                    val_true=np.load(all4_dirs[0] / "val_targets.npy"),
                    test_preds_list=[np.load(d / "test_preds.npy") for d in all4_dirs],
                    test_true=np.load(all4_dirs[0] / "test_targets.npy"),
                )
            write_report(suite_dir, state)
            print("\n" + (suite_dir / "OVERNIGHT_REPORT.txt").read_text(encoding="utf-8"), flush=True)

        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)


if __name__ == "__main__":
    main()
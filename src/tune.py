import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import optuna
import torch
import torch.distributed as dist

from src.run import run_end_to_end


def run_overnight_tuning(n_trials: int = 16, base_seed: int = 752) -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()

    study: Optional[optuna.Study] = None
    if rank == 0:
        Path("runs").mkdir(parents=True, exist_ok=True)
        sampler = optuna.samplers.TPESampler(seed=base_seed, n_startup_trials=5)
        study = optuna.create_study(
            study_name="crmf_e2e_hpo",
            storage="sqlite:///runs/optuna_study.db",
            load_if_exists=True,
            direction="maximize",
            sampler=sampler,
        )

    for trial_idx in range(n_trials):
        params_box: List[Optional[Dict[str, Any]]] = [None]
        trial: Optional[optuna.Trial] = None

        if rank == 0 and study is not None:
            trial = study.ask()
            params_box[0] = {
                "seed": base_seed,
                "epochs": trial.suggest_int("epochs", 16, 26, step=2),
                "patience": 5,
                "unfreeze_layers": trial.suggest_categorical("unfreeze_layers", [4, 6]),
                "video_unfreeze_layers": trial.suggest_categorical("video_unfreeze_layers", [6, 8]),
                "num_audio_tokens": trial.suggest_categorical("num_audio_tokens", [8, 16]),
                "text_lr": trial.suggest_float("text_lr", 3.0e-6, 1.0e-5, log=True),
                "audio_lr": trial.suggest_float("audio_lr", 1.0e-6, 4.5e-6, log=True),
                "video_lr": trial.suggest_float("video_lr", 1.2e-5, 3.5e-5, log=True),
                "head_lr": trial.suggest_float("head_lr", 5.0e-5, 1.5e-4, log=True),
                "backbone_wd": trial.suggest_float("backbone_wd", 0.03, 0.12),
                "head_wd": trial.suggest_float("head_wd", 0.03, 0.12),
                "lambda_corr": trial.suggest_float("lambda_corr", 0.35, 0.75),
                "lambda_cov": trial.suggest_float("lambda_cov", 0.10, 0.25),
                "keep_checkpoint": False,
            }
            print(f"\n==================== OPTUNA TRIAL {trial_idx + 1}/{n_trials} ====================", flush=True)
            print(f"Params: {params_box[0]}", flush=True)

        dist.broadcast_object_list(params_box, src=0)
        cfg = params_box[0]
        assert cfg is not None

        val_rho = run_end_to_end(**cfg)

        if rank == 0 and study is not None and trial is not None:
            study.tell(trial, val_rho)
            print(
                f"Trial {trial_idx + 1} finished | val_rho={val_rho:.4f} | "
                f"best_val_rho={study.best_value:.4f} (trial #{study.best_trial.number})",
                flush=True,
            )

    # Финальная проверка лучшей конфигурации на 3 сидах (752, 42, 123)
    best_cfg_box: List[Optional[Dict[str, Any]]] = [None]
    if rank == 0 and study is not None:
        best_cfg = dict(study.best_params)
        best_cfg.update({"patience": 5, "keep_checkpoint": False})
        best_cfg_box[0] = best_cfg
        print("\n==================== FINAL 3-SEED EVAL OF BEST PARAMS ====================", flush=True)
        print(f"Best params: {best_cfg}", flush=True)

    dist.broadcast_object_list(best_cfg_box, src=0)
    final_cfg = best_cfg_box[0]
    assert final_cfg is not None

    for eval_seed in (752, 42, 123):
        run_end_to_end(seed=eval_seed, **final_cfg)

    dist.destroy_process_group()


if __name__ == "__main__":
    run_overnight_tuning(n_trials=16, base_seed=752)
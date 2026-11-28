import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

PERSONALITY_COLS: List[str] = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "overall_personality",
]

PERFORMANCE_COLS: List[str] = [
    "interview_score",
    "answer_score",
    "speaking_skills",
    "confidence_score",
    "facial_expression",
    "overall_performance",
]

TARGET_COLS: List[str] = PERSONALITY_COLS + PERFORMANCE_COLS

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
WHISPER_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d+)?\s*-\s*\d{1,2}:\d{2}(?:\.\d+)?\]")


def _resize_and_center_crop(img: Image.Image, size: int = 224) -> Image.Image:
    """Масштабирует короткую сторону до size и вырезает центр без искажения пропорций лица."""
    width, height = img.size
    scale = size / min(width, height)
    new_width = max(size, int(round(width * scale)))
    new_height = max(size, int(round(height * scale)))

    resized = img.resize((new_width, new_height), Image.BILINEAR)
    left = (new_width - size) // 2
    top = (new_height - size) // 2
    return resized.crop((left, top, left + size, top + size))


class RecruitViewDataset(Dataset):
    def __init__(
        self,
        metadata_source: Union[str, Path],
        video_root: Union[str, Path],
        split: str = "all",
        split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
        seed: int = 42,
        cache_dir: Optional[Union[str, Path]] = "cache/recruitview_pt_v3",
        num_frames: int = 16,
        frame_stride: int = 2,
        frame_size: int = 224,
        sample_rate: int = 16000,
        max_audio_sec: float = 60.0,
        augment: Optional[bool] = None,
        include_question: bool = True,
        strip_timestamps: bool = False,
    ) -> None:
        super().__init__()
        self.video_root = Path(video_root)
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.split = split.lower()
        self.augment = (self.split == "train") if augment is None else augment
        self.include_question = include_question
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.max_audio_samples = int(max_audio_sec * sample_rate)

        df = self._load_metadata(Path(metadata_source), strip_timestamps=strip_timestamps)
        self.df = self._select_split(df, split=self.split, ratios=split_ratios, seed=seed)
        self.records: List[Dict[str, Any]] = self.df.to_dict(orient="records")

    @staticmethod
    def _load_metadata(metadata_path: Path, strip_timestamps: bool = False) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        lines = metadata_path.read_text(encoding="utf-8").splitlines()

        for line in lines:
            if not line.strip():
                continue
            item = json.loads(line, strict=False)
            raw_transcript = str(item.get("transcript") or "")
            if strip_timestamps:
                raw_transcript = WHISPER_TS_RE.sub(" ", raw_transcript)
            clean_transcript = re.sub(r"\s+", " ", raw_transcript).strip()

            row: Dict[str, Any] = {
                "id": str(item["id"]),
                "file_name": str(item.get("file_name") or f"vid_{item['id']}.mp4"),
                "user_no": str(item["user_no"]),
                "question": str(item.get("question") or "").strip(),
                "clean_transcript": clean_transcript,
            }
            for col in TARGET_COLS:
                val = item.get(col)
                row[col] = float(val) if val is not None else np.nan
            rows.append(row)

        return pd.DataFrame(rows).dropna(subset=TARGET_COLS).reset_index(drop=True)

    @staticmethod
    def _select_split(
        df: pd.DataFrame,
        split: str,
        ratios: Tuple[float, float, float],
        seed: int,
    ) -> pd.DataFrame:
        if split == "all":
            return df

        users = (
            df.groupby("user_no", sort=True)
            .agg(n_clips=("id", "count"), mean_perf=("overall_performance", "mean"))
            .reset_index()
        )
        n_bins = min(5, max(1, int(users["mean_perf"].nunique())))
        users["stratum"] = (
            pd.qcut(users["mean_perf"], q=n_bins, labels=False, duplicates="drop")
            if n_bins > 1
            else 0
        )

        rng = np.random.default_rng(seed)
        ratio_map = {"train": ratios[0], "val": ratios[1], "test": ratios[2]}
        total_clips = int(users["n_clips"].sum())
        target_counts = {name: total_clips * ratio for name, ratio in ratio_map.items()}
        current_counts = {"train": 0, "val": 0, "test": 0}
        user_bucket: Dict[str, str] = {}

        for stratum_id in sorted(users["stratum"].unique()):
            subset = users[users["stratum"] == stratum_id]
            shuffled = subset.iloc[rng.permutation(len(subset))]
            for user_no, n_clips in zip(shuffled["user_no"], shuffled["n_clips"]):
                chosen_bucket = max(
                    ratio_map,
                    key=lambda name: (target_counts[name] - current_counts[name]) / max(target_counts[name], 1.0),
                )
                user_bucket[str(user_no)] = chosen_bucket
                current_counts[chosen_bucket] += int(n_clips)

        selected_users = {user for user, bucket in user_bucket.items() if bucket == split}
        return df[df["user_no"].isin(selected_users)].reset_index(drop=True)

    def _load_mp4_raw(self, file_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Возвращает 16 равномерных кадров клипа uint8 (16, 3, 224, 224) и аудио int16 PCM (L,)."""
        video_path = self.video_root / Path(file_name).name

        with av.open(str(video_path)) as container:
            raw_frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
            total_frames = len(raw_frames)
            span = (self.num_frames - 1) * self.frame_stride + 1
            if total_frames >= span:
                start = (total_frames - span) // 2
                indices = np.arange(start, start + span, self.frame_stride)
            else:
                indices = np.linspace(0, total_frames - 1, num=self.num_frames, dtype=int)
            cropped_frames = []
            for frame_idx in indices:
                img = _resize_and_center_crop(Image.fromarray(raw_frames[frame_idx]), self.frame_size)
                tensor_frame = torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(2, 0, 1)
                cropped_frames.append(tensor_frame)
            video_u8 = torch.stack(cropped_frames, dim=0)

        with av.open(str(video_path)) as container:
            if container.streams.audio:
                resampler = av.audio.resampler.AudioResampler(
                    format="fltp",
                    layout="mono",
                    rate=self.sample_rate,
                )
                chunks = [
                    resampled.to_ndarray().reshape(-1)
                    for frame in container.decode(audio=0)
                    for resampled in resampler.resample(frame)
                ]
                chunks += [resampled.to_ndarray().reshape(-1) for resampled in resampler.resample(None)]
                audio_float = (
                    torch.from_numpy(np.concatenate(chunks).astype(np.float32))
                    if chunks
                    else torch.zeros(self.sample_rate, dtype=torch.float32)
                )
            else:
                audio_float = torch.zeros(self.sample_rate, dtype=torch.float32)

        audio_float = audio_float[: self.max_audio_samples]
        peak = float(audio_float.abs().max())
        if peak > 1.0:
            audio_float = audio_float / peak
        audio_i16 = (audio_float.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
        return video_u8, audio_i16

    @staticmethod
    def _face_zoom_crop(video_01: torch.Tensor, scale: float = 0.75) -> torch.Tensor:
        """Детерминированный верхне-центральный зум на лицо для TTA на валидации и тесте."""
        _, _, height, width = video_01.shape
        crop_h = max(1, int(round(height * scale)))
        crop_w = max(1, int(round(width * scale)))
        top = int(round((height - crop_h) * 0.35))
        left = (width - crop_w) // 2
        return F.interpolate(
            video_01[:, :, top : top + crop_h, left : left + crop_w],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

    @staticmethod
    def _augment_video(video_01: torch.Tensor) -> torch.Tensor:
        """Face-Zoom аугментация на train: верхне-центральный кроп 0.65..0.90, отражение и свет."""
        _, _, height, width = video_01.shape

        scale = float(torch.empty(()).uniform_(0.8, 1.0))
        crop_h = max(1, int(round(height * scale)))
        crop_w = max(1, int(round(width * scale)))
        max_top = max(0, int((height - crop_h) * 0.7))
        top = int(torch.randint(0, max_top + 1, (1,)).item())
        left = int(torch.randint(0, width - crop_w + 1, (1,)).item())

        video_01 = F.interpolate(
            video_01[:, :, top : top + crop_h, left : left + crop_w],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        if torch.rand(()) < 0.5:
            video_01 = video_01.flip(-1)

        brightness = 1.0 + float(torch.empty(()).uniform_(-0.10, 0.10))
        contrast = 1.0 + float(torch.empty(()).uniform_(-0.10, 0.10))
        mean = video_01.mean(dim=(0, 2, 3), keepdim=True)
        video_01 = ((video_01 - mean) * contrast + mean) * brightness
        return video_01.clamp(0.0, 1.0)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", row["id"])
        cache_path: Optional[Path] = self.cache_dir / f"{safe_id}.pt" if self.cache_dir is not None else None

        if cache_path is not None and cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            video_u8, audio_i16 = cached["video_u8"], cached["audio_i16"]
        else:
            video_u8, audio_i16 = self._load_mp4_raw(row["file_name"])
            if cache_path is not None:
                tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp")
                torch.save({"video_u8": video_u8, "audio_i16": audio_i16}, tmp_path)
                tmp_path.replace(cache_path)

        # Поддержка как 5D-кеша (W, 16, 3, H, W), так и старого 4D-кеша (16, 3, H, W)
        if video_u8.ndim == 4:
            video_u8 = video_u8.unsqueeze(0)

        audio_values = audio_i16.float() / 32767.0
        text = row["clean_transcript"]
        if self.include_question and row["question"]:
            text = f"Question: {row['question']} Answer: {text}"
        targets = torch.tensor([row[col] for col in TARGET_COLS], dtype=torch.float32)

        if self.augment:
            win_idx = int(torch.randint(0, video_u8.shape[0], (1,)).item())
            video_01 = self._augment_video(video_u8[win_idx].float() / 255.0)
        else:
            video_01 = video_u8[0].float() / 255.0

        pixel_values = (video_01 - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "id": row["id"],
            "user_no": row["user_no"],
            "pixel_values": pixel_values,
            "audio_values": audio_values,
            "text": text,
            "targets": targets,
        }
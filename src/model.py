import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, DebertaV2Model, VideoMAEModel


def freeze_except_last(
    backbone: nn.Module,
    layers: nn.ModuleList,
    n_last: int,
    extra_unfreeze: Sequence[Optional[nn.Module]] = (),
) -> None:
    """Замораживает энкодер, оставляя обучаемыми последние n_last блоков и выходные LayerNorm."""
    for param in backbone.parameters():
        param.requires_grad = False

    if n_last > 0:
        for layer in layers[-n_last:]:
            for param in layer.parameters():
                param.requires_grad = True
        for module in extra_unfreeze:
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True


# Моадльности

class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        d_model: int = 768,
        unfreeze_layers: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = DebertaV2Model.from_pretrained(model_name).float()
        self.unfreeze_layers = unfreeze_layers
        self.set_backbone_trainable(unfreeze_layers > 0)
        self.proj = nn.Sequential(
            nn.Linear(self.backbone.config.hidden_size, d_model),
            nn.LayerNorm(d_model),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        extra = [getattr(self.backbone.encoder, "LayerNorm", None)]
        freeze_except_last(
            self.backbone,
            self.backbone.encoder.layer,
            self.unfreeze_layers if trainable else 0,
            extra_unfreeze=extra,
        )

    def set_head_trainable(self, trainable: bool) -> None:
        for name, param in self.named_parameters():
            if not name.startswith("backbone."):
                param.requires_grad = trainable

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.proj(hidden), attention_mask.long()


class AudioEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        d_model: int = 768,
        unfreeze_layers: int = 4,
        chunk_samples: int = 16000 * 30,
        max_samples: Optional[int] = 16000 * 60,
        num_audio_tokens: int = 32,
    ) -> None:
        super().__init__()
        self.chunk_samples = chunk_samples
        self.max_samples = max_samples
        self.num_audio_tokens = num_audio_tokens
        self.unfreeze_layers = unfreeze_layers

        self.backbone = AutoModel.from_pretrained(model_name).float()
        self.backbone.config.layerdrop = 0.0
        self.backbone.config.apply_spec_augment = False
        self.backbone.config.mask_time_prob = 0.0
        self.backbone.config.mask_feature_prob = 0.0
        self.use_backbone_attn_mask = getattr(self.backbone.config, "feat_extract_norm", "group") != "group"

        self.set_backbone_trainable(unfreeze_layers > 0)
        self.proj = nn.Sequential(
            nn.Linear(self.backbone.config.hidden_size, d_model),
            nn.LayerNorm(d_model),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        extra = [getattr(self.backbone.encoder, "layer_norm", None)]
        freeze_except_last(
            self.backbone,
            self.backbone.encoder.layers,
            self.unfreeze_layers if trainable else 0,
            extra_unfreeze=extra,
        )
        if hasattr(self.backbone, "freeze_feature_encoder"):
            self.backbone.freeze_feature_encoder()
        elif hasattr(self.backbone, "feature_extractor"):
            for p in self.backbone.feature_extractor.parameters():
                p.requires_grad = False

    def set_head_trainable(self, trainable: bool) -> None:
        for name, param in self.named_parameters():
            if not name.startswith("backbone."):
                param.requires_grad = trainable

    def _encode_chunk(
        self,
        waveform: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if waveform.shape[1] < 400:
            pad = 400 - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad))
            mask = F.pad(mask, (0, pad))

        mask_float = mask.float()
        valid_count = mask_float.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (waveform * mask_float).sum(dim=1, keepdim=True) / valid_count
        std = (((waveform - mean) * mask_float).pow(2).sum(dim=1, keepdim=True) / valid_count + 1e-7).sqrt()
        waveform_norm = ((waveform - mean) / std) * mask_float

        if self.use_backbone_attn_mask:
            hidden = self.backbone(input_values=waveform_norm, attention_mask=mask).last_hidden_state
        else:
            hidden = self.backbone(input_values=waveform_norm).last_hidden_state

        valid_samples = mask.sum(dim=1)
        safe_mask = mask.clone()
        short_rows = valid_samples < 400
        if short_rows.any():
            safe_mask[short_rows, :400] = 1

        feat_mask = self.backbone._get_feature_vector_attention_mask(hidden.shape[1], safe_mask).long()
        if short_rows.any():
            feat_mask[short_rows] = 0
            non_empty_short = short_rows & (valid_samples > 0)
            if non_empty_short.any():
                feat_mask[non_empty_short, 0] = 1

        return hidden, feat_mask

    def _masked_temporal_pool(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden.shape[1] <= self.num_audio_tokens:
            return hidden, mask

        dim = hidden.shape[-1]
        pooled_tokens: List[torch.Tensor] = []
        pooled_masks: List[torch.Tensor] = []

        for sample_hidden, valid_len in zip(hidden, mask.sum(dim=1).tolist()):
            if valid_len <= 0:
                pooled_tokens.append(hidden.new_zeros((self.num_audio_tokens, dim)))
                sample_mask = mask.new_zeros((self.num_audio_tokens,))
                sample_mask[0] = 1
            elif valid_len <= self.num_audio_tokens:
                pad_len = self.num_audio_tokens - valid_len
                valid_part = sample_hidden[:valid_len]
                pooled_tokens.append(torch.cat([valid_part, hidden.new_zeros((pad_len, dim))], dim=0))
                sample_mask = torch.cat([mask.new_ones((valid_len,)), mask.new_zeros((pad_len,))], dim=0)
            else:
                valid_transposed = sample_hidden[:valid_len].transpose(0, 1).unsqueeze(0)
                compressed = F.adaptive_avg_pool1d(valid_transposed, self.num_audio_tokens)
                pooled_tokens.append(compressed.squeeze(0).transpose(0, 1))
                sample_mask = mask.new_ones((self.num_audio_tokens,))

            pooled_masks.append(sample_mask)

        return torch.stack(pooled_tokens, dim=0), torch.stack(pooled_masks, dim=0)

    def forward(
        self,
        audio_values: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if audio_mask is None:
            audio_mask = torch.ones_like(audio_values, dtype=torch.long)

        if self.max_samples is not None and audio_values.shape[1] > self.max_samples:
            audio_values = audio_values[:, : self.max_samples]
            audio_mask = audio_mask[:, : self.max_samples]

        total_len = audio_values.shape[1]
        if total_len <= self.chunk_samples:
            hidden, feat_mask = self._encode_chunk(audio_values, audio_mask)
        else:
            hidden_parts: List[torch.Tensor] = []
            mask_parts: List[torch.Tensor] = []
            for start in range(0, total_len, self.chunk_samples):
                end = min(total_len, start + self.chunk_samples)
                chunk_hidden, chunk_mask = self._encode_chunk(
                    audio_values[:, start:end],
                    audio_mask[:, start:end],
                )
                hidden_parts.append(chunk_hidden)
                mask_parts.append(chunk_mask)
            hidden = torch.cat(hidden_parts, dim=1)
            feat_mask = torch.cat(mask_parts, dim=1)

        pooled_hidden, pooled_mask = self._masked_temporal_pool(hidden, feat_mask)
        return self.proj(pooled_hidden), pooled_mask


class VideoEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "MCG-NJU/videomae-base",
        d_model: int = 768,
        unfreeze_layers: int = 6,
        mha_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.unfreeze_layers = unfreeze_layers
        self.backbone = VideoMAEModel.from_pretrained(model_name).float()
        self.set_backbone_trainable(unfreeze_layers > 0)

        cfg = self.backbone.config
        self.t_out = cfg.num_frames // cfg.tubelet_size  # 8
        hidden_size = cfg.hidden_size                    # 768

        self.bilstm = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True, bidirectional=True)
        self.mha = nn.MultiheadAttention(hidden_size, num_heads=mha_heads, dropout=dropout, batch_first=True)
        # bias=False у depthwise Conv1d убирает стартовый шум ±0.58 из-за groups=768
        self.conv1d = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        extra = [getattr(self.backbone, "layernorm", None)]
        freeze_except_last(
            self.backbone,
            self.backbone.encoder.layer,
            self.unfreeze_layers if trainable else 0,
            extra_unfreeze=extra,
        )

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = pixel_values.shape[0]
        patches = self.backbone(pixel_values=pixel_values).last_hidden_state
        # Spatial Average Pooling (Приложение D.1.3) -> (B, 8, 768)
        f_v = patches.reshape(batch_size, self.t_out, -1, patches.shape[-1]).mean(dim=2)

        f_lstm, _ = self.bilstm(f_v)
        f_attn, _ = self.mha(f_lstm, f_lstm, f_lstm, need_weights=False)
        f_conv = self.conv1d(f_attn.transpose(1, 2)).transpose(1, 2)

        video_tokens = self.proj(f_lstm + f_attn + f_conv)
        video_mask = torch.ones(video_tokens.shape[:2], dtype=torch.long, device=video_tokens.device)
        return video_tokens, video_mask


class ModalitiesExtractor(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        unfreeze_layers: int = 4,
        video_unfreeze_layers: int = 6,
        max_audio_sec: Optional[float] = 60.0,
        num_audio_tokens: int = 32,
        text_model_name: str = "microsoft/deberta-v3-base",
        audio_model_name: str = "facebook/wav2vec2-base",
        video_model_name: str = "MCG-NJU/videomae-base",
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_fast=False)
        self.text = TextEncoder(
            model_name=text_model_name,
            d_model=d_model,
            unfreeze_layers=unfreeze_layers,
        )
        self.audio = AudioEncoder(
            model_name=audio_model_name,
            d_model=d_model,
            unfreeze_layers=unfreeze_layers,
            max_samples=int(16000 * max_audio_sec) if max_audio_sec is not None else None,
            num_audio_tokens=num_audio_tokens,
        )
        self.video = VideoEncoder(
            model_name=video_model_name,
            d_model=d_model,
            unfreeze_layers=video_unfreeze_layers,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        audio_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        text_tokens, text_mask = self.text(input_ids, attention_mask)
        audio_tokens, audio_mask = self.audio(audio_values, audio_attention_mask)
        video_tokens, video_mask = self.video(pixel_values)
        return {
            "text_tokens": text_tokens,
            "text_mask": text_mask,
            "audio_tokens": audio_tokens,
            "audio_mask": audio_mask,
            "video_tokens": video_tokens,
            "video_mask": video_mask,
        }


# Pre-Fusion

class PreFusionModule(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        num_layers: int = 3,
        num_heads: int = 8,
        dim_feedforward: int = 3072,
        dropout: float = 0.2,
        balanced_pool: bool = False,
        modality_dropout: float = 0.20,
        balance_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.balanced_pool = balanced_pool
        self.modality_dropout = modality_dropout
        self.balance_weight = balance_weight
        self.modality_embeddings = nn.Parameter(torch.randn(3, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.attn_pool = nn.Linear(d_model, 1, bias=False)
        self.mod_pool = nn.Linear(d_model, 1, bias=False) if balanced_pool else None

    def forward_video_only(
        self,
        h_v: torch.Tensor,
        m_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        e_v = self.modality_embeddings[2].view(1, 1, -1)
        h_fused = self.transformer(h_v + e_v, src_key_padding_mask=(m_v == 0))

        scores = self.attn_pool(h_fused).squeeze(-1).masked_fill(m_v == 0, -1e9)
        weights = torch.softmax(scores.float(), dim=1).to(h_fused.dtype)
        z_pre = torch.bmm(weights.unsqueeze(1), h_fused).squeeze(1)
        return z_pre, {"text": 0.0, "audio": 0.0, "video": 1.0}

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
        modality_names = ("text", "audio", "video")
        parts, masks, slices = [], [], []
        offset = 0

        for idx, name in enumerate(modality_names):
            tokens = feats[f"{name}_tokens"]
            mask = feats[f"{name}_mask"]
            parts.append(tokens + self.modality_embeddings[idx])
            masks.append(mask)
            slices.append((offset, offset + tokens.shape[1]))
            offset += tokens.shape[1]

        concat_tokens = torch.cat(parts, dim=1)
        concat_mask = torch.cat(masks, dim=1).clone()
        batch_size = concat_mask.shape[0]

        # Modality Dropout: на 30% примеров трейна маскируем 1 случайную модальность (2 всегда активны)
        full_rows = torch.ones(batch_size, dtype=torch.bool, device=concat_mask.device)
        if self.training and self.modality_dropout > 0.0:
            drop_draw = torch.rand(batch_size, device=concat_mask.device) < self.modality_dropout
            drop_mod = torch.randint(0, 3, (batch_size,), device=concat_mask.device)
            for idx, (start, end) in enumerate(slices):
                rows = drop_draw & (drop_mod == idx)
                if rows.any():
                    concat_mask[rows, start:end] = 0
            full_rows = ~drop_draw

        fused = self.transformer(concat_tokens, src_key_padding_mask=(concat_mask == 0))

        if self.balanced_pool and self.mod_pool is not None:
            mod_vecs: List[torch.Tensor] = []
            mod_alive: List[torch.Tensor] = []
            for start, end in slices:
                m_tok = fused[:, start:end]
                m_mask = concat_mask[:, start:end]
                alive = m_mask.sum(dim=1) > 0
                mod_alive.append(alive)
                s = self.attn_pool(m_tok).squeeze(-1).masked_fill(m_mask == 0, -1e9)
                w = torch.softmax(s.float(), dim=1).to(m_tok.dtype)
                mod_vecs.append(torch.bmm(w.unsqueeze(1), m_tok).squeeze(1))

            z_stack = torch.stack(mod_vecs, dim=1)       # (B, 3, d_model)
            alive_mask = torch.stack(mod_alive, dim=1)   # (B, 3)
            m_scores = self.mod_pool(z_stack).squeeze(-1).masked_fill(~alive_mask, -1e9)
            m_weights = torch.softmax(m_scores.float(), dim=1).to(z_stack.dtype)
            z_pre = torch.bmm(m_weights.unsqueeze(1), z_stack).squeeze(1)
            shares_per_sample = m_weights # (B, 3)
        else:
            scores = self.attn_pool(fused).squeeze(-1).masked_fill(concat_mask == 0, -1e9)
            weights = torch.softmax(scores.float(), dim=1).to(fused.dtype)
            z_pre = torch.bmm(weights.unsqueeze(1), fused).squeeze(1)
            shares_per_sample = torch.stack(
                [weights[:, start:end].sum(dim=1) for start, end in slices],
                dim=1,
            )

        modality_mass = {
            name: float(shares_per_sample[:, idx].mean().detach())
            for idx, name in enumerate(modality_names)
        }


        if self.training and self.balance_weight > 0.0 and full_rows.any():
            mean_shares = shares_per_sample[full_rows].mean(dim=0)
            over = F.relu(mean_shares - 0.50).pow(2).sum()
            under = F.relu(0.20 - mean_shares).pow(2).sum()
            balance_loss = self.balance_weight * (over + under)
        else:
            balance_loss = z_pre.new_zeros(())

        return z_pre, modality_mass, balance_loss


# Geometry

def cap_norm_smooth(vec: torch.Tensor, max_radius: float) -> torch.Tensor:
    norm = vec.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    scaled_norm = max_radius * torch.tanh(norm / max_radius)
    return vec * (scaled_norm / norm)


def poincare_exp0(vec: torch.Tensor, c: float = 1.0, max_radius: float = 2.0) -> torch.Tensor:
    sqrt_c = c ** 0.5
    safe_vec = cap_norm_smooth(vec, max_radius / sqrt_c)
    norm = safe_vec.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    return torch.tanh(sqrt_c * norm) * (safe_vec / (sqrt_c * norm))


def poincare_log0(point: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    sqrt_c = c ** 0.5
    norm = point.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    arg = (sqrt_c * norm).clamp(max=1.0 - 1e-5)
    return torch.atanh(arg) * (point / (sqrt_c * norm))


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    x_sq = (x * x).sum(dim=-1, keepdim=True)
    y_sq = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)

    numerator = (1.0 + 2.0 * c * xy + c * y_sq) * x + (1.0 - c * x_sq) * y
    denominator = (1.0 + 2.0 * c * xy + (c ** 2) * x_sq * y_sq).clamp(min=1e-7)
    out = numerator / denominator

    max_norm = 0.98 / (c ** 0.5)
    out_norm = out.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    return torch.where(out_norm > max_norm, out * (max_norm / out_norm), out)


def project_to_tangent_sphere(vec: torch.Tensor, pole: torch.Tensor) -> torch.Tensor:
    return vec - (vec * pole).sum(dim=-1, keepdim=True) * pole


def sphere_log(point: torch.Tensor, pole: torch.Tensor) -> torch.Tensor:
    dot = (point * pole).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(dot)
    proj = point - dot * pole
    proj_norm = proj.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    return theta * (proj / proj_norm)


def sphere_exp(vec: torch.Tensor, pole: torch.Tensor, max_angle: float = 2.5) -> torch.Tensor:
    tangent = project_to_tangent_sphere(vec, pole)
    safe_tangent = cap_norm_smooth(tangent, max_angle)
    norm = safe_tangent.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    out = torch.cos(norm) * pole + torch.sin(norm) * (safe_tangent / norm)
    return F.normalize(out, dim=-1)


class ManifoldProjection(nn.Module):
    def __init__(self, d_model: int = 768, c: float = 1.0) -> None:
        super().__init__()
        self.c = c
        self.proj_h = nn.Linear(d_model, d_model)
        self.proj_s = nn.Linear(d_model, d_model)
        self.proj_e = nn.Linear(d_model, d_model)
        self.hyp_scale = nn.Parameter(torch.tensor(2.5 / math.sqrt(d_model)))

    def forward(self, z_pre: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = self.hyp_scale.clamp(0.02, 0.30)
        x_h = poincare_exp0(self.proj_h(z_pre) * scale, self.c)
        x_s = F.normalize(self.proj_s(z_pre), dim=-1)
        x_e = self.proj_e(z_pre)
        return x_h, x_s, x_e


class TangentAttention(nn.Module):
    def __init__(self, d_model: int = 768, num_heads: int = 8, init_tau: float = 0.5, dropout: float = 0.15) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tangent_vec: torch.Tensor) -> torch.Tensor:
        batch_size, dim = tangent_vec.shape
        q, k, v = self.qkv(tangent_vec).view(batch_size, 3, self.num_heads, self.d_head).unbind(dim=1)
        tau = self.log_tau.exp().clamp(min=0.1, max=5.0)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (tau * (self.d_head ** 0.5))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(attn, v).reshape(batch_size, dim)
        return self.norm(tangent_vec + self.out_proj(attended))


class HyperbolicExpert(nn.Module):
    def __init__(self, d_model: int = 768, num_layers: int = 2, c: float = 1.0, dropout: float = 0.2) -> None:
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.attn = TangentAttention(d_model=d_model, dropout=dropout)
        self.tan_scale = nn.Parameter(torch.tensor(2.5 / math.sqrt(d_model)))

    def forward(self, x_init: torch.Tensor) -> torch.Tensor:
        x = x_init
        for linear, bias in zip(self.layers, self.biases):
            mapped_x = poincare_exp0(linear(poincare_log0(x, self.c)), self.c)
            mapped_b = poincare_exp0(bias.unsqueeze(0), self.c)
            shifted = mobius_add(mapped_x, mapped_b, self.c)
            x = poincare_exp0(self.dropout(F.gelu(poincare_log0(shifted, self.c))), self.c)

        x_out = mobius_add(x, x_init, self.c)
        attended = self.attn(poincare_log0(x_out, self.c))
        scale = self.tan_scale.clamp(0.02, 0.30)
        return poincare_exp0(attended * scale, self.c)


class SphericalExpert(nn.Module):
    def __init__(self, d_model: int = 768, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        pole = torch.zeros(1, d_model)
        pole[0, 0] = 1.0
        self.register_buffer("pole", pole)

        self.layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.attn = TangentAttention(d_model=d_model, dropout=dropout)
        self.tan_scale = nn.Parameter(torch.tensor(2.5 / math.sqrt(d_model)))

    def forward(self, x_init: torch.Tensor) -> torch.Tensor:
        v_init = sphere_log(x_init, self.pole)
        v = v_init
        for layer in self.layers:
            v = self.dropout(F.gelu(layer(v)))
            v = project_to_tangent_sphere(v, self.pole)

        x_out = sphere_exp(v + v_init, self.pole)
        attended = self.attn(sphere_log(x_out, self.pole))
        scale = self.tan_scale.clamp(0.02, 0.30)
        return sphere_exp(attended * scale, self.pole)


class EuclideanExpert(nn.Module):
    def __init__(self, d_model: int = 768, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.attn = TangentAttention(d_model=d_model, dropout=dropout)

    def forward(self, x_init: torch.Tensor) -> torch.Tensor:
        x = x_init
        for layer, norm in zip(self.layers, self.norms):
            x = self.dropout(F.relu(norm(layer(x))))
        return self.attn(x + x_init)


class AdaptiveRouter(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        temperature: float = 1.5,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, z_pre: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(z_pre) / self.temperature, dim=-1)

    @staticmethod
    def regularization_loss(
        weights: torch.Tensor,
        lambda_ent: float = 0.01,
        lambda_bal: float = 0.01
    ) -> torch.Tensor:
        kl_uniform = (weights * ((weights + 1e-8).log() + math.log(weights.shape[-1]))).sum(dim=-1).mean()
        balance = weights.mean(dim=0).var(unbiased=False)
        return lambda_ent * kl_uniform + lambda_bal * balance


class GeometricFusion(nn.Module):
    def __init__(self, d_model: int = 768, c: float = 1.0, dropout: float = 0.25) -> None:
        super().__init__()
        self.c = c
        pole = torch.zeros(1, d_model)
        pole[0, 0] = 1.0
        self.register_buffer("pole", pole)

        self.norm_e = nn.LayerNorm(d_model)
        self.scale_e = nn.Parameter(torch.tensor(1.5 / math.sqrt(d_model)))
        self.refine = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        z_h: torch.Tensor,
        z_s: torch.Tensor,
        z_e: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        v_h = poincare_log0(z_h, self.c)
        v_s = sphere_log(z_s, self.pole)
        v_e = self.norm_e(z_e) * self.scale_e.clamp(0.01, 0.20)

        z_fusion = (
            weights[:, 0:1] * v_h
            + weights[:, 1:2] * v_s
            + weights[:, 2:3] * v_e
        )
        return self.out_norm(z_fusion + self.refine(z_fusion))


# Голова предсказания

def soft_winsorize(targets: torch.Tensor, threshold: float = 1.5, scale: float = 1.5) -> torch.Tensor:
    abs_y = targets.abs()
    clipped = torch.sign(targets) * (threshold + scale * torch.tanh((abs_y - threshold) / scale))
    return torch.where(abs_y > threshold, clipped, targets)


class MultiTaskHead(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        shared_dim: int = 512,
        adapter_dim: int = 64,
        num_targets: int = 12,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shared_dim, adapter_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(adapter_dim, 1),
            )
            for _ in range(num_targets)
        ])

    def forward(self, z_refined: torch.Tensor) -> torch.Tensor:
        shared_hidden = self.shared(z_refined)
        return torch.cat([adapter(shared_hidden) for adapter in self.adapters], dim=-1)

    def adapter_reg_loss(self) -> torch.Tensor:
        return torch.stack([param.pow(2).mean() for param in self.adapters.parameters()]).sum()


class CRMFLoss(nn.Module):
    def __init__(
        self,
        huber_delta: float = 1.0,
        lambda_corr: float = 0.5,
        lambda_cov: float = 0.15,
        lambda_head: float = 1e-3,
        ema_gamma: float = 0.95,
        omega: float = 0.5,
        var_eps: float = 1e-4,
        cov_mode: str = "corr",  # "corr" (текущий) или "cov_frob" (Ур. 35 статьи)
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.lambda_corr = lambda_corr
        self.lambda_cov = lambda_cov
        self.lambda_head = lambda_head
        self.ema_gamma = ema_gamma
        self.omega = omega
        self.var_eps = var_eps
        self.cov_mode = cov_mode

        self.log_vars = nn.Parameter(torch.zeros(3))
        self.register_buffer("ema_mean", torch.zeros(3))
        self.register_buffer("ema_var", torch.full((3,), 0.05))
        self.register_buffer("initialized", torch.tensor(False))

    @staticmethod
    def covariance_alignment_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Точная формула Ур. 35: квадрат нормы Фробениуса разности ковариационных матриц."""
        if preds.shape[0] < 2:
            return preds.new_zeros(())
        p = preds - preds.mean(dim=0, keepdim=True)
        t = targets - targets.mean(dim=0, keepdim=True)
        denom = preds.shape[0] - 1
        cov_p = (p.T @ p) / denom
        cov_t = (t.T @ t) / denom
        return (cov_p - cov_t).pow(2).sum()

    @staticmethod
    def correlation_loss(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        centered_p = preds - preds.mean(dim=0, keepdim=True)
        centered_t = targets - targets.mean(dim=0, keepdim=True)
        num = (centered_p * centered_t).sum(dim=0)
        den = torch.sqrt((centered_p.pow(2).sum(dim=0) + eps) * (centered_t.pow(2).sum(dim=0) + eps))
        rho = (num / den).clamp(-1.0, 1.0)
        return 1.0 - rho.mean()

    @staticmethod
    def correlation_matrix_loss(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Выравнивает нормализованную матрицу корреляций 12x12, не раздувая дисперсию и MSE."""
        centered_p = preds - preds.mean(dim=0, keepdim=True)
        centered_t = targets - targets.mean(dim=0, keepdim=True)
        norm_p = centered_p / (centered_p.norm(dim=0, keepdim=True) + eps)
        norm_t = centered_t / (centered_t.norm(dim=0, keepdim=True) + eps)
        return (norm_p.T @ norm_p - norm_t.T @ norm_t).pow(2).mean()

    @torch.no_grad()
    def update_ema(self, task_losses: torch.Tensor) -> None:
        vals = task_losses.detach()
        if not self.initialized:
            self.ema_mean.copy_(vals)
            self.ema_var.copy_((vals.pow(2) * 0.05).clamp(min=self.var_eps))
            self.initialized.fill_(True)
        else:
            diff = vals - self.ema_mean
            self.ema_mean.mul_(self.ema_gamma).add_(vals, alpha=1.0 - self.ema_gamma)
            self.ema_var.mul_(self.ema_gamma).add_(diff.pow(2), alpha=1.0 - self.ema_gamma)

    def get_adaptive_betas(self) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.log_vars.clamp(-2.0, 2.0)

        rel_var = self.ema_var / (self.ema_mean.pow(2) + 1e-4)
        inv_var = 1.0 / (rel_var + self.var_eps)
        beta_adapt = (inv_var / inv_var.sum()).clamp(min=0.15, max=0.55)
        beta_adapt = beta_adapt / beta_adapt.sum()

        beta_learn = torch.softmax(-logits, dim=0)
        beta = self.omega * beta_learn + (1.0 - self.omega) * beta_adapt
        return beta, logits

    def forward(
        self,
        preds_live: torch.Tensor,
        targets_live: torch.Tensor,
        preds_global: Optional[torch.Tensor] = None,
        targets_global: Optional[torch.Tensor] = None,
        router_reg_loss: Optional[torch.Tensor] = None,
        head_reg_loss: Optional[torch.Tensor] = None,
        world_size: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        loss_reg = F.huber_loss(preds_live, targets_live, delta=self.huber_delta)

        stats_preds = preds_global if preds_global is not None else preds_live
        stats_targets = targets_global if targets_global is not None else targets_live
        loss_corr = self.lambda_corr * self.correlation_loss(stats_preds, stats_targets)
        if self.cov_mode == "cov_frob":
            loss_cov = self.lambda_cov * self.covariance_alignment_loss(stats_preds, stats_targets)
        else:
            loss_cov = self.lambda_cov * self.correlation_matrix_loss(stats_preds, stats_targets)

        loss_router = router_reg_loss if router_reg_loss is not None else preds_live.new_zeros(())
        loss_head = self.lambda_head * (head_reg_loss if head_reg_loss is not None else preds_live.new_zeros(()))

        beta, log_vars = self.get_adaptive_betas()
        w_reg, w_corr, w_cov = 3.0 * beta[0].detach(), 3.0 * beta[1].detach(), 3.0 * beta[2].detach()

        task_losses_raw = torch.stack([loss_reg.detach(), loss_corr.detach(), loss_cov.detach()])
        rel_losses = task_losses_raw / (self.ema_mean + 1e-4)
        beta_reg = 0.5 * self.omega * (torch.exp(-log_vars) * rel_losses + log_vars).mean()

        backward_loss = (
            w_reg * loss_reg + w_corr * loss_corr + w_cov * loss_cov
            + loss_router + loss_head + beta_reg
        )

        display_total = float((w_reg * loss_reg + w_corr * loss_corr + w_cov * loss_cov + loss_router + loss_head).detach())
        stats = {
            "loss_total": display_total,
            "loss_huber": float(loss_reg.detach()),
            "loss_corr": float(loss_corr.detach()),
            "loss_cov": float(loss_cov.detach()),
            "betas": [round(float(b), 3) for b in beta.detach().cpu()],
        }
        return backward_loss, task_losses_raw, stats

# Полная модель

class CRMF(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        unfreeze_layers: int = 6,
        video_unfreeze_layers: int = 6,
        num_audio_tokens: int = 16,
        video_model_name: str = "MCG-NJU/videomae-base",
        audio_model_name: str = "facebook/wav2vec2-base",
        balanced_pool: bool = True,
        video_only: bool = False,
    ) -> None:
        super().__init__()
        self.video_only = video_only
        self.extractor = ModalitiesExtractor(
            d_model=d_model,
            unfreeze_layers=unfreeze_layers,
            video_unfreeze_layers=video_unfreeze_layers,
            num_audio_tokens=num_audio_tokens,
            video_model_name=video_model_name,
            audio_model_name=audio_model_name
        )
        self.pre_fusion = PreFusionModule(d_model=d_model, balanced_pool=balanced_pool)
        self.manifold_proj = ManifoldProjection(d_model=d_model, c=1.0)
        self.hyp_expert = HyperbolicExpert(d_model=d_model, num_layers=2, c=1.0, dropout=0.2)
        self.sph_expert = SphericalExpert(d_model=d_model, num_layers=2, dropout=0.2)
        self.euc_expert = EuclideanExpert(d_model=d_model, num_layers=2, dropout=0.2)
        self.router = AdaptiveRouter(d_model=d_model, hidden_dim=256, dropout=0.25, temperature=1.5)
        self.geo_fusion = GeometricFusion(d_model=d_model, c=1.0, dropout=0.25)
        self.head = MultiTaskHead(in_dim=d_model, shared_dim=512, adapter_dim=64, num_targets=12, dropout=0.25)
        if self.video_only:
            for p in self.extractor.text.parameters():
                p.requires_grad = False
            for p in self.extractor.audio.parameters():
                p.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor,
        audio_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        if self.video_only:
            h_v, m_v = self.extractor.video(pixel_values)
            z_pre, modality_mass = self.pre_fusion.forward_video_only(h_v, m_v)
            mod_balance_loss = z_pre.new_zeros(())
        else:
            feats = self.extractor(
                pixel_values=pixel_values,
                audio_values=audio_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                audio_attention_mask=audio_attention_mask,
            )
            z_pre, modality_mass, mod_balance_loss = self.pre_fusion(feats)

        x_h, x_s, x_e = self.manifold_proj(z_pre)
        z_h = self.hyp_expert(x_h)
        z_s = self.sph_expert(x_s)
        z_e = self.euc_expert(x_e)

        router_weights = self.router(z_pre)
        z_refined = self.geo_fusion(z_h, z_s, z_e, router_weights)
        preds = self.head(z_refined)

        reg_loss = self.router.regularization_loss(router_weights) + mod_balance_loss
        return preds, reg_loss, router_weights, modality_mass
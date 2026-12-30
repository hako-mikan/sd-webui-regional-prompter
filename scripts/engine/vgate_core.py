# The V-Gate engine of sd-webui-vgate-regional (lib/vgate_core.py), kept as it is there so
# that the two can be compared and updated. Changes made for this extension are marked
# with [regional-prompter]. vgate.py connects it to the web-uis.
"""Unified Multi-Architecture Regional Prompter + NegPiP + V-Gate Core Engine.

Supports Regional Prompter (`Matrix`, `Mask`, `Prompt` / `Prompt-Ex`) + NegPiP (`(word:-w)` & `(word:+w)`)
with V-Gate Value-space steering across ComfyUI and Stable Diffusion WebUI Forge Neo:
  1. SDXL / Illustrious-XL / Animagine-XL / NoobAI-XL / Pony / SD1.5 (UNet `attn2`)
  2. Anima Series (`Anima-2.0B Base/Turbo/Aesthetic` 28L, `Anima-2.9B` 40L, `Anima-3.8B` 52L)
  3. Z-Image / Z-Image-Turbo / Lumina2 (6B Single-Stream S3-DiT, `[TXT | IMG]`)
  4. MOSS-Image (5B Single-Stream DiT, `[IMG | TXT | REF]`)
  5. MiniMax-H3 & MiniMax-H3-Image (`MiniMaxH3Model` / `MiniMaxH3ImageModel`, `[TXT | COND/REF | AUDIO | VIDEO]`)
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Multi-Architecture Detection & Tokenizer / Chat-Template Resolution
# =============================================================================
ZIMAGE_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
MOSS_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def detect_model_arch(diffusion_model: Optional[nn.Module]) -> str:
    """Auto-detect model family from ComfyUI or Forge Neo diffusion_model instance.
    Returns one of: 'minimax_h3', 'anima', 'unet', 'zimage', 'moss_image', 'unknown'.
    """
    if diffusion_model is None:
        return "unknown"
    cls_name = type(diffusion_model).__name__.lower()
    if "minimaxh3" in cls_name or (
        hasattr(diffusion_model, "video_patch_proj")
        and hasattr(diffusion_model, "condition_proj")
        and hasattr(diffusion_model, "blocks")
    ):
        return "minimax_h3"
    if "mossimage" in cls_name or (hasattr(diffusion_model, "video_embedder") and hasattr(diffusion_model, "text_embedder") and hasattr(diffusion_model, "layers")):
        return "moss_image"
    if "nextdit" in cls_name or "lumina" in cls_name or (hasattr(diffusion_model, "cap_embedder") and hasattr(diffusion_model, "x_embedder") and hasattr(diffusion_model, "layers")):
        return "zimage"
    if hasattr(diffusion_model, "blocks") and len(getattr(diffusion_model, "blocks", [])) > 0:
        b0 = diffusion_model.blocks[0]
        if hasattr(b0, "cross_attn") and (hasattr(b0.cross_attn, "attn_op") or hasattr(b0.cross_attn, "torch_attention_op")):
            return "anima"
    if hasattr(diffusion_model, "input_blocks") and hasattr(diffusion_model, "middle_block") and hasattr(diffusion_model, "output_blocks"):
        return "unet"
    return "unknown"


def get_qwen_hidden_dim(qwen_model: Optional[nn.Module]) -> Optional[int]:
    """Inspect hidden dimension of Qwen3 / Qwen3.5 encoder (1024=0.6B, 2560=4B, 4096=9B)."""
    if qwen_model is None:
        return None
    inner = getattr(qwen_model, "transformer", qwen_model)
    cfg = getattr(inner, "config", None)
    if cfg is not None and hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    emb = getattr(getattr(inner, "model", inner), "embed_tokens", None)
    if emb is not None and hasattr(emb, "weight"):
        return int(emb.weight.shape[-1])
    return None


def resolve_clip_components(clip_or_sd_model, arch: str = "auto") -> dict:
    """Extract architecture-appropriate `(text_tokenizer, chat_template, qwen_model, qwen_tokenizer)`
    from ComfyUI `CLIP`, Forge Neo `sd_model`, or Diffusers `pipe`."""
    # Unwrap Forge Neo `sd_model.forge_objects.clip` or ComfyUI `clip`
    fo = getattr(clip_or_sd_model, "forge_objects", None)
    clip = fo.clip if (fo is not None and getattr(fo, "clip", None) is not None) else clip_or_sd_model
    csm = getattr(clip, "cond_stage_model", None)
    tok = getattr(clip, "tokenizer", None)

    # Helper to search attribute list
    def _pick(obj, names):
        if obj is None:
            return None
        for n in names:
            v = getattr(obj, n, None)
            if v is not None:
                return v
        return None

    # Diffusers pipeline fallback
    if tok is None and hasattr(clip_or_sd_model, "tokenizer"):
        pipe = getattr(clip_or_sd_model, "pipe", clip_or_sd_model)
        t5 = getattr(pipe, "t5_tokenizer", None) or getattr(pipe, "tokenizer_2", None)
        qt = getattr(pipe, "tokenizer", None)
        qm = getattr(pipe, "text_encoder", None)
        if arch == "anima" or t5 is not None:
            return {"arch": "anima", "text_tok": t5 or qt, "chat_template": "{}", "qwen_model": qm, "qwen_tok": qt}
        return {"arch": arch, "text_tok": qt, "chat_template": ZIMAGE_TEMPLATE if arch == "zimage" else "{}", "qwen_model": qm, "qwen_tok": qt}

    # 0. MiniMax-H3 / MiniMax-H3-Image (`qwen3vl_32b`, `qwen38_27b`, `qwen35_9b`, raw prompt without chat template!)
    mm_eng = getattr(clip_or_sd_model, "text_processing_engine_minimax", None)
    mm_t = getattr(mm_eng, "tokenizer", None) or _pick(tok, ("qwen3vl_32b", "qwen38_27b"))
    if arch == "minimax_h3" or (arch == "auto" and mm_t is not None):
        qm = _pick(csm, ("qwen3vl_32b", "qwen38_27b", "qwen35_9b", "qwen3_4b"))
        qt = mm_t or _pick(tok, ("qwen35_9b", "qwen3_4b")) or tok
        return {"arch": "minimax_h3", "text_tok": qt, "chat_template": "{}", "qwen_model": qm, "qwen_tok": qt}

    # 1. Anima (2.0B / 2.9B / 3.8B): cross-attention is ALWAYS indexed by `t5xxl`!
    t5_t = _pick(tok, ("t5xxl",))
    if arch == "anima" or (arch == "auto" and t5_t is not None):
        qm = _pick(csm, ("qwen3_06b", "qwen3_4b", "qwen35_4b", "qwen3"))
        qt = _pick(tok, ("qwen3_06b", "qwen3_4b", "qwen35_4b", "qwen3"))
        return {"arch": "anima", "text_tok": t5_t or qt, "chat_template": "{}", "qwen_model": qm, "qwen_tok": qt}

    # 2. MOSS-Image (`qwen35_9b`)
    moss_t = _pick(tok, ("qwen35_9b", "qwen35_4b"))
    if arch == "moss_image" or (arch == "auto" and moss_t is not None):
        qm = _pick(csm, ("qwen35_9b", "qwen35_4b"))
        return {"arch": "moss_image", "text_tok": moss_t or tok, "chat_template": MOSS_TEMPLATE, "qwen_model": qm, "qwen_tok": moss_t or tok}

    # 3. Z-Image / Lumina2 (`qwen3_4b`, `qwen3`, `gemma2_2b`, `gemma3_4b`)
    z_t = _pick(tok, ("qwen3_4b", "qwen3", "gemma2_2b", "gemma3_4b"))
    if arch == "zimage" or (arch == "auto" and z_t is not None):
        qm = _pick(csm, ("qwen3_4b", "qwen3", "gemma2_2b", "gemma3_4b"))
        tmpl = getattr(tok, "llama_template", None) or ZIMAGE_TEMPLATE
        return {"arch": "zimage", "text_tok": z_t or tok, "chat_template": tmpl, "qwen_model": qm, "qwen_tok": z_t or tok}

    # 4. SDXL / Illustrious / NoobAI / Pony / SD1.5 (`clip_l`, `clip_g`)
    xl_t = _pick(tok, ("clip_l", "clip_g"))
    if arch == "unet" or xl_t is not None:
        return {"arch": "unet", "text_tok": xl_t or tok, "chat_template": "{}", "qwen_model": None, "qwen_tok": None}

    return {"arch": arch, "text_tok": tok, "chat_template": "{}", "qwen_model": None, "qwen_tok": None}


def infer_spatial_grid_from_seq_len(seq_len: int, latent_h: int, latent_w: int) -> tuple[int, int]:
    """Infer exact `(h_tok, w_tok)` for ANY UNet downsampling level (SDXL / SD1.5) or DiT grid
    given `S_q = h_tok * w_tok` and latent spatial dimensions `(latent_h, latent_w)`."""
    if seq_len <= 0:
        return 1, 1
    aspect = float(latent_h) / max(float(latent_w), 1.0)
    approx_h = max(1, int(round(math.sqrt(seq_len * aspect))))
    # Find exact divisor of seq_len closest to approx_h
    best_h, best_err = 1, 1e9
    for cand in range(max(1, approx_h - 64), min(seq_len, approx_h + 64) + 1):
        if seq_len % cand == 0:
            err = abs(cand / (seq_len / cand) - aspect)
            if err < best_err:
                best_err = err
                best_h = cand
    if best_err < 1e8:
        return best_h, seq_len // best_h
    # Fallback square
    s = max(1, int(round(math.sqrt(seq_len))))
    return s, max(1, seq_len // s)


# =============================================================================
# 3. Flexible Mask Builders (Grids, Ratios, RGB Color Masks, Voronoi Softening)
# =============================================================================
RGB_PALETTE = {
    "red":     (1.0, 0.0, 0.0),
    "blue":    (0.0, 0.0, 1.0),
    "green":   (0.0, 1.0, 0.0),
    "yellow":  (1.0, 1.0, 0.0),
    "cyan":    (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
}


def normalize_mask_tensor(mask: torch.Tensor) -> torch.Tensor:
    """Ensure mask has shape [1, H, W] float32 in [0, 1]."""
    m = mask.detach().float()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 3:
        m = m[:1]
    elif m.ndim == 4:
        m = m[:1, 0] if m.shape[1] == 1 else m[:1, :, :, 0]
    else:
        raise ValueError(f"Unsupported mask rank {m.ndim}")
    return m.clamp(0.0, 1.0).contiguous()


def parse_ratios(ratio_str: str) -> list[float]:
    parts = [p.strip() for p in re.split(r"[,;:/\s]+", ratio_str.strip()) if p.strip()]
    vals = [max(float(p), 1e-3) for p in parts] if parts else [1.0, 1.0]
    s = sum(vals)
    return [v / s for v in vals]


def _parse_ratio_row_spec(spec: str) -> tuple[float, list[float]]:
    """Parse one row/col spec like `'1,2,1'` or `'2:1,1'` (optional outer weight prefix)."""
    s = spec.strip()
    outer_w = 1.0
    if ":" in s:
        head, tail = s.split(":", 1)
        try:
            outer_w = max(float(head.strip()), 1e-3)
            s = tail
        except ValueError:
            pass
    inner = parse_ratios(s)
    return outer_w, inner


def make_grid_masks(
    layout: str = "columns",
    ratios: str = "1,1",
    height: int = 64,
    width: int = 64,
) -> list[torch.Tensor]:
    """Build K flexible region masks [1, H, W] from layout preset + ratios.
    Supported layouts: 'columns' / 'Horizontal', 'rows' / 'Vertical', 'grid_2x2', 'diag_lr'.
    ALSO supports full Hako-Mikan `sd-webui-regional-prompter` 2D semicolon matrix syntax:
      - Horizontal (default): `'1,1;1,2,1'` -> Row 0 has 2 cols (1:1), Row 1 has 3 cols (1:2:1)
      - Optional row weight prefix: `'1:1,1;2:1,2,1'` -> Row 0 height 1/3, Row 1 height 2/3
      - Vertical: `';'` splits outer columns (L->R), `','` splits inner rows (T->B)
    """
    lay = (layout or "columns").strip().lower()
    masks: list[torch.Tensor] = []

    # Full 2D Regional Prompter semicolon matrix syntax (`1,1;1,2,1` / `1;1,1` / `1:1;2:1,1`)
    if ";" in (ratios or ""):
        parts = [p.strip() for p in ratios.split(";") if p.strip()]
        if len(parts) >= 2:
            parsed = [_parse_ratio_row_spec(p) for p in parts]
            outer_ws = [ow for ow, _ in parsed]
            outer_sum = sum(outer_ws) + 1e-9
            outer_fracs = [ow / outer_sum for ow in outer_ws]
            vertical_outer = lay in ("rows", "vertical")
            if not vertical_outer:
                # Horizontal mode (standard): outer = rows (top->bottom), inner = cols (left->right)
                y_acc = 0.0
                for ri, (rf, (_, cfracs)) in enumerate(zip(outer_fracs, parsed)):
                    y0 = int(round(y_acc * height))
                    y_acc += rf
                    y1 = height if ri == len(outer_fracs) - 1 else max(y0 + 1, int(round(y_acc * height)))
                    x_acc = 0.0
                    for ci, cf in enumerate(cfracs):
                        x0 = int(round(x_acc * width))
                        x_acc += cf
                        x1 = width if ci == len(cfracs) - 1 else max(x0 + 1, int(round(x_acc * width)))
                        m = torch.zeros((1, height, width), dtype=torch.float32)
                        m[:, y0:y1, x0:x1] = 1.0
                        masks.append(m)
            else:
                # Vertical mode: outer = columns (left->right), inner = rows (top->bottom)
                x_acc = 0.0
                for ci, (cf, (_, rfracs)) in enumerate(zip(outer_fracs, parsed)):
                    x0 = int(round(x_acc * width))
                    x_acc += cf
                    x1 = width if ci == len(outer_fracs) - 1 else max(x0 + 1, int(round(x_acc * width)))
                    y_acc = 0.0
                    for ri, rf in enumerate(rfracs):
                        y0 = int(round(y_acc * height))
                        y_acc += rf
                        y1 = height if ri == len(rfracs) - 1 else max(y0 + 1, int(round(y_acc * height)))
                        m = torch.zeros((1, height, width), dtype=torch.float32)
                        m[:, y0:y1, x0:x1] = 1.0
                        masks.append(m)
            return masks

    if lay == "grid_2x2":
        hh, ww = height // 2, width // 2
        for y0, y1 in ((0, hh), (hh, height)):
            for x0, x1 in ((0, ww), (ww, width)):
                m = torch.zeros((1, height, width), dtype=torch.float32)
                m[:, y0:y1, x0:x1] = 1.0
                masks.append(m)
        return masks
    if lay == "diag_lr":
        yy = torch.linspace(0, 1, height).unsqueeze(1).expand(height, width)
        xx = torch.linspace(0, 1, width).unsqueeze(0).expand(height, width)
        m1 = ((xx + yy) <= 1.0).float().unsqueeze(0)
        return [m1, 1.0 - m1]

    fracs = parse_ratios(ratios)
    if lay in ("rows", "vertical"):
        cur = 0
        acc = 0.0
        for i, f in enumerate(fracs):
            acc += f
            nxt = height if i == len(fracs) - 1 else int(round(acc * height))
            m = torch.zeros((1, height, width), dtype=torch.float32)
            m[:, cur:max(nxt, cur + 1), :] = 1.0
            masks.append(m)
            cur = max(nxt, cur + 1)
    else:  # columns / horizontal
        cur = 0
        acc = 0.0
        for i, f in enumerate(fracs):
            acc += f
            nxt = width if i == len(fracs) - 1 else int(round(acc * width))
            m = torch.zeros((1, height, width), dtype=torch.float32)
            m[:, :, cur:max(nxt, cur + 1)] = 1.0
            masks.append(m)
            cur = max(nxt, cur + 1)
    return masks


def extract_masks_from_color_image(
    image: torch.Tensor | np.ndarray,
    colors: Sequence[str] = ("red", "blue", "green", "yellow"),
    threshold: float = 0.35,
    min_area_frac: float = 0.005,
) -> list[tuple[str, torch.Tensor]]:
    """Extract binary region masks [1, H, W] from a solid-color mask image on white background
    (exact format of `Anima-LLLite-Regional-Controlnet` & classic Regional Prompter masks)."""
    if torch.is_tensor(image):
        arr = image.detach().float().cpu().numpy()
        if arr.ndim == 4:
            arr = arr[0]
        if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr[:3], (1, 2, 0))
    else:
        arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    rgb = arr[:, :, :3]
    is_white = (rgb[:, :, 0] > 0.85) & (rgb[:, :, 1] > 0.85) & (rgb[:, :, 2] > 0.85)
    is_black = (rgb[:, :, 0] < 0.12) & (rgb[:, :, 1] < 0.12) & (rgb[:, :, 2] < 0.12)
    fg = ~(is_white | is_black)

    found: list[tuple[str, torch.Tensor]] = []
    for cname in colors:
        c = cname.strip().lower()
        if c not in RGB_PALETTE:
            continue
        target = np.array(RGB_PALETTE[c], dtype=np.float32).reshape(1, 1, 3)
        dist = np.linalg.norm(rgb - target, axis=-1)
        m = (fg & (dist < threshold)).astype(np.float32)
        if m.mean() >= min_area_frac:
            found.append((c, torch.from_numpy(m).unsqueeze(0)))
    return found


def build_spatial_blend_fields(
    masks: list[torch.Tensor],
    h_tok: int,
    w_tok: int,
    bg_mode: str = "voronoi_soft",
    feather: int = 2,
    tau: float = 0.08,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build smooth spatial membership maps M_regions [K, 1, 1, S_q, 1] and optional M_bg [1, 1, S_q, 1]."""
    S_q = h_tok * w_tok
    K = len(masks)
    if bg_mode == "auto_lr" and K == 2:
        u = torch.linspace(0.0, 1.0, w_tok, device=device, dtype=torch.float32)
        ml = torch.sigmoid((0.5 - u) / max(tau, 1e-3)).unsqueeze(0).expand(h_tok, w_tok).reshape(1, 1, S_q, 1)
        mr = 1.0 - ml
        return torch.stack([ml, mr], dim=0).to(dtype), None

    resized = []
    for m in masks:
        mt = normalize_mask_tensor(m).unsqueeze(1).to(device=device, dtype=torch.float32)
        mr = F.interpolate(mt, size=(h_tok, w_tok), mode="bilinear", align_corners=False)
        resized.append(mr.squeeze(0).squeeze(0))

    if bg_mode == "voronoi_soft":
        yy = torch.linspace(0.0, 1.0, h_tok, device=device)
        xx = torch.linspace(0.0, 1.0, w_tok, device=device)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        pts = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        neg_dists = []
        temp = max(tau, 0.04)
        for mr in resized:
            pos_idx = (mr.reshape(-1) > 0.25).nonzero(as_tuple=True)[0]
            if pos_idx.numel() == 0:
                neg_dists.append(torch.full((S_q,), -1e4, device=device))
            else:
                src = pts[pos_idx]
                d = torch.cdist(pts, src).min(dim=1).values
                neg_dists.append(-d / temp)
        logits = torch.stack(neg_dists, dim=0)
        probs = F.softmax(logits, dim=0).reshape(K, 1, 1, S_q, 1).to(dtype)
        return probs, None

    k_sz = max(1, int(feather) * 2 + 1)
    fields = []
    for mr in resized:
        f = mr.unsqueeze(0).unsqueeze(0)
        if k_sz > 1:
            f = F.avg_pool2d(f, kernel_size=k_sz, stride=1, padding=k_sz // 2)
        fields.append(f.reshape(S_q))
    stack = torch.stack(fields, dim=0)
    tot = stack.sum(dim=0, keepdim=True)
    over = tot > 1.0
    stack = torch.where(over, stack / tot.clamp(min=1e-6), stack)
    bg = (1.0 - stack.sum(dim=0)).clamp(0.0, 1.0).reshape(1, 1, S_q, 1).to(dtype)
    return stack.reshape(K, 1, 1, S_q, 1).to(dtype), (bg if bg.max().item() > 1e-4 else None)


# =============================================================================
# 4. WebUI Regional Prompter + NegPiP Parser & Universal Tokenizer Span Mapper
# =============================================================================
@dataclass
class ParsedRegionalNegPiP:
    """Full parsed result of WebUI `sd-webui-regional-prompter` + `sd-webui-negpip` prompt."""
    clean_prompt: str
    base_prompt: str
    common_prompt: str
    region_prompts: list[str]
    grid_rows: list[list[int]]                        # 2D row->region-indices layout (or 1 row for 1D)
    inferred_layout: str                              # 'columns' | 'rows' | 'grid_2d'
    inferred_ratios: str                              # e.g. '1,1' or '1;1,1'
    global_weights: list[tuple[str, float]]           # NegPiP / emphasis pairs in base/common/solo
    region_local_weights: list[list[tuple[str, float]]]  # per-region local NegPiP / emphasis pairs
    used_rp_syntax: bool = False
    used_negpip_syntax: bool = False
    rp_target_chunks: dict[int, tuple[str, str]] = field(default_factory=dict)  # region_idx -> (modifiers, target_noun)


# Matches unescaped innermost `(phrase:signed_float)` while preserving Danbooru `\(tag\)`!
_NEGPIP_RE = re.compile(r"(?<!\\)\(([^()\\]*(?:\\.[^()\\]*)*):([+-]?\d+(?:\.\d+)?)\)")

# Trap-safe Natural-Language Negation patterns (e.g. `no shoes`, `no moon`, `without pink`, `free of text`)
_NL_NEG_TRAP_RE = re.compile(
    r"\b(?:"
    r"not\s+only|not\s+just|never\s+without|not\s+without|not\s+lacking|not\s+excluding|"
    r"do\s+not\s+(?:leave\s+out|avoid|omit|remove|erase|drop|skip)|don't\s+(?:forget|overlook|miss|omit|skip)|"
    r"never\s+(?:skip|forget|hide|remove|omit|drop)|cannot\s+miss|impossible\s+to\s+overlook|"
    r"no\s+(?:less\s+than|shortage\s+of|absence\s+of|doubt\b)|nothing\s+(?:beats|replaces)|far\s+from\s+devoid"
    r")\b",
    re.IGNORECASE,
)

_NL_NEG_CLAUSE_RE = re.compile(
    r"(?<![\w-])"
    r"(?P<cue>"
    r"completely[ \t]+devoid[ \t]+of|devoid[ \t]+of|stripped[ \t]+of(?:[ \t]+any)?|cleared[ \t]+of|"
    r"free[ \t]+from(?:[ \t]+any)?|free[ \t]+of(?:[ \t]+any)?|barren[ \t]+of|empty[ \t]+of(?:[ \t]+any)?|absent[ \t]+any|"
    r"without(?:[ \t]+any|[ \t]+an?|[ \t]+the)?|with[ \t]+no|lacking(?:[ \t]+any|[ \t]+an?|[ \t]+the)?|"
    r"excluding(?:[ \t]+any|[ \t]+an?|[ \t]+the)?|leave[ \t]+out(?:[ \t]+any|[ \t]+the)?|omit(?:[ \t]+any|[ \t]+the)?|"
    r"remove(?:[ \t]+any|[ \t]+the)?|avoid(?:[ \t]+including)?(?:[ \t]+any|[ \t]+an?)?|minus(?:[ \t]+the)?|"
    r"zero|no"
    r")[ \t]+"
    r"(?P<target>(?!ADDBASE\b|ADDB\b|ADDCOMM\b|ADDCOL\b|ADDC\b|ADDROW\b|ADDR\b|BREAK\b)[a-zA-Z][a-zA-Z0-9_-]*(?:[ \t]+(?!ADDBASE\b|ADDB\b|ADDCOMM\b|ADDCOL\b|ADDC\b|ADDROW\b|ADDR\b|BREAK\b)[a-zA-Z][a-zA-Z0-9_-]*){0,3}?)"
    r"(?=[ \t]*(?:$|[,.;:!?\r\n)|<]|\b(?:ADDBASE|ADDB|ADDCOMM|ADDCOL|ADDC|ADDROW|ADDR|BREAK|and|or|but|while|with|in|on|at|under|near|beside|behind|featuring|wearing|holding|standing|sitting|present|visible)\b))",
    re.IGNORECASE,
)

_NL_NEG_STOP_TARGETS = {
    "one", "body", "nobody", "nothing", "doubt", "wonder", "way", "matter", "longer",
    "more", "less", "other", "problem", "need", "idea", "shortage", "absence",
    # Prevent Danbooru intimate modesty tags (e.g. `no bra`, `no panties`) from exploding into -3.0x NSFW V-repulsion
    "bra", "bras", "panties", "underwear", "clothes", "clothing", "garments",
}
_ZERO_STOP_TARGETS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "gravity", "hour", "dawn", "dark", "day", "point", "sum", "tolerance",
}
_IMPLICIT_NEG_WORD_RE = re.compile(
    r"\b(?:"
    r"barefoot|bare-footed|hatless|shoeless|glassesless|spectacleless|maskless|weaponless|"
    r"wingless|hornless|tailless|capeless|coatless|gloveless|sockless|beardless|hairless|"
    r"cloudless|starless|moonless|sunless|treeless|leafless|windowless|doorless|textless"
    r")\b",
    re.IGNORECASE,
)


def has_implicit_morphological_negation(text: str) -> bool:
    """Return True only when `text` contains standalone implicit lexical negations (e.g. `barefoot`, `hatless`)
    that benefit from the Qwen `AutoNegVGate` micro-gate, avoiding false positives on affirmative tag lists
    or fashion cut adjectives (`sleeveless`, `strapless`)."""
    return bool(text and _IMPLICIT_NEG_WORD_RE.search(text))


def extract_natural_language_negation_spans(text: str) -> list[tuple[tuple[int, int], tuple[int, int], str]]:
    """Trap-safe natural-language negation detector for `CFG = 1.0` & weak/distilled encoders.
    Detects clauses like `no shoes`, `no moon`, `without pink`, `free of vocals`, `devoid of people`,
    while rejecting double-negation & affirmative trap idioms (`not only X`, `never without X`, `no doubt`, `zero two`).
    Returns list of `((cue_start, cue_end), (target_start, target_end), target_text)`."""
    if not text:
        return []
    trap_intervals = [(m.start(), m.end() + 24) for m in _NL_NEG_TRAP_RE.finditer(text)]
    results: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    for m in _NL_NEG_CLAUSE_RE.finditer(text):
        cs, ce = m.span("cue")
        ts, te = m.span("target")
        if any(cs >= a - 6 and cs <= b for a, b in trap_intervals):
            continue
        # Guard against preceding "not " / "never " right before cue (e.g. "not free of X")
        pre = text[max(0, cs - 10):cs].lower()
        if re.search(r"\b(?:not|never)\s+$", pre):
            continue
        cue_low = m.group("cue").strip().lower()
        tgt = m.group("target").strip()
        first_w = tgt.split()[0].lower() if tgt else ""
        if not tgt or first_w in _NL_NEG_STOP_TARGETS:
            continue
        if cue_low == "zero" and first_w in _ZERO_STOP_TARGETS:
            continue
        # Strip leading determiners inside target if any slipped past cue
        m_det = re.match(r"^(?:a|an|the|any)\s+", tgt, flags=re.IGNORECASE)
        if m_det:
            ts += m_det.end()
            tgt = tgt[m_det.end():].strip()
            first_w = tgt.split()[0].lower() if tgt else ""
            if not tgt or first_w in _NL_NEG_STOP_TARGETS:
                continue
        if tgt and ts < te:
            results.append(((cs, ce), (ts, te), tgt))
    return results


def rewrite_natural_language_negations_to_negpip(
    text: str,
    w_neg: float = -3.5,
) -> tuple[str, list[str]]:
    """Rewrite trap-safe natural-language negation clauses (`no shoes`, `without pink`, `no black`,
    `free of glasses`) into explicit NegPiP inline expressions `(shoes:-3.50)` BEFORE encoding.

    Why cue-stripping is critical for 32B causal LLMs (`Qwen3-VL-32B` in `MiniMax-H3`) AND weak encoders:
      - Leaving `"no "` in front of `"hat"` on a 32B causal LLM causes the encoder to partially or fully
        invert $h_{\\text{hat}} \\approx -v_{\\text{hat}}$, so applying $w < 0$ double-negates it ($+v_{\\text{hat}}$),
        while on co-occurrence priors (`gothic lolita dress, no black`) `"no black"` still leaks $+v_{\\text{black}}$.
      - Stripping the negation cue so the encoder always sees affirmative `"hat"` / `"black"` ($+v_X$)
        and applying $w_{\\text{neg}} < 0$ in Value space eliminates BOTH 32B double-negation AND pink-elephant bleed!
      - Skips any span already inside explicit `(...:w)` parentheses and preserves trap phrases 100% untouched.
    """
    if not text:
        return text, []
    spans = extract_natural_language_negation_spans(text)
    if not spans:
        return text, []
    weighted_ranges = [m.span() for m in _NEGPIP_RE.finditer(text)]
    kept: list[tuple[int, int, str]] = []
    for (cs, _ce), (_ts, te), tgt in spans:
        if any(cs >= a and te <= b for a, b in weighted_ranges):
            continue
        kept.append((cs, te, tgt))
    if not kept:
        return text, []
    out = text
    phrases = [tgt for _, _, tgt in kept]
    w_val = float(w_neg)
    for span_s, span_e, tgt in reversed(kept):
        out = out[:span_s] + f"({tgt}:{w_val:.2f})" + out[span_e:]
    return out, phrases


def map_natural_language_negations_to_tokens(
    tokenizer,
    clean_prompt: str,
    w_neg: float = -2.5,
    chat_template: str = "{}",
    max_length: int = 512,
    neutralize_cue: bool = True,
) -> tuple[dict[int, float], list[str]]:
    """Map natural-language negations (`no shoes`, `without pink`, etc.) in `clean_prompt` onto
    token weight overrides `{token_idx: weight}`:
      - negated target tokens (`shoes`, `pink`) -> `w_neg` (active V repulsion!)
      - negation cue tokens (`no`, `without`) -> `0.0` (neutralized to `mu_shared` so cue isn't inverted!)
    Returns `(token_weight_map, detected_target_phrases)`."""
    spans = extract_natural_language_negation_spans(clean_prompt)
    if not spans:
        return {}, []
    templated = chat_template.format(clean_prompt) if "{}" in chat_template else clean_prompt
    prefix_chars = templated.find(clean_prompt) if "{}" in chat_template else 0
    if prefix_chars < 0:
        prefix_chars = 0
    tok_res = _tokenize_with_offsets(tokenizer, templated, max_length=max_length)
    out_w: dict[int, float] = {}
    phrases: list[str] = []
    if tok_res is not None:
        _ids, offs = tok_res
        for (cs, ce), (ts, te), tgt in spans:
            t_idxs = char_spans_to_token_indices(offs, [(prefix_chars + ts, prefix_chars + te)])
            c_idxs = char_spans_to_token_indices(offs, [(prefix_chars + cs, prefix_chars + ce)])
            t_set = set(t_idxs)
            if t_idxs:
                phrases.append(tgt)
                for ti in t_idxs:
                    out_w[ti] = float(w_neg)
                if neutralize_cue:
                    for ci in c_idxs:
                        if ci not in t_set and ci not in out_w:
                            out_w[ci] = 0.0
    else:
        t_phrases = [tgt for _, _, tgt in spans]
        r_idxs, _, _ = map_phrases_to_token_indices(tokenizer, clean_prompt, t_phrases, chat_template=chat_template, max_length=max_length)
        for tgt, idxs in zip(t_phrases, r_idxs):
            if idxs:
                phrases.append(tgt)
                for ti in idxs:
                    out_w[ti] = float(w_neg)
    return out_w, phrases


_PURE_NATIVE_STYLE_EMPH_RE = re.compile(
    r"^(?:\s*(?:masterpiece|best\s+quality|amazing\s+quality|great\s+quality|high\s+quality|high\s+score|great\s+score|"
    r"very\s+aesthetic|aesthetic|absurdres|highres|newest|recent|safe|general|sfw|anime|anime\s+style|anime\s+illustration|"
    r"illustration|2d|cel\s+shading|manga|official\s+art|score_\d+\w*|source_\w+|rating_\w+)\s*,?\s*)+$",
    re.IGNORECASE,
)


# [regional-prompter] A weighted phrase used to be looked up again in the finished prompt,
# where the first match won: "a field of red flowers, (red flowers:-0.6)" turned the
# flowers of the field around instead of the ones in the parentheses. It now remembers
# which of the matches it is. That is counted from the end of its section, because the
# number of people may be put in front of it later.
class WeightedPhrase(str):
    later = 0  # how many more times the phrase is found after this place


def _phrase_places(text: str, phrase: str, start: int = 0, end: Optional[int] = None) -> list[int]:
    end = len(text) if end is None else end
    places, at = [], text.find(phrase, start, end)
    while at >= 0:
        places.append(at)
        at = text.find(phrase, at + 1, end)
    return places


def _weighted_phrase(phrase: str, later: int) -> WeightedPhrase:
    placed = WeightedPhrase(phrase)
    placed.later = later
    return placed


def _place_of(text: str, phrase: str, start: int, end: int) -> int:
    places = _phrase_places(text, phrase.strip().lower(), start, end)
    return places[max(0, len(places) - 1 - getattr(phrase, "later", 0))] if places else -1


_MARK_FIRST, _MARK_END = 0xE000, "\uf8ff"  # private use, no prompt has them
_MARKS_RE = re.compile("[\ue000-\uf8ff]")


def extract_negpip_inline_weights(
    text: str,
    enable_negpip: bool = True,
    include_positive: bool = True,
    negpip_scale: float = 1.0,
    preserve_native_style_emphasis: bool = False,
) -> tuple[str, list[tuple[str, float]]]:
    """Parse `sd-webui-negpip` `(concept:-1.5)` and optional `(concept:1.8)` syntax cleanly.
    Preserves escaped parentheses `\\(` `\\)` (e.g. `hatsune miku \\(vocaloid\\)`).
    When `preserve_native_style_emphasis=True` (SDXL / Anima), leaves positive `(masterpiece:1.2)` / `(anime:1.3)`
    intact for the native pre-adapter text encoder so style conditioning is never weakened.
    Returns `(cleaned_text, [(concept_phrase, effective_v_weight), ...])`."""
    if not enable_negpip or "(" not in text or ":" not in text:
        return text, []
    found: list[tuple[str, float]] = []
    if _MARKS_RE.search(text):
        text = _MARKS_RE.sub("", text)

    def _placed(phrase: str, w: float, marked: str) -> str:
        found.append((phrase, w))
        return f"{chr(_MARK_FIRST + len(found) - 1)}{marked}{_MARK_END}"

    def _repl(m: re.Match) -> str:
        marked = m.group(1).strip()
        phrase = re.sub(r"\s{2,}", " ", _MARKS_RE.sub("", marked)).strip()
        try:
            w = float(m.group(2))
        except ValueError:
            return m.group(0)
        if not phrase:
            return m.group(0)
        if w < 0.0:
            return _placed(phrase, w * float(negpip_scale), marked)
        if w == 0.0:
            return _placed(phrase, 0.0, marked)
        if include_positive and abs(w - 1.0) > 1e-4:
            if preserve_native_style_emphasis and _PURE_NATIVE_STYLE_EMPH_RE.match(phrase):
                return m.group(0)
            return _placed(phrase, w, marked)
        return m.group(0)

    cur = text
    for _ in range(4):
        nxt = _NEGPIP_RE.sub(_repl, cur)
        if nxt == cur:
            break
        cur = nxt
    cur = re.sub(r"\s{2,}", " ", cur).strip()
    clean, places = "", {}
    for ch in cur:
        if not _MARKS_RE.match(ch):
            clean += ch
        elif ch != _MARK_END:
            places[ord(ch) - _MARK_FIRST] = len(clean)
    low = clean.lower()
    return clean, [(_weighted_phrase(phrase, len(_phrase_places(low, phrase.lower(), places[i] + 1))), w)
                   for i, (phrase, w) in enumerate(found)]


def _build_inferred_ratio_from_grid(grid_rows: list[list[int]], user_ratios: str, divide_mode: str) -> tuple[str, str]:
    """Combine user `divide_ratio` with explicit `ADDROW`/`ADDCOL` grid structure seamlessly."""
    dm = (divide_mode or "Horizontal").strip().lower()
    is_vert = dm in ("vertical", "rows")
    if len(grid_rows) == 1:
        n_cells = len(grid_rows[0])
        lay = "rows" if is_vert else "columns"
        if user_ratios and ";" not in user_ratios and len(parse_ratios(user_ratios)) == n_cells:
            return lay, user_ratios
        return lay, ",".join(["1"] * max(n_cells, 1))
    # Multi-row 2D grid (e.g. row0=[0], row1=[1,2] -> '1;1,1')
    # If user explicitly supplied a matching semicolon ratio, honor it!
    if user_ratios and ";" in user_ratios:
        u_rows = [p.strip() for p in user_ratios.split(";") if p.strip()]
        if len(u_rows) == len(grid_rows):
            ok = all(len(_parse_ratio_row_spec(ur)[1]) == len(gr) for ur, gr in zip(u_rows, grid_rows))
            if ok:
                return ("rows" if is_vert else "columns"), user_ratios
    auto_r = ";".join(",".join(["1"] * len(r)) for r in grid_rows)
    return ("rows" if is_vert else "columns"), auto_r


_OVERVIEW_CLOTHING_CHECK_RE = re.compile(
    r"\b(?:shirts?|t-shirts?|blouses?|skirts?|dress|dresses|sundress|uniforms?|clothes|clothing|outfits?|costumes?|"
    r"jackets?|coats?|sweaters?|cardigans?|hoodies?|blazers?|vests?|aprons?|pants|trousers|shorts|jeans|"
    r"kimonos?|yukatas?|hakamas?|suits?|armors?|capes?|cloaks?|robes?|tunics?|gowns?)\b",
    re.IGNORECASE,
)


def ensure_multi_subject_count_header(
    prompt: str,
    region_chunks: Optional[Sequence[str]] = None,
) -> str:
    """When a single-encoded prompt repeats `1girl` (or `1boy`) across 2+ character clauses/regions
    (classic WebUI Regional Prompter style: `1girl, red hair ... ADDCOL 1girl, blue hair ...` or
    `1girl, red hair ..., 1girl, blue hair ...`) without an overall `2girls`/`3girls` tag,
    prepend the aggregate subject count (`2girls, ` / `3girls, `) so single-pass encoders (Anima Qwen3,
    SDXL, Z-Image) allocate 2+ distinct bodies instead of 1 split-hair character.
    Never prepends `2girls` when `solo` is present or when `1girl` was merely repeated between a
    colorless/garmentless overview `BREAK` header (`1girl, riding on a giant dragon`) and 1 detail chunk!"""
    if not prompt or _CUTOFF_MULTI_ENTITY_RE.search(prompt) or re.search(r"\bsolo\b", prompt, re.IGNORECASE):
        return prompt
    if region_chunks and len(region_chunks) >= 2:
        active_chunks = list(region_chunks)
        if len(active_chunks) >= 3:
            c0 = active_chunks[0]
            if not (_CUTOFF_COLOR_RE.search(c0) or _CUTOFF_HAIR_ANCHOR_RE.search(c0) or _OVERVIEW_CLOTHING_CHECK_RE.search(c0)):
                active_chunks = active_chunks[1:]
        n_1g = sum(1 for ch in active_chunks if re.search(r"\b1girl\b", ch, re.IGNORECASE))
        n_1b = sum(1 for ch in active_chunks if re.search(r"\b1boy\b", ch, re.IGNORECASE))
    else:
        n_1g = len(re.findall(r"\b1girl\b", prompt, re.IGNORECASE))
        n_1b = len(re.findall(r"\b1boy\b", prompt, re.IGNORECASE))
    if n_1g >= 2 and n_1b == 0:
        return f"{n_1g}girls, {prompt}"
    if n_1b >= 2 and n_1g == 0:
        return f"{n_1b}boys, {prompt}"
    if n_1g >= 1 and n_1b >= 1 and (n_1g + n_1b) >= 2:
        g_tag = f"{n_1g}girl" + ("s" if n_1g > 1 else "")
        b_tag = f"{n_1b}boy" + ("s" if n_1b > 1 else "")
        return f"multiple_girls, {g_tag}, {b_tag}, {prompt}" if n_1g >= 2 else f"{g_tag}, {b_tag}, {prompt}"
    return prompt


_PROSE_WRAP_TAIL_RE = re.compile(
    r"\b(?:a|an|the|of|in|on|at|to|for|with|from|by|into|onto|under|over|"
    r"wearing|holding|carrying|playing|standing|sitting|and|or)$",
    re.IGNORECASE,
)
_RP_KEYWORD_START_RE = re.compile(r"^(?:ADDBASE|ADDB|ADDCOMM|ADDCOL|ADDC|ADDROW|ADDR|BREAK)\b|^\|\|")
_RP_KEYWORD_END_RE = re.compile(r"\b(?:ADDBASE|ADDB|ADDCOMM|ADDCOL|ADDC|ADDROW|ADDR|BREAK)$|\|\|$")


def normalize_prompt_newlines(text: str) -> str:
    """Normalize multiline prompts (`\\r\\n` / `\\n`) cleanly across ALL V-Gate modes (`Auto-Cutoff`,
    `Regional Prompter`, `Auto-Spatial`, `Color Mask`, `NegPiP`, `Auto-Negation`):
      - Single-line prompts without `\\n`/`\\r` are returned 100% untouched byte-for-byte.
      - Newline-separated tag/attribute/character lines without trailing commas (e.g.
        `1girl, solo\\nneon green hair\\npure white gothic dress`) are joined with `', '` so clause
        splitters AND text encoders (`Qwen3`, `T5XXL`, `CLIP`) treat each line as a distinct clause!
      - Existing trailing commas (`,\\n`), parentheses (`(\\nred hair:1.3\\n)`), RP keywords on their own
        lines (`ADDCOMM\\n...\\nADDCOL\\n...`), and prose line wraps (`holding a\\npurple lantern`) join cleanly!
    """
    if not text or ("\n" not in text and "\r" not in text):
        return text
    lines = [ln.strip(" \t") for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return non_empty[0]

    acc = non_empty[0]
    for nxt in non_empty[1:]:
        if acc[-1] in "([{" or nxt[0] in ")]}:":
            acc = acc + nxt
        elif _RP_KEYWORD_START_RE.search(nxt):
            acc = acc.rstrip(" ,、，;") + " " + nxt
        elif _RP_KEYWORD_END_RE.search(acc):
            acc = acc + " " + nxt.lstrip(" ,、，;")
        elif acc[-1] in ",、，;|" or nxt[0] in ",、，;|":
            if acc[-1] in ",、，;" and nxt[0] in ",、，;":
                acc = acc + " " + nxt.lstrip(" ,、，;")
            else:
                acc = acc + " " + nxt
        elif _PROSE_WRAP_TAIL_RE.search(acc):
            acc = acc + " " + nxt
        else:
            acc = acc + ", " + nxt
    return acc


def parse_regional_prompter_and_negpip(
    prompt: str,
    divide_mode: str = "Horizontal",
    divide_ratio: str = "1,1",
    use_base: bool = False,
    use_common: bool = False,
    enable_negpip: bool = True,
    negpip_pos_v: bool = True,
    negpip_scale: float = 1.0,
    preserve_native_style_emphasis: bool = False,
    auto_multi_subject_header: bool = False,
    normalize_newlines: bool = True,
) -> ParsedRegionalNegPiP:
    """Full Hako-Mikan `sd-webui-regional-prompter` + `sd-webui-negpip` parser:
      - Regional keywords: `ADDBASE`/`ADDB`, `ADDCOMM`, `ADDCOL`/`ADDC`, `ADDROW`/`ADDR`, `BREAK`, `||`
      - 2D nested grids: `ADDROW` + `ADDCOL` mixed OR `BREAK` + semicolon `divide_ratio` (`1,1;1,2,1`)
      - NegPiP inline weights: `(word:-1.5)` (negative) & `(word:1.8)` (positive), both GLOBAL
        (inside ADDBASE/ADDCOMM or solo prompt) AND LOCAL (inside individual regions!).
      - Multiline normalization (`normalize_newlines=True`): seamlessly handles newline-separated prompts!
    """
    raw = normalize_prompt_newlines(prompt or "") if normalize_newlines else (prompt or "")
    has_addbase = bool(re.search(r"\b(?:ADDBASE|ADDB)\b", raw))
    has_addcomm = bool(re.search(r"\bADDCOMM\b", raw))
    has_addcol = bool(re.search(r"\b(?:ADDCOL|ADDC)\b", raw))
    has_addrow = bool(re.search(r"\b(?:ADDROW|ADDR)\b", raw))
    has_break = bool(re.search(r"\bBREAK\b", raw))
    has_pipe = "||" in raw
    has_rp = has_addbase or has_addcomm or has_addcol or has_addrow or has_break or has_pipe

    dm_low = (divide_mode or "Horizontal").strip().lower()
    is_vert = dm_low in ("vertical", "rows")

    # Solo prompt (no regional syntax) -> still parse NegPiP inline weights!
    if not has_rp:
        clean_solo, g_weights = extract_negpip_inline_weights(
            raw, enable_negpip, negpip_pos_v, negpip_scale,
            preserve_native_style_emphasis=preserve_native_style_emphasis,
        )
        if auto_multi_subject_header:
            clean_solo = ensure_multi_subject_count_header(clean_solo)
        return ParsedRegionalNegPiP(
            clean_prompt=clean_solo, base_prompt="", common_prompt="",
            region_prompts=[], grid_rows=[], inferred_layout="rows" if is_vert else "columns",
            inferred_ratios=divide_ratio or "1,1",
            global_weights=g_weights, region_local_weights=[],
            used_rp_syntax=False, used_negpip_syntax=bool(g_weights),
        )

    # 1. Extract optional ADDBASE and ADDCOMM sections (100% compatible with ALL Regional Prompter conventions:
    #    - Prefix tags:   `ADDCOMM common ADDCOL r1 ADDCOL r2` & `ADDBASE base ADDCOMM common ADDCOL r1 ADDCOL r2`
    #    - Header+Prefix: `base/header ADDCOMM common ADDCOL r1 ADDCOL r2`
    #    - Delimiter:     `common ADDCOMM r1 ADDCOL r2` & `base ADDBASE common ADDCOMM r1 ADDCOL r2`
    #    - Trailing tags: `r1 ADDCOL r2 ADDCOMM common`)
    base_raw = ""
    common_raw = ""
    body = raw
    expected_1d_cells = len(parse_ratios(divide_ratio)) if (divide_ratio and ";" not in divide_ratio) else 0
    expected_total_cells = (
        sum(len(_parse_ratio_row_spec(p.strip())[1]) for p in divide_ratio.split(";") if p.strip())
        if (divide_ratio and ";" in divide_ratio)
        else expected_1d_cells
    )

    if has_addbase or has_addcomm:
        def _append_hdr(cur: str, piece: str) -> str:
            p = (piece or "").strip(" ,;")
            if not p:
                return cur
            return f"{cur}, {p}".strip(" ,;") if cur else p

        tok_parts = re.split(r"(\b(?:ADDBASE|ADDB|ADDCOMM|ADDCOL|ADDC|ADDROW|ADDR|BREAK)\b|\|\|)", body)
        seg_stream: list[tuple[str, str]] = [("START", tok_parts[0].strip())]
        for ki in range(1, len(tok_parts), 2):
            kw_u = tok_parts[ki].strip().upper()
            if kw_u == "ADDB":
                kw_u = "ADDBASE"
            elif kw_u == "ADDC":
                kw_u = "ADDCOL"
            elif kw_u == "ADDR":
                kw_u = "ADDROW"
            seg_t = tok_parts[ki + 1].strip() if (ki + 1) < len(tok_parts) else ""
            seg_stream.append((kw_u, seg_t))

        # 1a. Peel any trailing/mid-stream ADDCOMM / ADDBASE that appear AFTER region delimiters (`ADDCOL`/`ADDROW`/`BREAK`/`||`)
        seen_reg_delim = False
        front_stream: list[tuple[str, str]] = []
        for kw_u, seg_t in seg_stream:
            if kw_u in ("ADDCOL", "ADDROW", "BREAK", "||"):
                seen_reg_delim = True
                front_stream.append((kw_u, seg_t))
            elif seen_reg_delim and kw_u in ("ADDCOMM", "ADDBASE"):
                if kw_u == "ADDBASE":
                    base_raw = _append_hdr(base_raw, seg_t)
                else:
                    common_raw = _append_hdr(common_raw, seg_t)
            else:
                front_stream.append((kw_u, seg_t))

        # 1b. Resolve leading ADDCOMM / ADDBASE before the first region delimiter
        first_reg_pos = next(
            (idx for idx, (kw_u, _) in enumerate(front_stream) if kw_u in ("ADDCOL", "ADDROW", "BREAK", "||")),
            len(front_stream),
        )
        hdr_stream = front_stream[:first_reg_pos]
        reg_tail = front_stream[first_reg_pos:]
        n_reg_after = sum(1 for _, st in reg_tail if st.strip(" ,;"))

        if len(hdr_stream) >= 2:
            s0_text = hdr_stream[0][1].strip(" ,;")
            last_hdr_kw, last_hdr_text = hdr_stream[-1][0], hdr_stream[-1][1].strip(" ,;")
            last_has_single_subj = bool(re.search(r"\b(?:1girl|1boy|1other)\b", last_hdr_text, re.IGNORECASE))
            last_has_char_attr = bool(
                _CUTOFF_COLOR_RE.search(last_hdr_text)
                or _CUTOFF_HAIR_ANCHOR_RE.search(last_hdr_text)
                or _OVERVIEW_CLOTHING_CHECK_RE.search(last_hdr_text)
            )
            # Determine if `hdr_stream` used Prefix style (`[header] ADDCOMM <common> ADDCOL <r1> ADDCOL <r2>`)
            # vs Postfix-Delimiter style (`<common> ADDCOMM <r1> ADDCOL <r2>`):
            is_prefix_style = False
            if not s0_text:
                is_prefix_style = True
            elif n_reg_after >= 2 and not last_has_single_subj:
                if not last_has_char_attr or (expected_total_cells >= 2 and n_reg_after == expected_total_cells):
                    is_prefix_style = True

            if is_prefix_style:
                if s0_text:
                    # e.g. `2girls, standing side by side ADDCOMM sunlit park ADDCOL ... ADDCOL ...`
                    if last_hdr_kw == "ADDCOMM" and not any(k == "ADDBASE" for k, _ in hdr_stream[1:]):
                        base_raw = _append_hdr(base_raw, s0_text)
                    else:
                        common_raw = _append_hdr(common_raw, s0_text)
                for kw_u, seg_t in hdr_stream[1:]:
                    if kw_u == "ADDBASE":
                        base_raw = _append_hdr(base_raw, seg_t)
                    else:
                        common_raw = _append_hdr(common_raw, seg_t)
                rem_tokens = reg_tail
            else:
                # Postfix-Delimiter style: each `seg_{j-1}` BEFORE `hdr_stream[j]` is peeled, and `last_hdr_text` is Region 0!
                for j in range(1, len(hdr_stream)):
                    kw_u = hdr_stream[j][0]
                    prev_t = hdr_stream[j - 1][1]
                    if kw_u == "ADDBASE":
                        base_raw = _append_hdr(base_raw, prev_t)
                    else:
                        common_raw = _append_hdr(common_raw, prev_t)
                rem_tokens = [("START", last_hdr_text)] + reg_tail

            # Reconstruct `body` cleanly from remaining region tokens
            body_pieces: list[str] = []
            for idx_t, (kw_u, seg_t) in enumerate(rem_tokens):
                st_clean = seg_t.strip()
                if idx_t == 0:
                    if st_clean:
                        body_pieces.append(st_clean)
                else:
                    if body_pieces or kw_u in ("ADDROW",):
                        body_pieces.append(f"{kw_u} {st_clean}".strip())
                    elif st_clean:
                        body_pieces.append(st_clean)
            body = " ".join(body_pieces).strip()
            has_addcol = bool(re.search(r"\b(?:ADDCOL|ADDC)\b", body))
            has_addrow = bool(re.search(r"\b(?:ADDROW|ADDR)\b", body))

    # 2. Split body into 2D grid of region cells (honoring `use_base` / `use_common` & smart header detection across ALL splitters!)
    def _maybe_peel_common_header(cells: list[str], expected_n: int) -> list[str]:
        nonlocal base_raw, common_raw
        if not base_raw and use_base and len(cells) >= 2:
            base_raw = cells.pop(0)
        if not common_raw and use_common and len(cells) >= 2:
            common_raw = cells.pop(0)
        # Smart auto-common header when user writes `masterpiece, best quality, 2girls, scene ADDCOL 1girl... ADDCOL 1girl...`
        # without explicit `ADDCOMM` and without checking `Use Common Prompt`:
        if not use_base and not use_common and len(cells) >= 3:
            c0 = cells[0].lower()
            has_single_subj = bool(re.search(r"\b(?:1girl|1boy|1other)\b", c0))
            has_multi_subj = bool(re.search(
                r"\b(?:[2-6]\s*(?:girls|boys|characters|people|women|men)|multiple\s+(?:girls|boys)|two\s+(?:girls|boys|women|men|characters)|three\s+(?:girls|boys|women|men|characters))\b",
                c0,
            ))
            has_quality_hdr = any(k in c0 for k in ("masterpiece", "best quality", "amazing quality", "very aesthetic", "high score", "score_9", "score_8", "score_7"))
            has_entity_attrs = bool(
                _CUTOFF_COLOR_RE.search(c0)
                or _CUTOFF_HAIR_ANCHOR_RE.search(c0)
                or _OVERVIEW_CLOTHING_CHECK_RE.search(c0)
            )
            rest_have_subj = all(bool(re.search(r"\b(?:1girl|1boy|girl|boy|woman|man)\b", r.lower())) for r in cells[1:])
            if not has_single_subj and not has_entity_attrs and (
                has_multi_subj
                or (has_quality_hdr and (rest_have_subj or (expected_n >= 2 and len(cells) == expected_n + 1)))
                or (rest_have_subj and expected_n >= 2 and len(cells) == expected_n + 1)
            ):
                peeled = cells.pop(0).strip(" ,;")
                common_raw = f"{common_raw}, {peeled}".strip(" ,;") if common_raw else peeled
        return cells
    grid_cells_raw: list[list[str]] = []
    if has_addrow and has_addcol:
        # True 2D nested Regional Prompter layout (`ADDROW` = outer rows, `ADDCOL` = inner cols)
        raw_rows = [r for r in re.split(r"\b(?:ADDROW|ADDR)\b", body) if r.strip(" ,;")]
        if raw_rows:
            first_cols = [c.strip(" ,;") for c in re.split(r"\b(?:ADDCOL|ADDC|BREAK)\b|\|\|", raw_rows[0]) if c.strip(" ,;")]
            if not base_raw and use_base and len(first_cols) >= 2:
                base_raw = first_cols.pop(0)
            if not common_raw and use_common and len(first_cols) >= 2:
                common_raw = first_cols.pop(0)
            if first_cols:
                grid_cells_raw.append(first_cols)
            for row_str in raw_rows[1:]:
                cols = [c.strip(" ,;") for c in re.split(r"\b(?:ADDCOL|ADDC|BREAK)\b|\|\|", row_str) if c.strip(" ,;")]
                if cols:
                    grid_cells_raw.append(cols)
        eff_divide_mode = "Horizontal"  # outer = rows, inner = cols!
    elif has_addrow and not has_addcol:
        # Pure vertical row split
        rows_list = [r.strip(" ,;") for r in re.split(r"\b(?:ADDROW|ADDR|BREAK)\b|\|\|", body) if r.strip(" ,;")]
        rows_list = _maybe_peel_common_header(rows_list, expected_1d_cells)
        grid_cells_raw = [rows_list] if rows_list else []
        eff_divide_mode = "Vertical"
    elif has_addcol and not has_addrow:
        # Pure horizontal column split
        cols_list = [c.strip(" ,;") for c in re.split(r"\b(?:ADDCOL|ADDC|BREAK)\b|\|\|", body) if c.strip(" ,;")]
        cols_list = _maybe_peel_common_header(cols_list, expected_1d_cells)
        grid_cells_raw = [cols_list] if cols_list else []
        eff_divide_mode = "Horizontal"
    else:
        # BREAK or || split -> obey `use_base` / `use_common` + `divide_ratio` (including 2D `;` ratios!)
        chunks = [c.strip(" ,;") for c in re.split(r"\bBREAK\b|\|\|", body) if c.strip(" ,;")]
        exp_total = (
            sum(len(_parse_ratio_row_spec(p.strip())[1]) for p in divide_ratio.split(";") if p.strip())
            if (divide_ratio and ";" in divide_ratio)
            else expected_1d_cells
        )
        chunks = _maybe_peel_common_header(chunks, exp_total)

        # Map chunks onto 2D `;` divide_ratio if present
        if ";" in (divide_ratio or ""):
            row_specs = [p.strip() for p in divide_ratio.split(";") if p.strip()]
            idx = 0
            for rs in row_specs:
                n_c = len(_parse_ratio_row_spec(rs)[1])
                row_slice = chunks[idx:idx + n_c]
                if row_slice:
                    grid_cells_raw.append(row_slice)
                idx += n_c
            if idx < len(chunks):
                grid_cells_raw.append(chunks[idx:])
        else:
            grid_cells_raw = [chunks] if chunks else []
        eff_divide_mode = divide_mode

    # Flatten 2D cells into ordered region list + grid_rows index map
    flat_raw_regions: list[str] = []
    grid_rows: list[list[int]] = []
    for row_cells in grid_cells_raw:
        r_indices = []
        for c in row_cells:
            r_indices.append(len(flat_raw_regions))
            flat_raw_regions.append(c)
        if r_indices:
            grid_rows.append(r_indices)

    # 3. Extract NegPiP inline weights cleanly from base, common, and each region!
    base_clean, bw = extract_negpip_inline_weights(
        base_raw, enable_negpip, negpip_pos_v, negpip_scale,
        preserve_native_style_emphasis=preserve_native_style_emphasis,
    )
    comm_clean, cw = extract_negpip_inline_weights(
        common_raw, enable_negpip, negpip_pos_v, negpip_scale,
        preserve_native_style_emphasis=preserve_native_style_emphasis,
    )
    # [regional-prompter] the common prompt comes after the base prompt
    global_weights = [(_weighted_phrase(ph, ph.later + len(_phrase_places(comm_clean.lower(), ph.lower()))), w)
                      if isinstance(ph, WeightedPhrase) else (ph, w) for ph, w in bw] + cw

    reg_cleans: list[str] = []
    reg_local_ws: list[list[tuple[str, float]]] = []
    for rr in flat_raw_regions:
        rc, rw = extract_negpip_inline_weights(
            rr, enable_negpip, negpip_pos_v, negpip_scale,
            preserve_native_style_emphasis=preserve_native_style_emphasis,
        )
        reg_cleans.append(rc)
        reg_local_ws.append(rw)

    # 3b. Classic Hako-Mikan RP `Prompt` / `Prompt-Ex` `<modifiers>, <target_word>` syntactic fusion (`prompt_ja.md`):
    #     In single-pass encoders (Qwen3 / T5XXL / SDXL CLIP), leaving a comma between `<modifiers>` and `<target_word>`
    #     (`"neon green, hair"` or `"bright yellow, shoulder bag"`) prevents adjective->noun binding when `<target_word>`
    #     already appeared uncolored in the Base Prompt! Fusing `"neon green, hair"` -> `"neon green hair"` binds the
    #     modifier syntactically while `rp_target_chunks` records the exact `(modifiers, target_noun)` pair for V-Gate!
    rp_target_chunks: dict[int, tuple[str, str]] = {}
    in_place_bound_ris: set[int] = set()
    if not has_addcol and not has_addrow and reg_cleans:
        is_prompt_dm = "prompt" in (divide_mode or "").lower()
        base_is_explicit = bool(base_clean)
        base_holder_str = base_clean if base_is_explicit else (reg_cleans[0] if len(reg_cleans) >= 2 else "")
        base_ctx_parts = [p for p in [base_clean, comm_clean, (reg_cleans[0] if (len(reg_cleans) >= 2 and not base_is_explicit) else "")] if p.strip()]
        base_ctx_str = ", ".join(base_ctx_parts)
        base_segs = [s.strip() for s in re.split(r"[,、，]+", base_holder_str) if s.strip()] if base_holder_str else []
        bound_base_seg_idxs: set[int] = set()
        _RP_EARLIER_NOUN_BLOCK_RE = re.compile(
            r"\b(?:1girl|1boy|1other|2girls|3girls|4girls|solo|girls?|boys?|woman|man|"
            r"cat|dog|owl|bird|dragon|wolf|fox|rabbit|bunny|horse|fur|scales|feathers|wings|"
            r"hat|witch\s+hat|bag|shoulder\s+bag|handbag|backpack|belt|umbrella|parasol|glasses|sunglasses|"
            r"ribbons?|bows?|crown|tiara|lantern|sword|katana|staff|wand|collar|choker|scarf|desk|table|chair)\b",
            re.IGNORECASE,
        )
        for ri in range(len(reg_cleans)):
            if ri == 0 and not (base_clean or comm_clean):
                continue
            c_parts = [p.strip() for p in re.split(r"[,、，]+", reg_cleans[ri]) if p.strip()]
            if len(c_parts) < 2:
                continue
            last_clean = c_parts[-1].strip(" .!?")
            n_w_last = len(last_clean.split())
            if not last_clean or not (1 <= n_w_last <= 3):
                continue
            if _GLOBAL_STYLE_META_CLAUSE_RE.match(last_clean) or re.fullmatch(
                r"(?:1girl|1boy|1other|2girls|3girls|4girls|solo)", last_clean, re.IGNORECASE
            ):
                continue
            if _CUTOFF_COLOR_RE.search(last_clean):
                continue
            earlier_clean = [ep.strip(" .!?") for ep in c_parts[:-1] if ep.strip(" .!?")]
            if not earlier_clean:
                continue
            earlier_has_entity = any(
                bool(_RP_EARLIER_NOUN_BLOCK_RE.search(ep))
                or bool(_CUTOFF_HAIR_ANCHOR_RE.search(ep))
                or bool(_OVERVIEW_CLOTHING_CHECK_RE.search(ep))
                for ep in earlier_clean
            )
            if earlier_has_entity:
                continue
            pat_l = (r"\b" + re.escape(last_clean) + r"\b") if all(ord(ch) < 128 for ch in last_clean) else re.escape(last_clean)
            in_base_ctx = bool(base_ctx_str and re.search(pat_l, base_ctx_str, re.IGNORECASE))
            earlier_has_col = any(bool(_CUTOFF_COLOR_RE.search(ep)) for ep in earlier_clean)
            if in_base_ctx or (is_prompt_dm and earlier_has_col):
                mod_joined = " ".join(earlier_clean) if all(len(ep.split()) <= 3 for ep in earlier_clean) else (
                    ", ".join(earlier_clean[:-1]) + (", " if len(earlier_clean) > 1 else "") + earlier_clean[-1]
                )
                fused_phrase = f"{mod_joined} {last_clean}".strip()
                reg_cleans[ri] = fused_phrase
                rp_target_chunks[ri] = (mod_joined, last_clean)
                # Bind in-place inside uncolored base segment (e.g. `holding umbrella` -> `holding glowing purple umbrella`)
                # so single-pass encoders have zero duplicate uncolored nouns competing with the colored target!
                for bsi, bseg in enumerate(base_segs):
                    if bsi in bound_base_seg_idxs:
                        continue
                    if not _CUTOFF_COLOR_RE.search(bseg) and re.search(pat_l, bseg, re.IGNORECASE):
                        base_segs[bsi] = re.sub(pat_l, fused_phrase, bseg, count=1, flags=re.IGNORECASE)
                        bound_base_seg_idxs.add(bsi)
                        in_place_bound_ris.add(ri)
                        break

        if bound_base_seg_idxs:
            rebuilt_base = ", ".join(base_segs)
            if base_is_explicit:
                base_clean = rebuilt_base
            elif reg_cleans:
                reg_cleans[0] = rebuilt_base

    active_reg_for_join = [rc for ri_j, rc in enumerate(reg_cleans) if ri_j not in in_place_bound_ris]
    all_clean_pieces = [p for p in ([base_clean, comm_clean] + active_reg_for_join) if p.strip()]
    clean_prompt = ", ".join(all_clean_pieces) if all_clean_pieces else raw
    if auto_multi_subject_header:
        clean_prompt = ensure_multi_subject_count_header(clean_prompt, region_chunks=reg_cleans)
    inf_layout, inf_ratios = _build_inferred_ratio_from_grid(grid_rows, divide_ratio, eff_divide_mode)
    any_negpip = bool(global_weights or any(reg_local_ws))

    return ParsedRegionalNegPiP(
        clean_prompt=clean_prompt,
        base_prompt=base_clean,
        common_prompt=comm_clean,
        region_prompts=reg_cleans,
        grid_rows=grid_rows,
        inferred_layout=inf_layout,
        inferred_ratios=inf_ratios,
        global_weights=global_weights,
        region_local_weights=reg_local_ws,
        used_rp_syntax=len(reg_cleans) >= 2 or bool(rp_target_chunks),
        used_negpip_syntax=any_negpip,
        rp_target_chunks=rp_target_chunks,
    )


def _resolve_prompt_token_bounds(
    ids: Sequence[int],
    offs: Sequence[tuple[int, int]],
    prefix_chars: int,
    prompt_len: int,
    arch: str,
    tok_obj: Any = None,
) -> tuple[int, int, set[int]]:
    """Compute `(valid_start, valid_len, non_content_indices)` across all architectures:
      - Excludes chat-template prefixes (`<|im_start|>user\\n`) AND suffixes (`<|im_end|>\\n<|im_start|>assistant\\n...`)
      - Excludes `[BOS]` / `[EOS]` (`<|endoftext|>`, `</s>`, `<pad>`) across single- and multi-chunk sequences
      - Marks all punctuation-only / whitespace-only tokens (e.g. `','`) in `non_content_indices` so `mu_shared`
        NEVER collapses onto comma/EOS attention-sink tokens!
    """
    n_tot = len(ids)
    if n_tot == 0:
        return 0, 0, set()

    prompt_end_char = prefix_chars + max(prompt_len, 0)
    vstart = 0
    for j, (ts, te) in enumerate(offs):
        if te > ts and ts >= prefix_chars:
            vstart = j
            break

    vend = n_tot
    if prefix_chars > 0 or prompt_end_char < max((te for _, te in offs), default=0):
        last_in_prompt = -1
        for j, (ts, te) in enumerate(offs):
            if te > ts and ts < prompt_end_char and te > prefix_chars:
                last_in_prompt = j
        if last_in_prompt >= vstart:
            vend = last_in_prompt + 1

    hf_tok = getattr(tok_obj, "tokenizer", tok_obj) if tok_obj is not None else None
    special_ids: set[int] = set(getattr(hf_tok, "all_special_ids", []) or [])
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(hf_tok, attr, None)
        if isinstance(val, int):
            special_ids.add(val)
    for attr in ("start_token", "end_token", "pad_token"):
        val = getattr(tok_obj, attr, None)
        if isinstance(val, int):
            special_ids.add(val)
    if arch == "anima":
        special_ids.update({0, 1})  # T5 <pad>=0, </s>=1
    elif arch == "unet":
        special_ids.update({49406, 49407})  # CLIP <|startoftext|>, <|endoftext|>

    # Trim trailing special/EOS tokens from `vend`
    while vend > vstart + 1 and (ids[vend - 1] in special_ids or offs[vend - 1] == (0, 0)):
        vend -= 1
    if arch == "unet":
        vstart = max(vstart, 1)
        vend = max(vend, min(n_tot, 2))

    non_content: set[int] = set()
    for j, tid in enumerate(ids):
        ts, te = offs[j]
        if j < vstart or j >= vend or tid in special_ids or te <= ts:
            non_content.add(j)
            continue
        if tok_obj is not None:
            piece = _decode_single_token(tok_obj, int(tid)).replace("</w>", "").replace("▁", " ").strip()
            if not piece or not any(ch.isalnum() for ch in piece):
                non_content.add(j)
    return vstart, vend, non_content


def _align_subtokens_to_segment(hf_tok, sub_ids: Sequence[int], text: str, seg_start: int, seg_end: int) -> list[tuple[int, int]]:
    """Map `sub_ids` tokenized from `text[seg_start:seg_end]` onto exact character spans in `text`."""
    if not sub_ids:
        return []
    seg = text[seg_start:seg_end]
    if getattr(hf_tok, "is_fast", False):
        try:
            enc = hf_tok(seg, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc["input_ids"]) == len(sub_ids):
                return [(seg_start + int(a), seg_start + int(b)) for a, b in enc["offset_mapping"]]
        except Exception:
            pass
    offs: list[tuple[int, int]] = []
    cur = 0
    low_seg = seg.lower()
    for tid in sub_ids:
        piece = hf_tok.decode([int(tid)], skip_special_tokens=False).replace("</w>", "").replace("▁", " ").strip()
        if not piece:
            offs.append((seg_start + cur, seg_start + cur))
            continue
        pos = seg.find(piece, cur)
        if pos < 0:
            pos = low_seg.find(piece.lower(), cur)
        if pos < 0:
            pos = seg.find(piece)
        if pos < 0:
            pos = low_seg.find(piece.lower())
        if pos >= 0:
            offs.append((seg_start + pos, seg_start + pos + len(piece)))
            cur = pos + len(piece)
        else:
            offs.append((seg_start + cur, min(seg_end, seg_start + cur + 1)))
    return offs


def _locate_attention_segments_in_prompt(prompt: str, parsed_segs: Sequence[tuple[str, float]]) -> list[tuple[str, float, list[tuple[int, int]]]]:
    """Map WebUI `parse_prompt_attention` / `SDTokenizer.token_weights` segments back to exact
    original character indices inside `prompt` (skipping stripped `(`, `)`, `[`, `]`, `:weight`)."""
    out: list[tuple[str, float, list[tuple[int, int]]]] = []
    p_idx = 0
    n_p = len(prompt)
    weight_tail_re = re.compile(r"^:\s*[+-]?[.\d]+\s*\)")

    for seg_text, seg_w in parsed_segs:
        if seg_text == "BREAK" and seg_w == -1:
            m_b = re.search(r"\bBREAK\b", prompt[p_idx:])
            if m_b:
                p_idx += m_b.end()
            out.append((seg_text, seg_w, []))
            continue
        char_map: list[tuple[int, int]] = []
        for ch in seg_text:
            while p_idx < n_p:
                if prompt[p_idx] == "\\" and p_idx + 1 < n_p and prompt[p_idx + 1] == ch:
                    p_idx += 1
                    break
                if prompt[p_idx] == ch:
                    break
                # Skip WebUI emphasis syntax markers stripped by parser
                if prompt[p_idx] == ":":
                    m_wt = weight_tail_re.match(prompt[p_idx:])
                    if m_wt:
                        p_idx += m_wt.end()
                        continue
                if prompt[p_idx] in "()[]\\":
                    p_idx += 1
                    continue
                break
            if p_idx < n_p and prompt[p_idx] == ch:
                char_map.append((p_idx, p_idx + 1))
                p_idx += 1
            else:
                char_map.append((min(p_idx, n_p), min(p_idx, n_p)))
        out.append((seg_text, seg_w, char_map))
    return out


def _map_subtoken_offsets_via_charmap(
    hf_tok, sub_ids: Sequence[int], seg_text: str, char_map: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Translate offsets within `seg_text` onto original `prompt` offsets via per-character `char_map`."""
    local_offs = _align_subtokens_to_segment(hf_tok, sub_ids, seg_text, 0, len(seg_text))
    mapped: list[tuple[int, int]] = []
    n_c = len(char_map)
    for a, b in local_offs:
        if n_c == 0 or b <= a or a >= n_c:
            mapped.append((0, 0))
        else:
            s_orig = char_map[max(0, a)][0]
            e_orig = char_map[min(n_c - 1, b - 1)][1]
            mapped.append((s_orig, e_orig))
    return mapped


def tokenize_forge_model_with_offsets(
    forge_sd_model: Any,
    prompt: str,
    arch: str,
    fallback_tok: Any = None,
    chat_template: str = "{}",
    max_length: int = 512,
) -> Optional[tuple[list[int], list[tuple[int, int]], set[int]]]:
    """100% Exact Forge Neo Multi-Chunk & WebUI-Emphasis-Aware Tokenizer Aligner!
      - `unet` (`ClipEngine`): Mirrors `ClipEngine.tokenize_line` bit-for-bit across unlimited 77-token
        chunks (`77, 154, 231, ...`), including `(word)` / `(word:1.2)` stripping, `BREAK` chunk splits,
        `opts.comma_padding_backtrack`, `[BOS]`/`[EOS]` chunk padding, and Textual Inversion vector spans!
      - `anima` (`Qwen06Engine`): Mirrors `SDTokenizer.tokenize_with_weights` on `t5xxl` bit-for-bit,
        including `(word)` / `(word:1.2)` stripping and `</s>` handling!
    Returns `(ids, offsets, non_content_indices)` or `None` if not a Forge Neo engine.
    """
    if forge_sd_model is None:
        return None

    # 1. Forge Neo SDXL / SD1.5 `ClipEngine` (`text_processing_engine_l` or `text_processing_engine`)
    clip_eng = getattr(forge_sd_model, "text_processing_engine_l", None)
    if clip_eng is None and arch == "unet":
        cand = getattr(forge_sd_model, "text_processing_engine", None)
        if cand is not None and hasattr(cand, "tokenize_line") and hasattr(cand, "chunk_length"):
            clip_eng = cand

    if arch == "unet" and clip_eng is not None and hasattr(clip_eng, "tokenize_line"):
        try:
            from modules.shared import opts as _f_opts
            backtrack_lim = int(getattr(_f_opts, "comma_padding_backtrack", 20) or 0)
            try:
                from backend.text_processing import parsing as _f_parsing
                parsed = _f_parsing.parse_prompt_attention(prompt, clip_eng.emphasis.name)
            except ImportError:
                # [regional-prompter] A1111 and reForge have no backend package, their
                # embedder cuts the prompt up in the same way with this parser.
                from modules.prompt_parser import parse_prompt_attention
                parsed = [[prompt, 1.0]] if getattr(_f_opts, "emphasis", "Original") == "None" else parse_prompt_attention(prompt)
            seg_infos = _locate_attention_segments_in_prompt(prompt, parsed)
            tokenized_lists = clip_eng.tokenize([t for t, _ in parsed])

            chunk_len = int(clip_eng.chunk_length)  # 75
            id_start = int(clip_eng.id_start)       # 49406
            id_end = int(clip_eng.id_end)           # 49407
            comma_tok = int(clip_eng.comma_token)

            all_ids: list[int] = []
            all_offs: list[tuple[int, int]] = []
            non_content: set[int] = set()

            cur_toks: list[int] = []
            cur_offs: list[tuple[int, int]] = []
            last_comma = -1

            def _flush_chunk():
                nonlocal cur_toks, cur_offs, last_comma
                to_add = chunk_len - len(cur_toks)
                pad_toks = [id_end] * max(to_add, 0)
                pad_offs = [(0, 0)] * max(to_add, 0)
                base_idx = len(all_ids)
                chunk_ids = [id_start] + cur_toks + pad_toks + [id_end]
                chunk_os = [(0, 0)] + cur_offs + pad_offs + [(0, 0)]
                all_ids.extend(chunk_ids)
                all_offs.extend(chunk_os)
                # Mark BOS, all padded EOS, trailing EOS, and punctuation/commas as non-content
                non_content.add(base_idx)
                for k in range(1 + len(cur_toks), len(chunk_ids)):
                    non_content.add(base_idx + k)
                for k, tid in enumerate(cur_toks):
                    if tid == comma_tok or chunk_os[1 + k] == (0, 0):
                        non_content.add(base_idx + 1 + k)
                    else:
                        pc = clip_eng.tokenizer.decode([int(tid)]).replace("</w>", "").strip()
                        if not pc or not any(ch.isalnum() for ch in pc):
                            non_content.add(base_idx + 1 + k)
                last_comma = -1
                cur_toks = []
                cur_offs = []

            for sub_ids, (seg_text, seg_w, char_map) in zip(tokenized_lists, seg_infos):
                if seg_text == "BREAK" and seg_w == -1:
                    _flush_chunk()
                    continue
                sub_offs = _map_subtoken_offsets_via_charmap(clip_eng.tokenizer, sub_ids, seg_text, char_map)
                pos = 0
                while pos < len(sub_ids):
                    tok = int(sub_ids[pos])
                    toff = sub_offs[pos]
                    if tok == comma_tok:
                        last_comma = len(cur_toks)
                    elif backtrack_lim != 0 and len(cur_toks) == chunk_len and last_comma != -1 and len(cur_toks) - last_comma <= backtrack_lim:
                        brk = last_comma + 1
                        rel_t, rel_o = cur_toks[brk:], cur_offs[brk:]
                        cur_toks, cur_offs = cur_toks[:brk], cur_offs[:brk]
                        _flush_chunk()
                        cur_toks, cur_offs = rel_t, rel_o
                    if len(cur_toks) == chunk_len:
                        _flush_chunk()
                    emb, emb_tok_len = clip_eng.embeddings.find_embedding_at_position(sub_ids, pos)
                    if emb is None:
                        cur_toks.append(tok)
                        cur_offs.append(toff)
                        pos += 1
                        continue
                    emb_vecs = int(emb.vectors)
                    if len(cur_toks) + emb_vecs > chunk_len:
                        _flush_chunk()
                    span_e = sub_offs[min(len(sub_offs) - 1, pos + emb_tok_len - 1)][1]
                    emb_span = (toff[0], span_e)
                    cur_toks.extend([0] * emb_vecs)
                    cur_offs.extend([emb_span] * emb_vecs)
                    pos += emb_tok_len

            if cur_toks or not all_ids:
                _flush_chunk()
            return all_ids, all_offs, non_content
        except Exception:
            pass

    # 2. Forge Neo Anima `Qwen06Engine` (`text_processing_engine_qwen.t5_tokenizer`)
    qwen06_eng = getattr(forge_sd_model, "text_processing_engine_qwen", None)
    if arch == "anima" and qwen06_eng is not None and hasattr(qwen06_eng, "t5_tokenizer"):
        try:
            from backend.text_processing._comfy import escape_important, token_weights, unescape_important
            sd_tok = qwen06_eng.t5_tokenizer
            disable_w = (qwen06_eng.emphasis.name == "None")
            esc = escape_important(prompt)
            raw_segs = [(esc, 1.0)] if disable_w else token_weights(esc, 1.0)
            clean_segs = [(unescape_important(s), float(w)) for s, w in raw_segs if unescape_important(s) != ""]
            seg_infos = _locate_attention_segments_in_prompt(prompt, clean_segs)

            all_ids = []
            all_offs = []
            non_content = set()
            if sd_tok.start_token is not None:
                all_ids.append(int(sd_tok.start_token))
                all_offs.append((0, 0))
                non_content.add(0)

            end_slice = -1 if sd_tok.tokenizer_adds_end_token else None
            for seg_text, _w, char_map in seg_infos:
                raw_t = sd_tok.tokenizer(seg_text)["input_ids"]
                sub_ids = [int(x) for x in raw_t[sd_tok.tokens_start:end_slice]]
                sub_offs = _map_subtoken_offsets_via_charmap(sd_tok.tokenizer, sub_ids, seg_text, char_map)
                for tid, toff in zip(sub_ids, sub_offs):
                    idx_now = len(all_ids)
                    all_ids.append(tid)
                    all_offs.append(toff)
                    pc = sd_tok.tokenizer.decode([tid]).replace("▁", " ").strip()
                    if not pc or not any(ch.isalnum() for ch in pc):
                        non_content.add(idx_now)

            if sd_tok.end_token is not None:
                non_content.add(len(all_ids))
                all_ids.append(int(sd_tok.end_token))
                all_offs.append((0, 0))
            return all_ids, all_offs, non_content
        except Exception:
            pass

    return None


def map_parsed_rp_negpip_to_token_specs(
    tokenizer,
    parsed: ParsedRegionalNegPiP,
    chat_template: str = "{}",
    max_length: int = 512,
    arch: str = "anima",
    forge_sd_model: Any = None,
) -> tuple[list[list[int]], list[dict[int, float]], dict[int, float], int, int]:
    """Map a `ParsedRegionalNegPiP` onto exact token index lists & per-token signed weights.
    Uses exact per-region character-span scoping so duplicate words (e.g. `(glasses:-2.0)` in
    Region 1 vs `round glasses` in Region 2) NEVER collide across regions!
    When `forge_sd_model` is provided, aligns 100% index-for-index with Forge Neo's multi-chunk
    `ClipEngine` (`77 * N` tokens + `(emphasis)` stripping) and `Qwen06Engine` (`t5xxl`).
    Returns `(reg_token_idxs, reg_local_weights, global_token_weights, valid_len, valid_start)`.
    """
    full_prompt = parsed.clean_prompt
    templated = chat_template.format(full_prompt) if "{}" in chat_template else full_prompt
    prefix_chars = templated.find(full_prompt) if "{}" in chat_template else 0
    if prefix_chars < 0:
        prefix_chars = 0

    forge_tok = tokenize_forge_model_with_offsets(
        forge_sd_model, templated, arch=arch, fallback_tok=tokenizer, chat_template=chat_template, max_length=max_length,
    )
    if forge_tok is not None:
        ids, offs, non_content = forge_tok
        vstart, vlen = (1, len(ids)) if arch == "unet" else (0, max(len(ids) - (1 if arch == "anima" else 0), 1))
    else:
        tok_res = _tokenize_with_offsets(tokenizer, templated, max_length=max_length)
        if tok_res is None:
            reg_idxs, vlen, vstart = map_phrases_to_token_indices(tokenizer, full_prompt, parsed.region_prompts, chat_template=chat_template, max_length=max_length)
            g_map: dict[int, float] = {}
            if parsed.global_weights:
                g_idxs, _, _ = map_phrases_to_token_indices(tokenizer, full_prompt, [ph for ph, _ in parsed.global_weights], chat_template=chat_template, max_length=max_length)
                for (_, w), idxs in zip(parsed.global_weights, g_idxs):
                    for ti in idxs:
                        g_map[ti] = float(w)
            r_lmaps: list[dict[int, float]] = [{} for _ in parsed.region_prompts]
            for ri, lw_list in enumerate(parsed.region_local_weights):
                if lw_list:
                    l_idxs, _, _ = map_phrases_to_token_indices(tokenizer, full_prompt, [ph for ph, _ in lw_list], chat_template=chat_template, max_length=max_length)
                    r_set = set(reg_idxs[ri]) if ri < len(reg_idxs) else set()
                    for (_, w), idxs in zip(lw_list, l_idxs):
                        for ti in idxs:
                            if not r_set or ti in r_set:
                                r_lmaps[ri][ti] = float(w)
            if arch == "unet":
                vstart = max(vstart, 1)
                vlen = max(vlen - 1, 2)
            return reg_idxs, r_lmaps, g_map, vlen, vstart
        ids, offs = tok_res
        vstart, vlen, non_content = _resolve_prompt_token_bounds(
            ids, offs, prefix_chars=prefix_chars, prompt_len=len(full_prompt), arch=arch, tok_obj=tokenizer,
        )

    # Stash exact `non_content`, `neutral_style_subject`, & `protected_garment` sets on `parsed` so callers can pass them to V-Gate kernels!
    parsed._non_content_indices = sorted(non_content)  # type: ignore[attr-defined]
    parsed._neutral_style_indices = sorted(  # type: ignore[attr-defined]
        find_neutral_style_subject_token_indices(templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen)
    )
    parsed._protected_garment_indices = sorted(  # type: ignore[attr-defined]
        find_protected_garment_safety_token_indices(templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen)
    )

    low_t = templated.lower()
    # 1. Locate exact region character spans in sequential order (filtering out BOS/EOS/comma/punctuation non-content tokens!)
    reg_char_spans = find_phrase_char_spans(templated, parsed.region_prompts, start_offset=prefix_chars)
    # [regional-prompter] a short region may be found in the common prompt already, but its
    # own place is after that. In Prompt mode a region can have been moved into the base.
    body_start = prefix_chars
    for part in (parsed.base_prompt, parsed.common_prompt):
        at = low_t.find(part.strip().lower(), body_start) if part.strip() else -1
        if at >= 0:
            body_start = at + len(part.strip())
    if parsed.region_prompts and all(low_t.find(rp.strip().lower(), body_start) >= 0 for rp in parsed.region_prompts):
        reg_char_spans = find_phrase_char_spans(templated, parsed.region_prompts, start_offset=body_start)
    reg_token_idxs = [
        [ti for ti in char_spans_to_token_indices(offs, sp) if vstart <= ti < vlen and ti not in non_content]
        for sp in reg_char_spans
    ]

    # 2. Map global NegPiP weights (searched inside base+common span before Region 0, or whole prompt if solo)
    global_end = reg_char_spans[0][0][0] if (reg_char_spans and reg_char_spans[0]) else len(templated)
    global_end = min(global_end, prefix_chars + len(full_prompt))
    g_map = {}
    for ph, w in parsed.global_weights:
        pl = ph.strip().lower()
        if not pl:
            continue
        p_pos = _place_of(low_t, ph, prefix_chars, global_end)
        if p_pos < 0:
            p_pos = low_t.find(pl, prefix_chars)
        if p_pos >= 0:
            for ti in char_spans_to_token_indices(offs, [(p_pos, p_pos + len(pl))]):
                if vstart <= ti < vlen and ti not in non_content:
                    g_map[ti] = float(w)

    # 3. Map per-region LOCAL NegPiP weights strictly inside each region's own character span!
    r_lmaps = [{} for _ in parsed.region_prompts]
    for ri, lw_list in enumerate(parsed.region_local_weights):
        if not lw_list:
            continue
        sp = reg_char_spans[ri] if ri < len(reg_char_spans) else []
        r_start = sp[0][0] if sp else prefix_chars
        r_end = sp[-1][1] if sp else len(templated)
        for ph, w in lw_list:
            pl = ph.strip().lower()
            if not pl:
                continue
            p_pos = _place_of(low_t, ph, r_start, r_end)
            if p_pos >= 0:
                for ti in char_spans_to_token_indices(offs, [(p_pos, p_pos + len(pl))]):
                    if vstart <= ti < vlen and ti not in non_content:
                        r_lmaps[ri][ti] = float(w)

    return reg_token_idxs, r_lmaps, g_map, vlen, vstart


def parse_regional_prompt_syntax(prompt: str) -> tuple[str, list[str]]:
    """Backward-compatible wrapper returning `(clean_prompt, region_prompts)`."""
    res = parse_regional_prompter_and_negpip(prompt, enable_negpip=False)
    return res.clean_prompt, res.region_prompts


def find_phrase_char_spans(full_prompt: str, phrases: Sequence[str], start_offset: int = 0) -> list[list[tuple[int, int]]]:
    """Locate character spans [(start, end), ...] for each region's phrase list inside `full_prompt`."""
    low = full_prompt.lower()
    out: list[list[tuple[int, int]]] = []
    search_from = start_offset
    for ph in phrases:
        spans = []
        cand = ph.strip()
        if not cand:
            out.append(spans)
            continue
        pos = low.find(cand.lower(), search_from)
        if pos < 0:
            pos = low.find(cand.lower(), start_offset)
        if pos >= 0:
            spans.append((pos, pos + len(cand)))
            search_from = pos + len(cand)
        else:
            for sub in [x.strip() for x in cand.split(",") if x.strip()]:
                p2 = low.find(sub.lower(), start_offset)
                if p2 >= 0:
                    spans.append((p2, p2 + len(sub)))
        out.append(spans)
    return out


def char_spans_to_token_indices(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[int]:
    idxs = set()
    for a, b in spans:
        for j, (ts, te) in enumerate(offsets):
            if te > ts and te > a and ts < b:
                idxs.add(j)
    return sorted(idxs)


def _unwrap_rust_tokenizer(tok_obj):
    """Unwrap ComfyUI `SDTokenizer` -> `FastTokenizer` -> Rust `tokenizers.Tokenizer` if present."""
    cur = tok_obj
    for _ in range(4):
        if cur is None:
            return None
        if hasattr(cur, "encode") and hasattr(cur, "get_vocab_size") and hasattr(cur, "decode"):
            return cur
        nxt = getattr(cur, "tokenizer", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return None


def _parse_comfy_parentheses(string: str) -> list[str]:
    result: list[str] = []
    cur = ""
    nest = 0
    for ch in string:
        if ch == "(":
            if nest == 0:
                if cur:
                    result.append(cur)
                cur = "("
            else:
                cur += ch
            nest += 1
        elif ch == ")":
            nest -= 1
            if nest == 0:
                result.append(cur + ")")
                cur = ""
            else:
                cur += ch
        else:
            cur += ch
    if cur:
        result.append(cur)
    return result


def _comfy_token_weights(string: str, current_weight: float = 1.0) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for x in _parse_comfy_parentheses(string):
        w = current_weight
        if len(x) >= 2 and x[0] == "(" and x[-1] == ")":
            inner = x[1:-1]
            xx = inner.rfind(":")
            w *= 1.1
            if xx > 0:
                try:
                    w = float(inner[xx + 1:])
                    inner = inner[:xx]
                except ValueError:
                    pass
            out.extend(_comfy_token_weights(inner, w))
        else:
            out.append((x, current_weight))
    return out


def _tokenize_comfy_sd_tokenizer_with_offsets(
    sd_tok: Any,
    text: str,
    disable_weights: Optional[bool] = None,
) -> Optional[tuple[list[int], list[tuple[int, int]]]]:
    """Mirror ComfyUI `SDTokenizer.tokenize_with_weights` 100% index-for-index across:
      - SDXL / SD1.5 `clip_l` (`77 * N` multi-chunk batching + `(word)` / `(word:1.2)` stripping + `pad_to_max_length`)
      - Anima `t5xxl` (`(word)` / `(word:1.2)` stripping + trailing `</s>=1`)
      - Z-Image `qwen3_4b` & MOSS-Image `qwen35_9b` (`disable_weights=True` on `<|im_start|>` chat templates)
    """
    if not (
        hasattr(sd_tok, "tokenize_with_weights")
        and hasattr(sd_tok, "tokens_start")
        and hasattr(sd_tok, "pad_to_max_length")
        and hasattr(sd_tok, "max_word_length")
        and hasattr(sd_tok, "tokenizer")
    ):
        return None
    try:
        if disable_weights is None:
            disable_weights = bool(getattr(sd_tok, "disable_weights", False)) or text.startswith("<|im_start|>")
        if disable_weights:
            seg_infos = [(text, 1.0, [(i, i + 1) for i in range(len(text))])]
        else:
            esc = text.replace("\\)", "\0\1").replace("\\(", "\0\2")
            raw_segs = _comfy_token_weights(esc, 1.0)
            clean_segs = [
                (s.replace("\0\1", ")").replace("\0\2", "("), float(w))
                for s, w in raw_segs
                if s.replace("\0\1", ")").replace("\0\2", "(") != ""
            ]
            seg_infos = _locate_attention_segments_in_prompt(text, clean_segs)

        end_slice = -1 if getattr(sd_tok, "tokenizer_adds_end_token", False) else 999999999999
        tok_start = int(getattr(sd_tok, "tokens_start", 0))
        t_groups: list[list[tuple[int, tuple[int, int]]]] = []
        for seg_text, _w, char_map in seg_infos:
            if not seg_text:
                continue
            raw_ids = sd_tok.tokenizer(seg_text)["input_ids"][tok_start:end_slice]
            sub_ids = [int(t) for t in raw_ids]
            sub_offs = _map_subtoken_offsets_via_charmap(sd_tok.tokenizer, sub_ids, seg_text, char_map)
            t_groups.append(list(zip(sub_ids, sub_offs)))

        max_len = int(getattr(sd_tok, "max_length", 77))
        max_word_len = int(getattr(sd_tok, "max_word_length", 8))
        start_tok = getattr(sd_tok, "start_token", None)
        end_tok = getattr(sd_tok, "end_token", None)
        pad_tok = int(getattr(sd_tok, "pad_token", 0) or 0)
        pad_to_max = bool(getattr(sd_tok, "pad_to_max_length", False))
        pad_left = bool(getattr(sd_tok, "pad_left", False))
        min_padding = getattr(sd_tok, "min_padding", None)
        min_length = getattr(sd_tok, "min_length", None)

        def _pad_batch(b: list[tuple[int, tuple[int, int]]], amt: int):
            if amt <= 0:
                return
            pads = [(pad_tok, (0, 0))] * amt
            if pad_left:
                b[:0] = pads
            else:
                b.extend(pads)

        batches: list[list[tuple[int, tuple[int, int]]]] = []
        batch: list[tuple[int, tuple[int, int]]] = []
        if start_tok is not None:
            batch.append((int(start_tok), (0, 0)))
        batches.append(batch)

        has_end = 1 if end_tok is not None else 0
        for tg in list(t_groups):
            is_large = len(tg) >= max_word_len
            cur_g = list(tg)
            while cur_g:
                if len(cur_g) + len(batch) > max_len - has_end:
                    rem = max_len - len(batch) - has_end
                    if is_large and rem > 0:
                        batch.extend(cur_g[:rem])
                        if end_tok is not None:
                            batch.append((int(end_tok), (0, 0)))
                        cur_g = cur_g[rem:]
                    else:
                        if end_tok is not None:
                            batch.append((int(end_tok), (0, 0)))
                        if pad_to_max:
                            _pad_batch(batch, rem)
                    batch = []
                    if start_tok is not None:
                        batch.append((int(start_tok), (0, 0)))
                    batches.append(batch)
                else:
                    batch.extend(cur_g)
                    cur_g = []

        if end_tok is not None:
            batch.append((int(end_tok), (0, 0)))
        if min_padding is not None:
            _pad_batch(batch, int(min_padding))
        if pad_to_max and len(batch) < max_len:
            _pad_batch(batch, max_len - len(batch))
        if min_length is not None and len(batch) < int(min_length):
            _pad_batch(batch, int(min_length) - len(batch))

        flat_ids = [tid for b in batches for tid, _ in b]
        flat_offs = [off for b in batches for _, off in b]
        return flat_ids, flat_offs
    except Exception:
        return None


def _tokenize_with_offsets(tok_obj, prompt: str, max_length: int = 512) -> Optional[tuple[list[int], list[tuple[int, int]]]]:
    """Universal tokenizer helper returning `(input_ids, offset_mapping)` across:
      0. ComfyUI `SDTokenizer` (exact multi-chunk `77 * N` + `(emphasis)` stripping!)
      1. HuggingFace `PreTrainedTokenizerFast` (Diffusers / fast HF)
      2. ComfyUI `FastTokenizer` -> Rust `tokenizers.Tokenizer`
      3. Slow HuggingFace / SentencePiece tokenizers (Forge Neo `Qwen2Tokenizer`, `T5Tokenizer`, `CLIPTokenizer`)
    """
    comfy_sd = _tokenize_comfy_sd_tokenizer_with_offsets(tok_obj, prompt)
    if comfy_sd is not None:
        return comfy_sd

    hf_tok = getattr(tok_obj, "tokenizer", tok_obj)
    # 1. HuggingFace fast tokenizer
    if callable(hf_tok) and getattr(hf_tok, "is_fast", False):
        try:
            enc = hf_tok(prompt, return_offsets_mapping=True, truncation=True, max_length=max_length)
            return [int(i) for i in enc["input_ids"]], [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        except TypeError:
            pass

    # 2. ComfyUI `FastTokenizer` wrapping Rust `tokenizers.Tokenizer`
    rust_tok = _unwrap_rust_tokenizer(tok_obj)
    if rust_tok is not None:
        enc = rust_tok.encode(prompt, add_special_tokens=True)
        ids = [int(i) for i in enc.ids[:max_length]]
        offs = [(int(a), int(b)) for a, b in enc.offsets[:max_length]]
        # Match ComfyUI `SDTokenizer` start_token (`<|startoftext|>` for CLIP!) and end_token (`</s>` / `<|endoftext|>`)
        if getattr(tok_obj, "has_start_token", False) and getattr(tok_obj, "start_token", None) is not None:
            st = int(tok_obj.start_token)
            if not ids or ids[0] != st:
                ids = [st] + ids[:max_length - 1]
                offs = [(0, 0)] + offs[:max_length - 1]
        if getattr(tok_obj, "has_end_token", False) and getattr(tok_obj, "end_token", None) is not None:
            et = int(tok_obj.end_token)
            if not ids or ids[-1] != et:
                if len(ids) < max_length:
                    ids.append(et)
                    offs.append((0, 0))
        return ids, offs

    # 3. Slow HF / SentencePiece / CLIP tokenizer fallback: greedy exact char-offset aligner
    if callable(hf_tok) and hasattr(hf_tok, "decode"):
        try:
            enc = hf_tok(prompt, truncation=True, max_length=max_length)
        except TypeError:
            enc = hf_tok(prompt)
        ids = [int(i) for i in enc["input_ids"][:max_length]]
        special_ids = set(getattr(hf_tok, "all_special_ids", []) or [])
        offs = []
        cursor = 0
        low_p = prompt.lower()
        for tid in ids:
            if tid in special_ids:
                offs.append((0, 0))
                continue
            piece = hf_tok.decode([tid], skip_special_tokens=False)
            core = piece.strip()
            if not core:
                offs.append((0, 0))
                continue
            pos = prompt.find(core, cursor, min(len(prompt), cursor + 48))
            if pos < 0:
                pos = low_p.find(core.lower(), cursor, min(len(prompt), cursor + 48))
            if pos < 0:
                pos = prompt.find(core, cursor)
            if pos < 0:
                pos = low_p.find(core.lower(), cursor)
            if pos >= 0:
                offs.append((pos, pos + len(core)))
                cursor = pos + len(core)
            else:
                offs.append((0, 0))
        return ids, offs

    return None


def _decode_single_token(tok_obj, tid: int) -> str:
    rust_tok = _unwrap_rust_tokenizer(tok_obj)
    if rust_tok is not None:
        return rust_tok.decode([int(tid)], skip_special_tokens=False)
    hf_tok = getattr(tok_obj, "tokenizer", tok_obj)
    if hasattr(hf_tok, "decode"):
        return hf_tok.decode([int(tid)])
    return str(tid)


def map_phrases_to_token_indices(
    tokenizer,
    full_prompt: str,
    phrases: Sequence[str],
    chat_template: str = "{}",
    max_length: int = 512,
) -> tuple[list[list[int]], int, int]:
    """Map region phrases onto exact sequence token indices (accounting for chat templates!).
    Returns `(reg_idxs, valid_len, prompt_start_tok)` where `prompt_start_tok` marks where
    the user prompt begins (so system/chat template prefix tokens stay neutral in `mu_shared`)."""
    templated = chat_template.format(full_prompt) if "{}" in chat_template else full_prompt
    prefix_chars = templated.find(full_prompt) if "{}" in chat_template else 0
    if prefix_chars < 0:
        prefix_chars = 0

    tok_res = _tokenize_with_offsets(tokenizer, templated, max_length=max_length)
    if tok_res is not None:
        ids, offs = tok_res
        char_spans = find_phrase_char_spans(templated, phrases, start_offset=prefix_chars)
        reg_idxs = [char_spans_to_token_indices(offs, sp) for sp in char_spans]
        # Valid non-padding length (and prompt start token index)
        prompt_start_tok = 0
        for j, (ts, te) in enumerate(offs):
            if te > ts and ts >= prefix_chars:
                prompt_start_tok = j
                break
        return reg_idxs, len(ids), prompt_start_tok

    if hasattr(tokenizer, "tokenize_with_weights"):
        full_pairs = tokenizer.tokenize_with_weights(templated)[0]
        full_ids = [int(x[0]) for x in full_pairs]
        reg_idxs = []
        cursor = 0
        for ph in phrases:
            if not ph.strip():
                reg_idxs.append([])
                continue
            sub_ids = [int(x[0]) for x in tokenizer.tokenize_with_weights(ph.strip())[0] if int(x[0]) not in (0, 1, 49406, 49407)]
            found = []
            if sub_ids:
                L = len(sub_ids)
                matched = False
                for st_i in range(cursor, max(cursor, len(full_ids) - L + 1)):
                    if full_ids[st_i:st_i + L] == sub_ids:
                        found = list(range(st_i, st_i + L))
                        cursor = st_i + L
                        matched = True
                        break
                if not matched:
                    sub_set = set(sub_ids)
                    found = [i for i, tid in enumerate(full_ids) if tid in sub_set]
            reg_idxs.append(found)
        return reg_idxs, len(full_ids), 0

    return [[] for _ in phrases], max_length, 0


# Backward-compatible alias
def map_phrases_to_t5_indices_via_tokenizer(t5_tokenizer, full_prompt: str, phrases: Sequence[str]) -> tuple[list[list[int]], int]:
    reg_idxs, vlen, _ = map_phrases_to_token_indices(t5_tokenizer, full_prompt, phrases, chat_template="{}", max_length=512)
    return reg_idxs, vlen


# =============================================================================
# 5. Core N-Region Bipolar Attention & O(1) Comma-Clause Self-Spatial Auto-Cutoff
# =============================================================================
@dataclass
class RegionSpec:
    mask: Optional[torch.Tensor] = None       # [1, H, W] float32 in [0,1] (None for auto_lr)
    token_indices: list[int] = field(default_factory=list)
    w_own: float = 1.6
    w_cross: float = -1.2
    weight: float = 1.0
    local_token_weights: dict[int, float] = field(default_factory=dict)
    protected_cross_indices: set[int] = field(default_factory=set)  # garment coverage nouns attenuated gently (>=0.25), never negative
    neutral_cross_indices: set[int] = field(default_factory=set)    # shared style/quality/subject/anatomy words kept w=1.0 across regions


@dataclass
class CutoffClauseSpec:
    """One comma-separated color/attribute clause (optionally grouped by explicit `BREAK` chunk_id)."""
    text: str
    anchor_indices: list[int]                 # whole clause tokens
    target_indices: list[int]                 # target color/attribute tokens (steered)
    color_key: str = ""                       # normalized target key so identical colors don't repel
    garment_indices: list[int] = field(default_factory=list)  # clothing/safety nouns protected from negative V-subtraction
    noun_indices: list[int] = field(default_factory=list)     # object head noun tokens locating spatial territory without bleed!
    neutral_indices: list[int] = field(default_factory=list)  # style/subject words never steered negatively
    group_id: int = -1                        # >= 0 when grouped into an explicit `BREAK` chunk
    group_territory_indices: list[int] = field(default_factory=list)  # unique `BREAK` chunk anchor tokens for inter-chunk territory!
    threshold: float = 0.38                   # Regional Prompter `Prompt` / `Prompt-EX` attention threshold in [0.05, 0.92]
    body_expand_group: bool = False           # True when >= 2 human character BREAK chunks share `1girl`/`hair` and anchor on unique garments/props
    carrier_sibling_indices: list[int] = field(default_factory=list)  # All token occurrences of carrier noun (e.g. all `'hair'` tokens)


def parse_prompt_thresholds(
    threshold_spec: str | float | int | Sequence[float] | None,
    default_th: float = 0.38,
) -> list[float]:
    """Parse Regional Prompter `Threshold` specification (`0.4` or comma-separated `0.4, 0.6, 0.7`)
    into a clamped list of floats in `[0.05, 0.92]`."""
    if threshold_spec is None:
        return [float(min(max(default_th, 0.05), 0.92))]
    if isinstance(threshold_spec, (int, float)):
        return [float(min(max(float(threshold_spec), 0.05), 0.92))]
    if isinstance(threshold_spec, (list, tuple)):
        vals = [float(min(max(float(x), 0.05), 0.92)) for x in threshold_spec]
        return vals if vals else [float(min(max(default_th, 0.05), 0.92))]
    parts = [p.strip() for p in re.split(r"[,;\s]+", str(threshold_spec).strip()) if p.strip()]
    out: list[float] = []
    for p in parts:
        try:
            out.append(float(min(max(float(p), 0.05), 0.92)))
        except ValueError:
            continue
    return out if out else [float(min(max(default_th, 0.05), 0.92))]


def create_vgate_step_attn_state() -> dict[str, Any]:
    """Create a fresh per-generation state container for step-accumulated Regional Prompter
    `Prompt` / `Prompt-EX` Cross-Attention masks (works across DiTs and multi-scale UNets)."""
    return {
        "ema_maps": None,          # [K, H_can, W_can] float32 EMA semantic cross-attention maps
        "step_acc": None,          # [K, H_can, W_can] float32 current-step semantic block accumulator
        "step_cnt": 0,             # semantic blocks accumulated in current step
        "call_idx": 0,             # layer call index within current step
        "prev_total_calls": 0,     # total attention calls per step observed on previous step
        "step_num": -1,
        "_step_mask_cache": {},    # {(h_tok, w_tok, ex_mode): (M_open, M_other)} cached once per step!
    }


def advance_vgate_step_attn_state(attn_state: Optional[dict[str, Any]]) -> None:
    """Commit the finished denoising step's accumulated semantic Cross-Attention maps into `ema_maps`
    and clear per-step mask caches at the start of the next denoising step."""
    if not isinstance(attn_state, dict):
        return
    step_acc = attn_state.get("step_acc", None)
    step_cnt = int(attn_state.get("step_cnt", 0) or 0)
    if torch.is_tensor(step_acc) and step_cnt > 0:
        step_mean = step_acc / float(step_cnt)
        ema = attn_state.get("ema_maps", None)
        if not torch.is_tensor(ema) or ema.shape != step_mean.shape:
            attn_state["ema_maps"] = step_mean
        else:
            attn_state["ema_maps"] = 0.58 * step_mean + 0.42 * ema
    call_idx = int(attn_state.get("call_idx", 0) or 0)
    if call_idx > 0:
        attn_state["prev_total_calls"] = call_idx
    attn_state["step_acc"] = None
    attn_state["step_cnt"] = 0
    attn_state["call_idx"] = 0
    attn_state["step_num"] = int(attn_state.get("step_num", -1)) + 1
    cache = attn_state.get("_step_mask_cache", None)
    if isinstance(cache, dict):
        cache.clear()
    else:
        attn_state["_step_mask_cache"] = {}


@dataclass
class ParsedCommaCutoff:
    """Unified Comma-Clause Cutoff plan supporting BOTH 1-Char Self-Spatial & N-Char Comma-Proximity."""
    mode: str                                 # 'none' | 'self_spatial_clauses' | 'multi_entity_comma'
    clauses: list[CutoffClauseSpec]
    clusters: list[tuple[str, list[int]]]     # [(cluster_text, token_indices), ...] for N>=2 chars
    valid_len: int
    valid_start: int
    protected_indices: list[int] = field(default_factory=list)
    neutral_indices: list[int] = field(default_factory=list)
    non_content_indices: list[int] = field(default_factory=list)


CUTOFF_COLOR_WORDS = (
    # Colors & hues (excludes sheer/transparent/lace fabric terms so Auto-Cutoff never amplifies/inverts sheer fabrics)
    "crimson", "scarlet", "burgundy", "turquoise", "sapphire", "lavender", "platinum",
    "obsidian", "charcoal", "chestnut", "chocolate", "tangerine", "emerald", "magenta",
    "indigo", "cobalt", "maroon", "violet", "purple", "yellow", "golden", "blonde",
    "orange", "silver", "pastel", "salmon", "copper", "bronze", "peach",
    "coral", "ivory", "cream", "pearl", "ebony", "beige", "khaki", "azure", "blond",
    "amber", "olive", "lilac", "white", "black", "brown", "green", "navy", "ruby",
    "blue", "cyan", "teal", "lime", "mint", "jade", "gold", "pink", "rose", "plum",
    "snow", "grey", "gray", "neon", "red", "tan",
    # Non-suggestive visual patterns & surface materials (excludes animal anatomy `fur` and scene props `wooden`/`glass`)
    "checkered", "metallic", "striped", "spotted", "glowing", "luminous", "sparkling",
    "crystal", "knitted", "leather", "velvet", "glossy", "fluffy", "frilly", "floral",
    "denim", "plaid", "shiny", "matte", "satin", "silk",
)
CUTOFF_JA_COLOR_WORDS = (
    "クリムゾン", "エメラルド", "ターコイズ", "ラベンダー", "バイオレット", "マゼンタ",
    "オレンジ", "ピンク", "パープル", "イエロー", "グリーン", "ホワイト", "ブラック", "ブルー", "レッド",
    "純白", "漆黒", "深紅", "真紅", "水色", "金色", "銀色", "黄金", "金髪", "銀髪", "黒髪", "赤髪", "青髪", "緑髪", "白髪", "茶髪", "紫髪",
    "赤い", "青い", "緑の", "緑色", "黄色い", "黄色", "白い", "黒い", "紫の", "紫色", "桃色", "茶色", "紺色", "灰色",
    "赤", "紅", "青", "蒼", "碧", "緑", "黄", "金", "銀", "白", "黒", "紫", "桃", "橙", "茶", "紺", "灰",
)
CUTOFF_ATTR_WORDS = CUTOFF_COLOR_WORDS
_EN_COLOR_PAT = r"\b(?:" + "|".join(sorted(set(CUTOFF_ATTR_WORDS), key=len, reverse=True)) + r")\b"
_JA_COLOR_PAT = "|".join(sorted(set(CUTOFF_JA_COLOR_WORDS), key=len, reverse=True))
_CUTOFF_COLOR_RE = re.compile(f"({_EN_COLOR_PAT}|{_JA_COLOR_PAT})", re.IGNORECASE)
_CUTOFF_MULTI_ENTITY_RE = re.compile(
    r"\b(?:[2-6]\s*(?:girls|boys|characters|people|women|men|friends|sisters|brothers|maids)|"
    r"(?:two|three|four|multiple)\s+(?:anime\s+|young\s+)?(?:girls|boys|characters|people|women|men|friends|sisters|brothers|maids))\b"
    r"|(?:2人|二人|3人|三人|複数)の?(?:女の子|少女|女性|少年|男性|キャラ)",
    re.IGNORECASE,
)
_CUTOFF_SINGLE_ENTITY_RE = re.compile(r"\b(?:1girl|1boy|solo)\b", re.IGNORECASE)
_CUTOFF_HAIR_ANCHOR_RE = re.compile(
    r"\b(?:hair|twintails|twin\s+tails|ponytail|side\s+ponytail|braids?|twin\s+braids|"
    r"drills?|twin\s+drills|curls?|ringlets|buns?|double\s+buns|hair\s+bun|bob\s+cut|hime\s+cut|ahoge)\b"
    r"|(?:髪|ツインテール|ポニーテール|三つ編み|お団子|ボブ)",
    re.IGNORECASE,
)
_CUTOFF_CHAR_SUBJ_CLAUSE_RE = re.compile(
    r"^(?:1girl|1boy|1other|"
    r"(?:on\s+the\s+(?:left|right|center|middle)\s+)?"
    r"(?:a|an|one|another|the\s+other|the\s+first|the\s+second|the\s+third|left|right)\s+"
    r"(?:anime\s+|young\s+|cute\s+|tall\s+|short\s+)?"
    r"(?:girl|boy|woman|man|lady|character|person|maid|shrine\s+maiden|miko|witch|princess|knight|schoolgirl|idol|nurse|nun)\b"
    r"|(?:one|the\s+other)\s+(?:has|with|wearing|in)\b"
    r"|(?:maid|shrine\s+maiden|miko|witch|princess|knight|schoolgirl)\b)",
    re.IGNORECASE,
)
_CUTOFF_SCENE_START_RE = re.compile(
    r"^(?:in\s+a|in\s+the|at\s+a|at\s+the|on\s+a|on\s+the\s+(?!left\b|right\b)|inside\s+a|under\s+a|"
    r"standing\s+(?:in|at|on|outdoors|indoors)|sitting\s+(?:in|at|on)|walking\s+(?:in|on)|"
    r"outdoors|indoors|background|simple\s+background|white\s+background|black\s+background|"
    r"sunny|sunlit|rainy|night|starry|cafe|park|bookstore|library|classroom|garden|street|stage|beach|forest|room)\b",
    re.IGNORECASE,
)
_GLOBAL_STYLE_META_CLAUSE_RE = re.compile(
    r"^(?:masterpiece|best\s+quality|amazing\s+quality|great\s+quality|high\s+quality|high\s+score|great\s+score|"
    r"very\s+aesthetic|aesthetic|absurdres|highres|newest|recent|safe|sfw|general|rating_\w+|source_\w+|score_\d+\w*|"
    r"anime|anime\s+style|anime\s+illustration|anime\s+coloring|cel\s+shading|2d|manga|illustration|official\s+art|key\s+visual|"
    r"upper\s+body|full\s+body|cowboy\s+shot|portrait|close-up|looking\s+at\s+viewer|depth\s+of\s+field|bokeh|"
    r"cinematic\s+lighting|dramatic\s+lighting|soft\s+lighting|warm\s+lighting|vibrant\s+colors|detailed\s+background)$",
    re.IGNORECASE,
)
_GARMENT_AND_SAFETY_RE = re.compile(
    r"\b(?:"
    r"safe|sfw|general|rating_safe|rating_general|modest|clothed|"
    r"shirts?|t-shirts?|blouses?|skirts?|dress|dresses|sundress|uniforms?|clothes|clothing|outfits?|costumes?|"
    r"jackets?|coats?|sweaters?|cardigans?|hoodies?|blazers?|vests?|aprons?|pants|trousers|shorts|jeans|"
    r"kimonos?|yukatas?|hakamas?|suits?|armors?|swimsuits?|swimwear|bikinis?|bras?|panties|underwear|leotards?|"
    r"bodysuits?|gowns?|robes?|tunics?|camisoles?|corsets?|tops?|bottoms?|slacks|leggings|tights|stockings|pantyhose|socks"
    r")\b",
    re.IGNORECASE,
)
_STYLE_SUBJECT_ANATOMY_RE = re.compile(
    r"\b(?:"
    r"masterpiece|best|amazing|great|quality|high|score|very|aesthetic|absurdres|highres|newest|"
    r"safe|sfw|general|anime|illustration|manga|2d|cel|shading|style|official|art|"
    r"score_\d+\w*|source_\w+|rating_\w*|"
    r"1girl|2girls|3girls|4girls|5girls|6girls|1boy|2boys|3boys|1other|solo|"
    r"girls?|boys?|woman|women|man|men|lady|ladies|person|people|characters?|friends?|sisters?"
    r")\b",
    re.IGNORECASE,
)
_NOUN_FILLER_STOP_RE = re.compile(
    r"\b(?:a|an|the|pure|bright|deep|dark|light|pale|vivid|soft|warm|cool|rich|pastel|neon|"
    r"very|extremely|holding|wearing|carrying|playing|with|in|on|of|and|or)\b",
    re.IGNORECASE,
)


def find_protected_garment_safety_token_indices(
    templated_prompt: str,
    offsets: Sequence[tuple[int, int]],
    start_char: int = 0,
    vstart: int = 0,
    vlen: int = 512,
) -> set[int]:
    """Return token indices corresponding to safety tags (`safe`, `general`) and clothing/garment
    coverage nouns (`shirt`, `skirt`, `dress`, `uniform`, ...) so cross-repulsion never strips clothing!"""
    spans = [
        (start_char + m.start(), start_char + m.end())
        for m in _GARMENT_AND_SAFETY_RE.finditer(templated_prompt[start_char:])
    ]
    if not spans:
        return set()
    return {ti for ti in char_spans_to_token_indices(offsets, spans) if vstart <= ti < vlen}


def find_neutral_style_subject_token_indices(
    templated_prompt: str,
    offsets: Sequence[tuple[int, int]],
    start_char: int = 0,
    vstart: int = 0,
    vlen: int = 512,
) -> set[int]:
    """Return token indices for anime/quality style tags, subject nouns (`1girl`, `girl`, `anime`),
    and shared anatomy nouns (`hair`, `eyes`, `face`) so cross-region repulsion NEVER negates `'anime'` or `'1girl'`
    (which would push Cosmos-based models like Anima toward photorealism!)."""
    spans = [
        (start_char + m.start(), start_char + m.end())
        for m in _STYLE_SUBJECT_ANATOMY_RE.finditer(templated_prompt[start_char:])
    ]
    if not spans:
        return set()
    return {ti for ti in char_spans_to_token_indices(offsets, spans) if vstart <= ti < vlen}


def parse_comma_cutoff_plan(
    prompt: str,
    tokenizer,
    chat_template: str = "{}",
    max_length: int = 512,
    arch: str = "anima",
    target_tokens: str = "",
    cutoff_mode: str = "auto",
    forge_sd_model: Any = None,
    thresholds: str | float | Sequence[float] | None = None,
) -> ParsedCommaCutoff:
    """Parse a plain comma-separated prompt into an SFW-safe & style-preserving automatic Cutoff plan:
      - `multi_entity_comma`: Handles `2girls`, `3girls`, `two girls`, `1girl ... 1girl`, `1boy ... 1girl`,
        role anchors (`maid ... shrine maiden`), character names before hair (`hatsune miku, cyan twintails`),
        and `drills`/`curls`/`buns`, while excluding leading & trailing global quality/style/scene clauses
        and keeping style/subject/anatomy tokens neutral (`w = 1.0`) across regions!
      - `self_spatial_clauses`: Extracts noun-anchored (`noun_indices` vs `target_indices`) color/pattern
        clauses for crisp 1-character multi-part Self-Spatial Auto-Cutoff!
      - `none`: <2 distinct target clauses -> bit-identical passthrough (L1 = 0.0000).
    """
    full_prompt = prompt or ""
    templated = chat_template.format(full_prompt) if "{}" in chat_template else full_prompt
    prefix_chars = templated.find(full_prompt) if "{}" in chat_template else 0
    if prefix_chars < 0:
        prefix_chars = 0

    forge_tok = tokenize_forge_model_with_offsets(
        forge_sd_model, templated, arch=arch, fallback_tok=tokenizer, chat_template=chat_template, max_length=max_length,
    )
    if forge_tok is not None:
        ids, offs, non_content = forge_tok
        vstart, vlen = (1, len(ids)) if arch == "unet" else (0, max(len(ids) - (1 if arch == "anima" else 0), 1))
    else:
        tok_res = _tokenize_with_offsets(tokenizer, templated, max_length=max_length)
        if tok_res is None:
            return ParsedCommaCutoff("none", [], [], max_length, 1 if arch == "unet" else 0)
        ids, offs = tok_res
        vstart, vlen, non_content = _resolve_prompt_token_bounds(
            ids, offs, prefix_chars=prefix_chars, prompt_len=len(full_prompt), arch=arch, tok_obj=tokenizer,
        )

    protected_set = find_protected_garment_safety_token_indices(
        templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen,
    )
    neutral_set = find_neutral_style_subject_token_indices(
        templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen,
    )

    # Custom target tokens (`sd-webui-cutoff` compatible!) or built-in EN+JA color/pattern vocabulary
    user_terms = [t.strip() for t in re.split(r"[,;\n]+", target_tokens or "") if t.strip()]
    if user_terms:
        pats = [
            (r"\b" + re.escape(t) + r"\b") if all(ord(ch) < 128 for ch in t) else re.escape(t)
            for t in sorted(user_terms, key=len, reverse=True)
        ]
        target_re = re.compile("(" + "|".join(pats) + ")", re.IGNORECASE)
    else:
        target_re = _CUTOFF_COLOR_RE

    # Split on ASCII `,`, Japanese `、` / `，`, AND line breaks `\r` / `\n`!
    raw_parts_with_spans: list[tuple[str, int, int]] = []
    for m_cl in re.finditer(r"[^,、，\r\n]+", full_prompt):
        seg_raw = m_cl.group(0)
        part = seg_raw.strip()
        if not part:
            continue
        lead = seg_raw.find(part)
        st_c = m_cl.start() + max(lead, 0)
        raw_parts_with_spans.append((part, st_c, st_c + len(part)))

    raw_clauses = []
    for part, start, end in raw_parts_with_spans:
        t_start, t_end = prefix_chars + start, prefix_chars + end
        a_idxs = [i for i in char_spans_to_token_indices(offs, [(t_start, t_end)]) if vstart <= i < vlen and i not in non_content]
        matches = list(target_re.finditer(part))
        c_spans = [(t_start + m.start(), t_start + m.end()) for m in matches]
        c_idxs = [
            i for i in char_spans_to_token_indices(offs, c_spans)
            if vstart <= i < vlen and i not in non_content and i not in protected_set and i not in neutral_set
        ]
        g_idxs = [i for i in a_idxs if i in protected_set]
        n_styl_idxs = [i for i in a_idxs if i in neutral_set]

        # Filler tokens inside the clause (e.g. `pure`, `holding`, `a`) excluded from object-head `noun_idxs`
        filler_spans = [(t_start + mf.start(), t_start + mf.end()) for mf in _NOUN_FILLER_STOP_RE.finditer(part)]
        filler_idxs = set(char_spans_to_token_indices(offs, filler_spans)) if filler_spans else set()
        c_set = set(c_idxs)
        # Keep head object nouns (like `hair`, `gothic dress`, `cape`, `crown`, `lantern`) while dropping bleeding colors & generic `1girl`/`anime` headers!
        header_meta_spans = [
            (t_start + mh.start(), t_start + mh.end())
            for mh in re.finditer(r"\b(?:masterpiece|best\s+quality|high\s+score|safe|1girl|1boy|2girls|3girls|solo|anime|illustration)\b", part, re.IGNORECASE)
        ]
        header_meta_idxs = set(char_spans_to_token_indices(offs, header_meta_spans)) if header_meta_spans else set()
        noun_idxs = [i for i in a_idxs if i not in c_set and i not in filler_idxs and i not in header_meta_idxs]
        if not noun_idxs:
            noun_idxs = [i for i in a_idxs if i not in c_set] or list(a_idxs)

        is_hair_acc = bool(re.search(r"\bhair\s+(?:ribbons?|ornaments?|bows?|clips?|pins?|bands?|ties?|accessories|flowers?)\b", part, re.IGNORECASE))
        is_meta = bool(_GLOBAL_STYLE_META_CLAUSE_RE.match(part))
        is_scene = bool(_CUTOFF_SCENE_START_RE.search(part))
        is_subj = bool(_CUTOFF_CHAR_SUBJ_CLAUSE_RE.search(part)) and not bool(_CUTOFF_MULTI_ENTITY_RE.search(part))
        raw_clauses.append({
            "text": part,
            "anchor_idxs": a_idxs,
            "target_idxs": c_idxs,
            "garment_idxs": g_idxs,
            "neutral_idxs": n_styl_idxs,
            "noun_idxs": noun_idxs,
            "color_key": matches[0].group(1).lower() if matches else "",
            "is_hair": bool(_CUTOFF_HAIR_ANCHOR_RE.search(part)) and not is_hair_acc,
            "is_subj": is_subj,
            "is_scene": is_scene,
            "is_meta": is_meta,
        })

    cm = (cutoff_mode or "auto").strip().lower()
    n_sing_tags = len(re.findall(r"\b(?:1girl|1boy|1other)\b", full_prompt, re.IGNORECASE))
    subj_indices = [i for i, c in enumerate(raw_clauses) if c["is_subj"]]
    hair_indices = [i for i, c in enumerate(raw_clauses) if c["is_hair"]]
    has_multi_ent = bool(_CUTOFF_MULTI_ENTITY_RE.search(full_prompt)) or (n_sing_tags >= 2) or (len(subj_indices) >= 2)
    has_solo_tag = bool(re.search(r"\bsolo\b", full_prompt, re.IGNORECASE))
    has_solo_only = (has_solo_tag or (n_sing_tags == 1 and len(subj_indices) <= 1)) and not has_multi_ent

    if cm != "self_spatial_clauses" and (cm == "multi_entity_comma" or (has_multi_ent and not has_solo_only)):
        # Choose cleanest character anchor boundaries:
        # 1) Explicit per-character subject/role anchors (`1girl ... 1girl`, `1boy ... 1girl`, `maid ... shrine maiden`, `one has ... the other`)
        # 2) Hair/hairstyle anchors (`red hair ... blue hair`, `cyan twintails ... red drills`), pulling in an immediately preceding character name if unanchored!
        if len(subj_indices) >= 2:
            anchor_starts = list(subj_indices)
        elif len(hair_indices) >= 2:
            anchor_starts = []
            for k, hi in enumerate(hair_indices):
                prev_end = hair_indices[k - 1] if k > 0 else -1
                cand = hi
                if (
                    hi - 1 > prev_end
                    and not raw_clauses[hi - 1]["is_meta"]
                    and not raw_clauses[hi - 1]["is_scene"]
                    and not raw_clauses[hi - 1]["target_idxs"]
                    and not raw_clauses[hi - 1]["garment_idxs"]
                    and not bool(_CUTOFF_MULTI_ENTITY_RE.search(raw_clauses[hi - 1]["text"]))
                    and raw_clauses[hi - 1]["text"].lower() not in ("and", "with")
                ):
                    # Preceding proper character name / role (e.g. `hatsune miku` before `cyan twintails`, `kasane teto` before `red drills`)
                    if k > 0 or hi - 1 > 0:
                        cand = hi - 1
                anchor_starts.append(cand)
        else:
            anchor_starts = []

        if len(anchor_starts) >= 2:
            clusters: list[tuple[str, list[int]]] = []
            for k, a_i in enumerate(anchor_starts):
                nxt = anchor_starts[k + 1] if k + 1 < len(anchor_starts) else len(raw_clauses)
                grp_toks: list[int] = []
                grp_texts: list[str] = []
                for j in range(a_i, nxt):
                    cl_j = raw_clauses[j]
                    # Never swallow trailing global style/quality meta tags (`anime, masterpiece, best quality`) or scene clauses!
                    if cl_j["is_meta"]:
                        continue
                    if j > a_i and cl_j["is_scene"] and not cl_j["garment_idxs"] and not cl_j["is_hair"]:
                        break
                    if cl_j["text"].lower() in ("and", "while", "next to", "beside"):
                        continue
                    grp_toks.extend(cl_j["anchor_idxs"])
                    grp_texts.append(cl_j["text"])
                uniq = sorted(set(grp_toks))
                if uniq:
                    clusters.append((", ".join(grp_texts), uniq))
            if len(clusters) >= 2:
                return ParsedCommaCutoff(
                    "multi_entity_comma", [], clusters, vlen, vstart,
                    protected_indices=sorted(protected_set),
                    neutral_indices=sorted(neutral_set),
                    non_content_indices=sorted(non_content),
                )

    th_list = parse_prompt_thresholds(thresholds, default_th=0.38)
    raw_elig = [c for c in raw_clauses if c["target_idxs"] and c["anchor_idxs"] and not c["is_meta"]]
    clauses = [
        CutoffClauseSpec(
            text=c["text"],
            anchor_indices=c["anchor_idxs"],
            target_indices=c["target_idxs"],
            color_key=c["color_key"],
            garment_indices=c["garment_idxs"],
            noun_indices=c["noun_idxs"],
            neutral_indices=c["neutral_idxs"],
            threshold=th_list[min(ci_idx, len(th_list) - 1)],
        )
        for ci_idx, c in enumerate(raw_elig)
    ]
    distinct_keys = {c.color_key for c in clauses}
    if len(clauses) >= 2 and len(distinct_keys) >= 2:
        return ParsedCommaCutoff(
            "self_spatial_clauses", clauses, [], vlen, vstart,
            protected_indices=sorted(protected_set),
            neutral_indices=sorted(neutral_set),
            non_content_indices=sorted(non_content),
        )

    return ParsedCommaCutoff(
        "none", [], [], vlen, vstart,
        protected_indices=sorted(protected_set),
        neutral_indices=sorted(neutral_set),
        non_content_indices=sorted(non_content),
    )


_SHARED_SUBPART_ANATOMY_RE = re.compile(
    r"\b(?:eyes?|face|skin|hands?|arms?|legs?|shoulders?|back|neck|chest|head|ears?|mouth|lips)\b",
    re.IGNORECASE,
)


def parse_break_cutoff_plan(
    clean_prompt: str,
    break_chunks: Sequence[str],
    tokenizer,
    chat_template: str = "{}",
    max_length: int = 512,
    arch: str = "anima",
    target_tokens: str = "",
    forge_sd_model: Any = None,
    thresholds: str | float | Sequence[float] | None = None,
    base_header_prompt: str = "",
    rp_target_chunks: Optional[dict[int, tuple[str, str]]] = None,
) -> ParsedCommaCutoff:
    """Unified Regional Prompter `Prompt` / `Prompt-EX` & Free-Pose `BREAK` Attention-Mask V-Gate Planner!

    Seamlessly supports BOTH:
      1. Classic Hako-Mikan Regional Prompter `Prompt` / `Prompt-EX` syntax (`prompt_ja.md`):
           `1girl, dress, belt, bag, hair, holding umbrella BREAK (red:1.5), belt BREAK glowing purple, umbrella.`
         Automatically detects trailing `<modifiers>, <target_word>` chunks, matches ALL occurrences of
         `<target_word>` across the base prompt + subprompt to extract a crisp Cross-Attention mask,
         and gates `<modifiers>` (colors, patterns, textures, or any concepts!) ONLY inside that mask!
      2. Free-Pose Entity / Character `BREAK` Chunks:
           `1girl, sitting with a cat and an owl BREAK 1girl, red hair, green witch hat, white dress BREAK cat, blue fur...`
         Automatically focuses each group's territory on its UNIQUE anchor nouns (excluding shared words
         like `1girl`, `hair`, `eyes`), and expands multi-character unique garments/props (`maid apron` /
         `cardigan` / `witch hat`) across each character's body while pairing sub-clause attributes cleanly!
    """
    full_prompt = clean_prompt or ""
    raw_list = list(break_chunks)
    kept_pairs = [(idx_orig, c.strip(" ,;\r\n")) for idx_orig, c in enumerate(raw_list) if c and c.strip(" ,;\r\n")]
    chunks_in = [c for _, c in kept_pairs]
    orig_idx_map = {ci_new: idx_orig for ci_new, (idx_orig, _) in enumerate(kept_pairs)}
    rp_map = dict(rp_target_chunks or {})
    if len(chunks_in) < 2 and not (len(chunks_in) == 1 and orig_idx_map.get(0, -1) in rp_map):
        return parse_comma_cutoff_plan(
            full_prompt, tokenizer, chat_template=chat_template, max_length=max_length,
            arch=arch, target_tokens=target_tokens, cutoff_mode="self_spatial_clauses",
            forge_sd_model=forge_sd_model, thresholds=thresholds,
        )

    templated = chat_template.format(full_prompt) if "{}" in chat_template else full_prompt
    prefix_chars = templated.find(full_prompt) if "{}" in chat_template else 0
    if prefix_chars < 0:
        prefix_chars = 0

    forge_tok = tokenize_forge_model_with_offsets(
        forge_sd_model, templated, arch=arch, fallback_tok=tokenizer, chat_template=chat_template, max_length=max_length,
    )
    if forge_tok is not None:
        ids, offs, non_content = forge_tok
        vstart, vlen = (1, len(ids)) if arch == "unet" else (0, max(len(ids) - (1 if arch == "anima" else 0), 1))
    else:
        tok_res = _tokenize_with_offsets(tokenizer, templated, max_length=max_length)
        if tok_res is None:
            return ParsedCommaCutoff("none", [], [], max_length, 1 if arch == "unet" else 0)
        ids, offs = tok_res
        vstart, vlen, non_content = _resolve_prompt_token_bounds(
            ids, offs, prefix_chars=prefix_chars, prompt_len=len(full_prompt), arch=arch, tok_obj=tokenizer,
        )

    protected_set = find_protected_garment_safety_token_indices(
        templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen,
    )
    neutral_set = find_neutral_style_subject_token_indices(
        templated, offs, start_char=prefix_chars, vstart=vstart, vlen=vlen,
    )
    subpart_spans = [
        (prefix_chars + ms.start(), prefix_chars + ms.end())
        for ms in _SHARED_SUBPART_ANATOMY_RE.finditer(templated[prefix_chars:])
    ]
    subpart_set = {ti for ti in char_spans_to_token_indices(offs, subpart_spans) if vstart <= ti < vlen} if subpart_spans else set()

    user_terms = [t.strip() for t in re.split(r"[,;\n]+", target_tokens or "") if t.strip()]
    if user_terms:
        pats = [
            (r"\b" + re.escape(t) + r"\b") if all(ord(ch) < 128 for ch in t) else re.escape(t)
            for t in sorted(user_terms, key=len, reverse=True)
        ]
        target_re = re.compile("(" + "|".join(pats) + ")", re.IGNORECASE)
    else:
        target_re = _CUTOFF_COLOR_RE

    _BREAK_ACCESSORY_RE = re.compile(
        r"\b(?:glasses|sunglasses|eyeglasses|goggles|monocle|hat|witch\s+hat|pointed\s+hat|crown|tiara|halo|"
        r"ribbons?|hair\s+ribbons?|bows?|choker|necklace|scarf|earrings?|headphones|umbrella|parasol|"
        r"guitar|violin|sword|katana|staff|wand|lantern|book|shield|tail|horns?)\b",
        re.IGNORECASE,
    )

    chunk_char_spans = find_phrase_char_spans(templated, chunks_in, start_offset=prefix_chars)
    base_context_str = f"{base_header_prompt}, {chunks_in[0]}" if base_header_prompt else chunks_in[0]
    prompt_slice = templated[prefix_chars:]

    def _find_all_word_occurrence_tokens(word_phrase: str) -> list[int]:
        wp = word_phrase.strip(" .,;!?")
        if not wp:
            return []
        pat = (r"\b" + re.escape(wp) + r"\b") if all(ord(ch) < 128 for ch in wp) else re.escape(wp)
        spans = [(prefix_chars + m.start(), prefix_chars + m.end()) for m in re.finditer(pat, prompt_slice, re.IGNORECASE)]
        if not spans and " " in wp:
            head_w = wp.split()[-1]
            pat_h = (r"\b" + re.escape(head_w) + r"\b") if all(ord(ch) < 128 for ch in head_w) else re.escape(head_w)
            spans = [(prefix_chars + m.start(), prefix_chars + m.end()) for m in re.finditer(pat_h, prompt_slice, re.IGNORECASE)]
        return [i for i in char_spans_to_token_indices(offs, spans) if vstart <= i < vlen and i not in non_content]

    # Parse sub-clauses inside each `BREAK` chunk (detecting Classic RP `<modifiers>, <target_word>` chunks too!)
    parsed_chunks: list[dict[str, Any]] = []
    for ci, sp_list in enumerate(chunk_char_spans):
        if not sp_list:
            continue
        ch_s, ch_e = sp_list[0][0], sp_list[-1][1]
        ch_str = templated[ch_s:ch_e]
        raw_comma_parts: list[tuple[str, int, int]] = []
        for m_cl in re.finditer(r"[^,、，\r\n]+", ch_str):
            seg_raw = m_cl.group(0)
            part = seg_raw.strip()
            if not part:
                continue
            lead = seg_raw.find(part)
            t_s = ch_s + m_cl.start() + max(lead, 0)
            raw_comma_parts.append((part, t_s, t_s + len(part)))

        # Check Classic Hako-Mikan RP `Prompt` / `Prompt-EX` `<modifiers>, <target_word>` format:
        #   Path A: Pre-fused by `parse_regional_prompter_and_negpip` (`rp_target_chunks[orig_ri] = (mod_str, target_str)`)
        #   Path B: Direct unfused `<modifiers>, <target_word>` chunk passed straight to `parse_break_cutoff_plan`
        orig_ri = orig_idx_map.get(ci, ci)
        if orig_ri in rp_map:
            mod_str_rp, last_clean_rp = rp_map[orig_ri]
            rp_noun_all = _find_all_word_occurrence_tokens(last_clean_rp)
            m_pos = ch_str.lower().find(mod_str_rp.lower())
            mod_sp = [(ch_s + m_pos, ch_s + m_pos + len(mod_str_rp))] if m_pos >= 0 else [(ch_s, max(ch_s, ch_e - len(last_clean_rp)))]
            mod_raw_toks = [i for i in char_spans_to_token_indices(offs, mod_sp) if vstart <= i < vlen and i not in non_content]
            f_sp = [(mod_sp[0][0] + mf.start(), mod_sp[0][0] + mf.end()) for mf in _NOUN_FILLER_STOP_RE.finditer(templated[mod_sp[0][0]:mod_sp[0][1]])]
            mod_fillers = set(char_spans_to_token_indices(offs, f_sp)) if f_sp else set()
            c_sp_rp = [(mod_sp[0][0] + mc.start(), mod_sp[0][0] + mc.end()) for mc in target_re.finditer(templated[mod_sp[0][0]:mod_sp[0][1]])]
            rp_col_set = set(char_spans_to_token_indices(offs, c_sp_rp)) if c_sp_rp else set()
            rp_mod_toks = [
                i for i in mod_raw_toks
                if i not in protected_set and i not in neutral_set and (i not in mod_fillers or i in rp_col_set) and i not in set(rp_noun_all)
            ]
            if not rp_mod_toks:
                rp_mod_toks = [i for i in mod_raw_toks if i not in protected_set and i not in neutral_set and i not in set(rp_noun_all)]
            if rp_noun_all and rp_mod_toks:
                col_m = target_re.search(mod_str_rp)
                ckey = col_m.group(1).lower() if col_m else f"__rp_{last_clean_rp.lower()}_{ci}"
                parsed_chunks.append({
                    "raw_idx": ci,
                    "raw_text": ch_str,
                    "is_rp_target_syntax": True,
                    "has_color_attr": True,
                    "has_specific_attr": True,
                    "sub_clauses": [{
                        "text": ch_str.strip(),
                        "anchor_idxs": sorted(set(mod_raw_toks + rp_noun_all)),
                        "target_idxs": rp_mod_toks,
                        "garment_idxs": [i for i in (mod_raw_toks + rp_noun_all) if i in protected_set],
                        "neutral_idxs": [i for i in (mod_raw_toks + rp_noun_all) if i in neutral_set],
                        "noun_idxs": rp_noun_all,
                        "color_key": ckey,
                        "is_scene": False,
                        "terr_idxs": rp_noun_all,
                    }],
                })
                continue

        if (ci >= 1 or bool(base_header_prompt)) and len(raw_comma_parts) >= 2:
            last_txt_raw, last_s, last_e = raw_comma_parts[-1]
            last_clean = last_txt_raw.strip(" .!?")
            n_words_last = len(last_clean.split())
            is_last_meta = bool(_GLOBAL_STYLE_META_CLAUSE_RE.match(last_clean)) or bool(
                re.fullmatch(r"(?:1girl|1boy|1other|2girls|3girls|solo)", last_clean, re.IGNORECASE)
            )
            last_has_color = bool(target_re.search(last_clean))
            if last_clean and 1 <= n_words_last <= 3 and not is_last_meta and not last_has_color:
                pat_last = (r"\b" + re.escape(last_clean) + r"\b") if all(ord(ch) < 128 for ch in last_clean) else re.escape(last_clean)
                in_base_hdr = bool(re.search(pat_last, base_context_str, re.IGNORECASE)) if (ci >= 1 or base_header_prompt) else False
                earlier_txts = [p_t for p_t, _, _ in raw_comma_parts[:-1]]
                earlier_have_subj_or_gar = any(
                    bool(re.search(r"\b(?:1girl|1boy|2girls|3girls)\b", ep, re.IGNORECASE))
                    or bool(_CUTOFF_HAIR_ANCHOR_RE.search(ep))
                    or bool(_OVERVIEW_CLOTHING_CHECK_RE.search(ep))
                    for ep in earlier_txts
                )
                if not earlier_have_subj_or_gar and (in_base_hdr or any(bool(target_re.search(ep)) for ep in earlier_txts)):
                    is_rp_target_syntax = True
                    rp_noun_all = _find_all_word_occurrence_tokens(last_clean)
                    if not rp_noun_all:
                        rp_noun_all = [i for i in char_spans_to_token_indices(offs, [(last_s, last_e)]) if vstart <= i < vlen and i not in non_content]
                    mod_spans = [(ms_a, ms_b) for _, ms_a, ms_b in raw_comma_parts[:-1]]
                    mod_raw_toks = [i for i in char_spans_to_token_indices(offs, mod_spans) if vstart <= i < vlen and i not in non_content]
                    mod_fillers: set[int] = set()
                    for p_t, ms_a, _ in raw_comma_parts[:-1]:
                        f_sp = [(ms_a + mf.start(), ms_a + mf.end()) for mf in _NOUN_FILLER_STOP_RE.finditer(p_t)]
                        if f_sp:
                            mod_fillers.update(char_spans_to_token_indices(offs, f_sp))
                    rp_mod_toks = [
                        i for i in mod_raw_toks
                        if i not in protected_set and i not in neutral_set and i not in mod_fillers and i not in set(rp_noun_all)
                    ]
                    if rp_noun_all and rp_mod_toks:
                        col_m = target_re.search(" ".join(earlier_txts))
                        ckey = col_m.group(1).lower() if col_m else f"__rp_{last_clean.lower()}_{ci}"
                        parsed_chunks.append({
                            "raw_idx": ci,
                            "raw_text": ch_str,
                            "is_rp_target_syntax": True,
                            "has_color_attr": True,
                            "has_specific_attr": True,
                            "sub_clauses": [{
                                "text": ch_str.strip(),
                                "anchor_idxs": sorted(set(mod_raw_toks + rp_noun_all)),
                                "target_idxs": rp_mod_toks,
                                "garment_idxs": [i for i in (mod_raw_toks + rp_noun_all) if i in protected_set],
                                "neutral_idxs": [i for i in (mod_raw_toks + rp_noun_all) if i in neutral_set],
                                "noun_idxs": rp_noun_all,
                                "color_key": ckey,
                                "is_scene": False,
                                "terr_idxs": rp_noun_all,
                            }],
                        })
                        continue

        sub_clauses: list[dict[str, Any]] = []
        has_specific_attr = False
        has_color_attr = False

        for part, t_start, t_end in raw_comma_parts:
            is_meta = bool(_GLOBAL_STYLE_META_CLAUSE_RE.match(part))
            is_multi_cnt = bool(_CUTOFF_MULTI_ENTITY_RE.fullmatch(part.strip()))
            is_pure_single_cnt = bool(re.fullmatch(r"(?:1girl|1boy|1other|solo)", part.strip(), re.IGNORECASE))
            if is_meta or is_multi_cnt or is_pure_single_cnt:
                continue

            a_idxs = [i for i in char_spans_to_token_indices(offs, [(t_start, t_end)]) if vstart <= i < vlen and i not in non_content]
            if not a_idxs:
                continue
            matches = list(target_re.finditer(part))
            c_spans = [(t_start + m.start(), t_start + m.end()) for m in matches]
            c_idxs = [
                i for i in char_spans_to_token_indices(offs, c_spans)
                if vstart <= i < vlen and i not in non_content and i not in protected_set and i not in neutral_set
            ]
            if c_idxs:
                has_color_attr = True
            g_idxs = [i for i in a_idxs if i in protected_set]
            n_styl_idxs = [i for i in a_idxs if i in neutral_set]

            filler_spans = [(t_start + mf.start(), t_start + mf.end()) for mf in _NOUN_FILLER_STOP_RE.finditer(part)]
            filler_idxs = set(char_spans_to_token_indices(offs, filler_spans)) if filler_spans else set()
            header_meta_spans = [
                (t_start + mh.start(), t_start + mh.end())
                for mh in re.finditer(r"\b(?:masterpiece|best\s+quality|high\s+score|safe|1girl|1boy|2girls|3girls|solo|anime|illustration)\b", part, re.IGNORECASE)
            ]
            header_meta_idxs = set(char_spans_to_token_indices(offs, header_meta_spans)) if header_meta_spans else set()
            c_set = set(c_idxs)
            noun_idxs = [i for i in a_idxs if i not in c_set and i not in filler_idxs and i not in header_meta_idxs]
            if not noun_idxs:
                noun_idxs = [i for i in a_idxs if i not in c_set] or list(a_idxs)

            is_scene = bool(_CUTOFF_SCENE_START_RE.search(part)) and not bool(c_idxs) and not bool(g_idxs) and not bool(_CUTOFF_HAIR_ANCHOR_RE.search(part))
            if c_idxs or g_idxs or bool(_CUTOFF_HAIR_ANCHOR_RE.search(part)):
                has_specific_attr = True

            color_key = matches[0].group(1).lower() if matches else ""
            if not c_idxs and not user_terms and not is_scene:
                acc_matches = list(_BREAK_ACCESSORY_RE.finditer(part))
                if acc_matches:
                    acc_spans = [(t_start + ma.start(), t_start + ma.end()) for ma in acc_matches]
                    acc_idxs = [
                        i for i in char_spans_to_token_indices(offs, acc_spans)
                        if vstart <= i < vlen and i not in non_content and i not in protected_set and i not in neutral_set and i not in subpart_set
                    ]
                    if acc_idxs:
                        c_idxs = acc_idxs
                        color_key = f"__acc_{acc_matches[0].group(0).lower().replace(' ', '_')}"

            terr_primary = [
                i for i in a_idxs
                if i not in filler_idxs and i not in header_meta_idxs and i not in neutral_set and i not in subpart_set
            ]

            sub_clauses.append({
                "text": part,
                "anchor_idxs": a_idxs,
                "target_idxs": c_idxs,
                "garment_idxs": g_idxs,
                "neutral_idxs": n_styl_idxs,
                "noun_idxs": noun_idxs,
                "color_key": color_key,
                "is_scene": is_scene,
                "terr_idxs": terr_primary,
            })

        parsed_chunks.append({
            "raw_idx": ci,
            "raw_text": ch_str,
            "is_rp_target_syntax": False,
            "sub_clauses": sub_clauses,
            "has_specific_attr": has_specific_attr,
            "has_color_attr": has_color_attr,
        })

    # Peel Chunk 0 as Shared Base / Scene Overview Header whenever:
    #  (a) `parsed_chunks[1:]` are all Classic RP `<modifiers>, <target_word>` subprompts (works for 1+ BREAK targets,
    #      even when Chunk 0 contains base colors like `white dress` or `blue sky`!), OR
    #  (b) Chunk 0 (`len >= 3`) is a pose/scene overview header without hair or clothing nouns
    #      (e.g. `1girl, sitting in a cozy magic study with a cat on her lap and an owl perched on a wooden desk`), OR
    #  (c) Chunk 0 (`len >= 3`) is an uncolored RP Base Prompt (`1girl, dress, belt, bag, hair, umbrella`) followed by >= 2 colored chunks!
    peeled_base_hdr = bool(base_header_prompt)
    if len(parsed_chunks) >= 2:
        c0_p = parsed_chunks[0]
        all_rest_rp = (not c0_p.get("is_rp_target_syntax", False)) and all(
            pc.get("is_rp_target_syntax", False) for pc in parsed_chunks[1:]
        )
        if all_rest_rp:
            parsed_chunks = parsed_chunks[1:]
            peeled_base_hdr = True
        elif len(parsed_chunks) >= 3:
            c0_txt = c0_p["raw_text"]
            c0_is_scene_overview = (
                not c0_p.get("is_rp_target_syntax", False)
                and not bool(_CUTOFF_HAIR_ANCHOR_RE.search(c0_txt))
                and not bool(_OVERVIEW_CLOTHING_CHECK_RE.search(c0_txt))
            )
            rest_colored = sum(1 for pc in parsed_chunks[1:] if pc["has_color_attr"] or pc.get("is_rp_target_syntax", False))
            rest_specific = sum(1 for pc in parsed_chunks[1:] if pc["has_specific_attr"] or pc["has_color_attr"])
            if (
                (c0_is_scene_overview and rest_specific >= 2)
                or (not c0_p["has_specific_attr"])
                or (not c0_p["has_color_attr"] and rest_colored >= 2)
            ):
                parsed_chunks = parsed_chunks[1:]
                peeled_base_hdr = True

    # Decode token strings once so we can isolate UNIQUE anchor nouns per BREAK group and pair repeated carrier nouns (`hair`)!
    tok_obj_dec = forge_sd_model.text_processing_engine_qwen.t5_tokenizer if (
        arch == "anima" and forge_sd_model is not None and hasattr(getattr(forge_sd_model, "text_processing_engine_qwen", None), "t5_tokenizer")
    ) else tokenizer
    tok_words: dict[int, str] = {}
    word_to_all_idxs: dict[str, list[int]] = {}
    for idx_t in range(vstart, min(len(ids), vlen)):
        if idx_t in non_content:
            continue
        w_norm = _decode_single_token(tok_obj_dec, int(ids[idx_t])).replace("</w>", "").replace("▁", "").strip().lower()
        tok_words[idx_t] = w_norm
        if w_norm and any(ch.isalnum() for ch in w_norm):
            word_to_all_idxs.setdefault(w_norm, []).append(idx_t)

    # First collect candidate noun-only territory tokens per active group
    active_group_entries: list[dict[str, Any]] = []
    for pch in parsed_chunks:
        subs = [sc for sc in pch["sub_clauses"] if not sc["is_scene"] or len(pch["sub_clauses"]) == 1]
        if not subs:
            continue
        grp_target_union = {i for sc in subs for i in sc["target_idxs"]}
        terr_nouns = sorted({i for sc in subs for i in sc["terr_idxs"] if i not in grp_target_union})
        if not terr_nouns:
            terr_nouns = sorted({i for sc in subs for i in sc["terr_idxs"]})
        if not terr_nouns:
            terr_nouns = sorted({i for sc in subs for i in sc["noun_idxs"]})
        active_group_entries.append({
            "pch": pch,
            "subs": subs,
            "terr_nouns": terr_nouns,
            "has_human_hair": bool(
                re.search(r"\b(?:1girl|1boy|girl|boy|woman|man)\b", pch["raw_text"], re.IGNORECASE)
                and _CUTOFF_HAIR_ANCHOR_RE.search(pch["raw_text"])
            ) and not pch.get("is_rp_target_syntax", False),
        })

    word_grp_freq: Counter[str] = Counter()
    for ge in active_group_entries:
        seen_w = {tok_words.get(i, "") for i in ge["terr_nouns"] if tok_words.get(i, "")}
        for w_s in seen_w:
            word_grp_freq[w_s] += 1

    unique_terr_per_grp: list[list[int]] = []
    for ge in active_group_entries:
        if ge["pch"].get("is_rp_target_syntax", False):
            unique_terr_per_grp.append(ge["terr_nouns"])
        else:
            u_ns = [i for i in ge["terr_nouns"] if word_grp_freq[tok_words.get(i, "")] == 1]
            unique_terr_per_grp.append(u_ns)

    n_human_hair_grps = sum(1 for ge in active_group_entries if ge["has_human_hair"])
    use_body_expand = (
        len(active_group_entries) >= 2
        and n_human_hair_grps >= 2
        and all(bool(ut) for ut in unique_terr_per_grp)
    )

    th_list = parse_prompt_thresholds(thresholds, default_th=0.38)
    out_clauses: list[CutoffClauseSpec] = []
    grp_counter = 0
    for ge, u_terr in zip(active_group_entries, unique_terr_per_grp):
        subs = ge["subs"]
        if use_body_expand and u_terr:
            eff_terr = u_terr
        else:
            eff_terr = list(ge["terr_nouns"])
            # When an overview header was peeled (e.g. `with a cat on her lap and an owl perched on a wooden desk`),
            # include base-header occurrences of any concrete entity head noun unique to this BREAK group (`cat`, `owl`, `dragon`)
            # so spatial pose tokens in the overview header reinforce this entity's attention mask without pulling in scene words (`magic study`)!
            if peeled_base_hdr and not ge["pch"].get("is_rp_target_syntax", False):
                _ENT_HEAD_RE = re.compile(
                    r"^(?:cat|kitten|dog|puppy|owl|bird|raven|crow|eagle|dragon|wyvern|wolf|fox|rabbit|bunny|horse|unicorn|"
                    r"deer|bear|lion|tiger|phoenix|fairy|pixie|slime|ghost|demon|angel|robot|mecha|golem|knight|witch|maid|miko)$",
                    re.IGNORECASE,
                )
                for ni in list(ge["terr_nouns"]):
                    wn = tok_words.get(ni, "")
                    if _ENT_HEAD_RE.match(wn) and word_grp_freq[wn] == 1:
                        for sib in word_to_all_idxs.get(wn, ()):
                            if sib not in eff_terr and sib not in neutral_set:
                                eff_terr.append(sib)
                eff_terr = sorted(eff_terr)
        th_grp = th_list[min(grp_counter, len(th_list) - 1)]
        chunk_specs: list[CutoffClauseSpec] = []
        for sc in subs:
            if sc["target_idxs"]:
                c_tset = set(sc["target_idxs"])
                base_cars = [i for i in sc["noun_idxs"] if i not in c_tset]
                sib_cars: list[int] = []
                if use_body_expand:
                    for ni in base_cars:
                        for sib in word_to_all_idxs.get(tok_words.get(ni, ""), [ni]):
                            if sib not in sib_cars:
                                sib_cars.append(sib)
                chunk_specs.append(CutoffClauseSpec(
                    text=sc["text"],
                    anchor_indices=sc["anchor_idxs"],
                    target_indices=sc["target_idxs"],
                    color_key=sc["color_key"],
                    garment_indices=sc["garment_idxs"],
                    noun_indices=sc["noun_idxs"],
                    neutral_indices=sc["neutral_idxs"],
                    group_id=grp_counter,
                    group_territory_indices=eff_terr,
                    threshold=th_grp,
                    body_expand_group=use_body_expand,
                    carrier_sibling_indices=sib_cars,
                ))
        if not chunk_specs and eff_terr:
            sc0 = subs[0]
            fallback_t = [i for i in eff_terr if i not in protected_set and i not in neutral_set]
            chunk_specs.append(CutoffClauseSpec(
                text=sc0["text"],
                anchor_indices=eff_terr,
                target_indices=fallback_t,
                color_key=f"__grp_{grp_counter}",
                garment_indices=[i for i in eff_terr if i in protected_set],
                noun_indices=eff_terr,
                neutral_indices=[i for i in eff_terr if i in neutral_set],
                group_id=grp_counter,
                group_territory_indices=eff_terr,
                threshold=th_grp,
                body_expand_group=use_body_expand,
            ))
        if chunk_specs:
            out_clauses.extend(chunk_specs)
            grp_counter += 1

    has_any_rp_target = any(ge["pch"].get("is_rp_target_syntax", False) for ge in active_group_entries)
    if (grp_counter >= 2 and len(out_clauses) >= 2) or (has_any_rp_target and grp_counter >= 1 and len(out_clauses) >= 1):
        return ParsedCommaCutoff(
            "break_chunks", out_clauses, [], vlen, vstart,
            protected_indices=sorted(protected_set),
            neutral_indices=sorted(neutral_set),
            non_content_indices=sorted(non_content),
        )

    return parse_comma_cutoff_plan(
        full_prompt, tokenizer, chat_template=chat_template, max_length=max_length,
        arch=arch, target_tokens=target_tokens, cutoff_mode="self_spatial_clauses",
        forge_sd_model=forge_sd_model,
    )


_MU_KEEP_CACHE: dict[tuple, tuple[int, ...]] = {}
_BLEND_FIELD_CACHE: dict[tuple, tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
_SELF_SPATIAL_PLAN_CACHE: dict[tuple, dict[str, Any]] = {}
_MULTI_REG_PLAN_CACHE: dict[tuple, dict[str, Any]] = {}


def _resolve_mu_keep_tuple(
    vs: int,
    vl: int,
    steered_tuple: tuple[int, ...],
    neg_like_tuple: tuple[int, ...],
    nc_tuple: tuple[int, ...],
    min_shared_content: int = 3,
) -> tuple[int, ...]:
    key = (vs, vl, steered_tuple, neg_like_tuple, nc_tuple, min_shared_content)
    cached = _MU_KEEP_CACHE.get(key, None)
    if cached is not None:
        return cached
    nc_s = set(nc_tuple)
    neg_s = set(neg_like_tuple)
    st_s = set(steered_tuple)
    sh = [i for i in range(vs, vl) if i not in nc_s and i not in neg_s and i not in st_s]
    if len(sh) >= min_shared_content:
        res = tuple(sh)
    else:
        cp = [i for i in range(vs, vl) if i not in nc_s and i not in neg_s]
        res = tuple(cp) if cp else tuple(range(vs, max(vl, vs + 1)))
    if len(_MU_KEEP_CACHE) > 256:
        _MU_KEEP_CACHE.clear()
    _MU_KEEP_CACHE[key] = res
    return res


def _get_cached_spatial_blend_fields(
    masks: Sequence[torch.Tensor],
    h_tok: int,
    w_tok: int,
    bg_mode: str,
    feather: int,
    tau: float,
    device: torch.device,
    dtype: torch.dtype,
    auto_lr_no_masks: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if auto_lr_no_masks:
        m_sig: tuple = ("auto_lr", len(masks))
    else:
        m_sig = tuple((id(m), tuple(m.shape), int(m.data_ptr())) for m in masks)
    key = (m_sig, int(h_tok), int(w_tok), str(bg_mode), int(feather), round(float(tau), 6), str(device), str(dtype))
    hit = _BLEND_FIELD_CACHE.get(key, None)
    if hit is not None:
        return hit[0], hit[1]
    bf, bgf = build_spatial_blend_fields(
        masks, h_tok, w_tok, bg_mode=bg_mode, feather=feather, tau=tau, device=device, dtype=dtype,
    )
    if len(_BLEND_FIELD_CACHE) > 64:
        _BLEND_FIELD_CACHE.clear()
    # Store strong refs to `masks` alongside cached tensors so `id(m)` / `data_ptr()` can never be recycled while cached!
    _BLEND_FIELD_CACHE[key] = (bf, bgf, tuple(masks))  # type: ignore[assignment]
    return bf, bgf


def _compute_safe_mu_shared(
    vf_txt: torch.Tensor,                     # [B_c, H, vl, D] float32
    vs: int,
    vl: int,
    steered_indices: set[int],
    neg_like_indices: set[int],
    non_content_indices: Optional[Sequence[int]] = None,
    min_shared_content: int = 3,
) -> torch.Tensor:
    """Zero-sync punctuation-free & EOS-free semantic baseline `mu_shared` `[B_c, H, 1, D]`.
    Computes keep-indices purely on CPU with caching — ZERO `torch.nonzero` GPU pipeline stalls!"""
    nc_t = tuple(sorted({int(i) for i in (non_content_indices or []) if 0 <= int(i) < vl}))
    st_t = tuple(sorted(i for i in steered_indices if 0 <= i < vl))
    ng_t = tuple(sorted(i for i in neg_like_indices if 0 <= i < vl))
    keep_t = _resolve_mu_keep_tuple(vs, vl, st_t, ng_t, nc_t, min_shared_content=min_shared_content)
    keep_idx = torch.tensor(keep_t, dtype=torch.long, device=vf_txt.device)
    return vf_txt.index_select(2, keep_idx).mean(dim=2, keepdim=True)


def _get_compiled_self_spatial_plan(
    clauses: Sequence[CutoffClauseSpec],
    vl: int,
    vs: int,
    repel_scope: str,
    gw_clean: dict[int, float],
    neg_set: set[int],
    non_content_indices: Optional[Sequence[int]],
    device: torch.device,
) -> dict[str, Any]:
    c_sig = tuple(
        (
            c.color_key,
            tuple(c.target_indices),
            tuple(c.anchor_indices),
            tuple(getattr(c, "noun_indices", ()) or ()),
            tuple(getattr(c, "garment_indices", ()) or ()),
            tuple(getattr(c, "neutral_indices", ()) or ()),
            int(getattr(c, "group_id", -1)),
            tuple(getattr(c, "group_territory_indices", ()) or ()),
            round(float(getattr(c, "threshold", 0.38)), 4),
            bool(getattr(c, "body_expand_group", False)),
            tuple(getattr(c, "carrier_sibling_indices", ()) or ()),
        )
        for c in clauses
    )
    gw_sig = tuple(sorted(gw_clean.items()))
    neg_sig = tuple(sorted(neg_set))
    nc_sig = tuple(sorted({int(i) for i in (non_content_indices or []) if 0 <= int(i) < vl}))
    key = (c_sig, vl, vs, repel_scope, gw_sig, neg_sig, nc_sig, str(device))
    hit = _SELF_SPATIAL_PLAN_CACHE.get(key, None)
    if hit is not None:
        return hit

    G = len(clauses)
    garment_all = {int(i) for c in clauses for i in getattr(c, "garment_indices", []) if 0 <= int(i) < vl}
    neutral_all = {int(i) for c in clauses for i in getattr(c, "neutral_indices", []) if 0 <= int(i) < vl}
    if repel_scope == "color_only":
        steered_for_mu = {int(i) for c in clauses for i in c.target_indices if 0 <= int(i) < vl}
    else:
        steered_for_mu = {
            int(i) for c in clauses for i in c.anchor_indices
            if 0 <= int(i) < vl and int(i) not in garment_all and int(i) not in neutral_all
        }
    neg_like = neg_set | {i for i, wv in gw_clean.items() if wv <= 0.0}
    keep_t = _resolve_mu_keep_tuple(
        vs, vl,
        tuple(sorted(steered_for_mu | set(gw_clean.keys()))),
        tuple(sorted(neg_like)),
        nc_sig,
    )
    mu_keep_idx = torch.tensor(keep_t, dtype=torch.long, device=device)

    # Noun projection matrix W_noun [vl, G] + carrier noun lists + per-clause threshold [G, 1]
    w_noun_cpu = torch.zeros((vl, max(G, 1)), dtype=torch.float32)
    clause_noun_lists: list[list[int]] = []
    clause_carrier_lists: list[list[int]] = []
    th_clause_cpu = torch.zeros((max(G, 1), 1), dtype=torch.float32)
    body_expand = any(bool(getattr(c, "body_expand_group", False)) for c in clauses)
    for gi, c in enumerate(clauses):
        th_clause_cpu[gi, 0] = float(min(max(float(getattr(c, "threshold", 0.38)), 0.05), 0.92))
        raw_n = getattr(c, "noun_indices", None)
        n_idx = [int(i) for i in (raw_n if raw_n else c.anchor_indices) if 0 <= int(i) < vl]
        if not n_idx:
            n_idx = [int(i) for i in c.anchor_indices if 0 <= int(i) < vl]
        clause_noun_lists.append(n_idx)
        if n_idx:
            inv_n = 1.0 / float(len(n_idx))
            for ni in n_idx:
                w_noun_cpu[ni, gi] += inv_n
        sib_c = [int(i) for i in (getattr(c, "carrier_sibling_indices", None) or []) if 0 <= int(i) < vl]
        clause_carrier_lists.append(sib_c if (body_expand and sib_c) else n_idx)

    same_color_cpu = torch.zeros((max(G, 1), max(G, 1)), dtype=torch.float32)
    for i in range(G):
        gi_grp = int(getattr(clauses[i], "group_id", -1))
        for j in range(G):
            gj_grp = int(getattr(clauses[j], "group_id", -1))
            if (
                i == j
                or (gi_grp >= 0 and gi_grp == gj_grp)
                or (clauses[i].color_key and clauses[i].color_key == clauses[j].color_key)
            ):
                same_color_cpu[i, j] = 1.0

    # Two-level explicit `BREAK` / Regional Prompter `Prompt` & `Prompt-EX` group compilation (`group_id >= 0`)
    raw_gids = [int(getattr(c, "group_id", -1)) for c in clauses]
    uniq_gids = sorted({g for g in raw_gids if g >= 0})
    has_break_groups = len(uniq_gids) >= 1 and all(g >= 0 for g in raw_gids)
    B_grp = len(uniq_gids) if has_break_groups else 0
    if has_break_groups:
        gid_map = {g: bi for bi, g in enumerate(uniq_gids)}
        w_grp_cpu = torch.zeros((vl, B_grp), dtype=torch.float32)
        g_of_clause_cpu = torch.zeros((G, B_grp), dtype=torch.float32)
        th_grp_cpu = torch.full((B_grp, 1), 0.38, dtype=torch.float32)
        grp_colors: list[set[str]] = [set() for _ in range(B_grp)]
        grp_nouns: list[set[int]] = [set() for _ in range(B_grp)]
        grp_attrs: list[set[int]] = [set() for _ in range(B_grp)]
        for ci, c in enumerate(clauses):
            bi = gid_map[int(getattr(c, "group_id", 0))]
            g_of_clause_cpu[ci, bi] = 1.0
            th_grp_cpu[bi, 0] = float(min(max(float(getattr(c, "threshold", 0.38)), 0.05), 0.92))
            if c.color_key:
                grp_colors[bi].add(c.color_key)
            t_set_c = {int(i) for i in c.target_indices if 0 <= int(i) < vl}
            grp_attrs[bi].update(t_set_c)
            g_terr = [int(i) for i in (getattr(c, "group_territory_indices", None) or c.anchor_indices) if 0 <= int(i) < vl]
            for ti in g_terr:
                if ti not in t_set_c:
                    grp_nouns[bi].add(ti)
                else:
                    grp_attrs[bi].add(ti)
        for bi in range(B_grp):
            for ni in grp_nouns[bi]:
                w_grp_cpu[ni, bi] = 1.0
            if not grp_nouns[bi]:
                for ai in grp_attrs[bi]:
                    w_grp_cpu[ai, bi] = 1.0
            col_s = float(w_grp_cpu[:, bi].sum().item())
            if col_s > 1e-6:
                w_grp_cpu[:, bi] /= col_s
        repel_g_b_cpu = torch.zeros((G, B_grp), dtype=torch.float32)
        for ci, c in enumerate(clauses):
            bi = gid_map[int(getattr(c, "group_id", 0))]
            for bj in range(B_grp):
                if bj == bi:
                    continue
                if c.color_key and c.color_key in grp_colors[bj]:
                    continue
                repel_g_b_cpu[ci, bj] = 1.0
    else:
        w_grp_cpu = None
        g_of_clause_cpu = None
        repel_g_b_cpu = None
        th_grp_cpu = None

    all_nouns_flat = sorted({i for nl in clause_carrier_lists for i in nl if 0 <= i < vl})
    noun_pos = {ni: k for k, ni in enumerate(all_nouns_flat)}
    w_noun_sub_cpu = torch.zeros((max(len(all_nouns_flat), 1), max(G, 1)), dtype=torch.float32)
    has_noun_g_cpu = torch.zeros((max(G, 1),), dtype=torch.float32)
    for gi, n_idx in enumerate(clause_carrier_lists):
        if n_idx:
            has_noun_g_cpu[gi] = 1.0
            inv_n = 1.0 / float(len(n_idx))
            for ni in n_idx:
                w_noun_sub_cpu[noun_pos[ni], gi] += inv_n

    # [regional-prompter] a word with a positive weight keeps the strengths of its region and
    # gets the weight on top. It used to be left out here, and lost both of them.
    exclude_global = {i for i, wv in gw_clean.items() if wv <= 0.0} | neg_set
    clause_toks: list[list[int]] = []
    clause_gar_toks: list[list[int]] = []
    for c in clauses:
        g_prot = set(getattr(c, "garment_indices", []) or []) | set(getattr(c, "neutral_indices", []) or [])
        raw_t = c.target_indices if repel_scope == "color_only" else c.anchor_indices
        toks = [int(i) for i in raw_t if 0 <= int(i) < vl and int(i) not in exclude_global and int(i) not in g_prot]
        clause_toks.append(toks)
        if repel_scope != "color_only":
            gar_only = set(getattr(c, "garment_indices", []) or [])
            clause_gar_toks.append([int(i) for i in c.anchor_indices if 0 <= int(i) < vl and int(i) in gar_only and int(i) not in exclude_global])
        else:
            clause_gar_toks.append([])

    dir_union = sorted({t for tl in clause_toks for t in tl})
    dir_pos = {t: k for k, t in enumerate(dir_union)}
    c_dir_cpu = torch.zeros((max(G, 1), max(len(dir_union), 1)), dtype=torch.float32)
    c_mean_cpu = torch.zeros((max(G, 1), max(len(dir_union), 1)), dtype=torch.float32)
    active_clause_mask_cpu = torch.zeros((max(G, 1),), dtype=torch.float32)
    for gi, toks in enumerate(clause_toks):
        if toks:
            active_clause_mask_cpu[gi] = 1.0
            inv_t = 1.0 / float(len(toks))
            for t in toks:
                c_dir_cpu[gi, dir_pos[t]] += 1.0
                c_mean_cpu[gi, dir_pos[t]] += inv_t
    if dir_union:
        col_norm = c_dir_cpu.sum(dim=0, keepdim=True).clamp(min=1.0)
        c_dir_cpu = c_dir_cpu / col_norm

    gar_union = sorted({t for tl in clause_gar_toks for t in tl})
    gar_pos = {t: k for k, t in enumerate(gar_union)}
    c_gar_cpu = torch.zeros((max(G, 1), max(len(gar_union), 1)), dtype=torch.float32)
    for gi, g_toks in enumerate(clause_gar_toks):
        for t in g_toks:
            c_gar_cpu[gi, gar_pos[t]] += 1.0
    if gar_union:
        c_gar_cpu = c_gar_cpu / c_gar_cpu.sum(dim=0, keepdim=True).clamp(min=1.0)

    # Global NegPiP + AutoNeg combined delta list
    glob_map: dict[int, float] = {int(idx): float(wv) - 1.0 for idx, wv in gw_clean.items()}
    glob_idx_list = sorted(glob_map.keys())
    neg_only_list = sorted(neg_set - set(gw_clean.keys()))

    compiled = {
        "mu_keep_idx": mu_keep_idx,
        "q_bounds": torch.tensor([0.10, 0.98], dtype=torch.float32, device=device),
        "q_body": torch.tensor([0.10, 0.96], dtype=torch.float32, device=device),
        "W_noun": w_noun_cpu.to(device),
        "th_clause": th_clause_cpu.to(device),
        "same_color": same_color_cpu.to(device),
        "all_nouns_idx": torch.tensor(all_nouns_flat, dtype=torch.long, device=device) if all_nouns_flat else None,
        "W_noun_sub": w_noun_sub_cpu.to(device),
        "has_noun_g": has_noun_g_cpu.to(device),
        "dir_idx": torch.tensor(dir_union, dtype=torch.long, device=device) if dir_union else None,
        "C_dir": c_dir_cpu.to(device),
        "C_mean": c_mean_cpu.to(device),
        "active_g": active_clause_mask_cpu.to(device),
        "gar_idx": torch.tensor(gar_union, dtype=torch.long, device=device) if gar_union else None,
        "C_gar": c_gar_cpu.to(device),
        "glob_idx": torch.tensor(glob_idx_list, dtype=torch.long, device=device) if glob_idx_list else None,
        "glob_dw": torch.tensor([glob_map[i] for i in glob_idx_list], dtype=torch.float32, device=device) if glob_idx_list else None,
        "neg_only_idx": torch.tensor(neg_only_list, dtype=torch.long, device=device) if neg_only_list else None,
        "has_break_groups": has_break_groups,
        "body_expand": bool(body_expand and has_break_groups),
        "B_grp": B_grp,
        "W_grp": w_grp_cpu.to(device) if w_grp_cpu is not None else None,
        "th_grp": th_grp_cpu.to(device) if th_grp_cpu is not None else None,
        "G_of_clause": g_of_clause_cpu.to(device) if g_of_clause_cpu is not None else None,
        "repel_g_b": repel_g_b_cpu.to(device) if repel_g_b_cpu is not None else None,
    }
    if len(_SELF_SPATIAL_PLAN_CACHE) > 64:
        _SELF_SPATIAL_PLAN_CACHE.clear()
    _SELF_SPATIAL_PLAN_CACHE[key] = compiled
    return compiled


def _get_compiled_multi_region_plan(
    active_regs: Sequence[RegionSpec],
    vl: int,
    vs: int,
    gw_clean: dict[int, float],
    neg_set: set[int],
    non_content_indices: Optional[Sequence[int]],
    w_neg: float,
    single_spotlight: bool,
    device: torch.device,
    use_soft_cross_bias: bool = False,
) -> dict[str, Any]:
    r_sig = tuple(
        (
            tuple(r.token_indices),
            round(float(r.w_own), 5),
            round(float(r.w_cross), 5),
            round(float(r.weight), 5),
            tuple(sorted((int(k), round(float(v), 5)) for k, v in r.local_token_weights.items())),
            tuple(sorted(int(x) for x in getattr(r, "protected_cross_indices", set()))),
            tuple(sorted(int(x) for x in getattr(r, "neutral_cross_indices", set()))),
        )
        for r in active_regs
    )
    gw_sig = tuple(sorted((int(k), round(float(v), 5)) for k, v in gw_clean.items()))
    neg_sig = tuple(sorted(int(x) for x in neg_set))
    nc_sig = tuple(sorted({int(i) for i in (non_content_indices or []) if 0 <= int(i) < vl}))
    key = (r_sig, vl, vs, gw_sig, neg_sig, nc_sig, round(float(w_neg), 5), bool(single_spotlight), bool(use_soft_cross_bias), str(device))
    hit = _MULTI_REG_PLAN_CACHE.get(key, None)
    if hit is not None:
        return hit

    nc_cross = set(nc_sig)
    all_reg_tokens = {int(i) for r in active_regs for i in r.token_indices if 0 <= int(i) < vl}
    all_local_w_tokens = {int(i) for r in active_regs for i in r.local_token_weights.keys() if 0 <= int(i) < vl}
    other_neg_local = {int(i) for r in active_regs for i, wv in r.local_token_weights.items() if 0 <= int(i) < vl and float(wv) <= 0.0}
    all_prot_cross = {int(i) for r in active_regs for i in getattr(r, "protected_cross_indices", set()) if 0 <= int(i) < vl}
    all_neut_cross = {int(i) for r in active_regs for i in getattr(r, "neutral_cross_indices", set()) if 0 <= int(i) < vl} | nc_cross
    gw_set = set(gw_clean.keys())
    neg_clean = {int(i) for i in neg_set if 0 <= int(i) < vl} - nc_cross
    neg_like = neg_clean | other_neg_local | {i for i, wv in gw_clean.items() if wv <= 0.0}

    K = len(active_regs)
    if K >= 2:
        # Multi-region V-Gate: center `mu` on ALL non-negated content tokens across all regions
        # so cross-region Value subtraction only cancels contrastive region differences and NEVER
        # subtracts shared rendering / shading / lighting / anatomy manifold as K grows!
        cp_all = [i for i in range(vs, vl) if i not in nc_cross and i not in neg_like]
        keep_t = tuple(cp_all) if cp_all else tuple(range(vs, max(vl, vs + 1)))
    else:
        keep_t = _resolve_mu_keep_tuple(
            vs, vl,
            tuple(sorted((all_reg_tokens - all_neut_cross) | all_local_w_tokens | gw_set)),
            tuple(sorted(neg_like)),
            nc_sig,
        )
    mu_keep_idx = torch.tensor(keep_t, dtype=torch.long, device=device)

    # Base weights (global NegPiP + AutoNeg; `neg_clean` overrides `gw_clean` in original loop order)
    base_w_map: dict[int, float] = {}
    for idx, wv in gw_clean.items():
        base_w_map[int(idx)] = float(wv)
    for idx in neg_clean:
        base_w_map[int(idx)] = float(w_neg)
    base_mod_list = sorted(base_w_map.keys())

    # Regional steered token union & [K, 1, M, 1] weight matrix
    steered_union = sorted(
        (all_reg_tokens - all_neut_cross - neg_clean - gw_set) | all_local_w_tokens
    )
    reg_w_cpu = torch.ones((max(K, 1), 1, max(len(steered_union), 1), 1), dtype=torch.float32)
    pos_map = {ti: m for m, ti in enumerate(steered_union)}
    for m, ti in enumerate(steered_union):
        if ti in base_w_map:
            reg_w_cpu[:, 0, m, 0] = base_w_map[ti]

    cross_sets: list[list[int]] = []
    for ri, reg in enumerate(active_regs):
        own_set = {int(i) for i in reg.token_indices if 0 <= int(i) < vl and int(i) not in neg_clean and int(i) not in gw_set}
        cross_set = (all_reg_tokens - own_set) - neg_clean - gw_set
        cross_sets.append(sorted(i for i in cross_set if i not in all_neut_cross))
        w_o_raw = 1.0 + (float(reg.w_own) - 1.0) * float(reg.weight)
        # When soft cross-token logit suppression restores ~95% own-region softmax share,
        # damp excess `w_own > 1.0` so Anima / DiT shading never over-saturates!
        w_o = (1.0 + (w_o_raw - 1.0) * 0.30) if (use_soft_cross_bias and K >= 2 and w_o_raw > 1.0) else w_o_raw
        w_c_raw = 1.0 + (float(reg.w_cross) - 1.0) * float(reg.weight)
        # Keep total cross-region negative repulsion budget invariant across all (K - 1) other regions!
        if K > 2 and w_c_raw < 0.0:
            w_c = w_c_raw / float(K - 1)
        else:
            w_c = w_c_raw
        for idx in own_set:
            if idx not in all_neut_cross and idx in pos_map:
                reg_w_cpu[ri, 0, pos_map[idx], 0] = w_o
        for idx in cross_set:
            if idx not in all_neut_cross and idx in pos_map:
                w_eff = 0.0 if idx in other_neg_local else (max(w_c, 0.25) if idx in all_prot_cross else w_c)
                reg_w_cpu[ri, 0, pos_map[idx], 0] = w_eff
        for idx, w_loc in reg.local_token_weights.items():
            ii = int(idx)
            if 0 <= ii < vl and ii in pos_map:
                # [regional-prompter] (word:1.1) used to replace the own strength, which left
                # it weaker than the bare word. It multiplies what the bare word would get.
                bare = w_o if (ii in own_set and ii not in all_neut_cross) else 1.0
                reg_w_cpu[ri, 0, pos_map[ii], 0] = float(w_loc) * (bare if float(w_loc) > 0.0 else 1.0)

    spot_idx_list: list[int] = []
    spot_w_list: list[float] = []
    if single_spotlight and K >= 1:
        reg0 = active_regs[0]
        w_c0 = 1.0 + (float(reg0.w_cross) - 1.0) * float(reg0.weight)
        for idx in sorted({int(i) for i in reg0.token_indices if 0 <= int(i) < vl and int(i) not in neg_clean and int(i) not in gw_set and int(i) not in all_neut_cross}):
            spot_idx_list.append(idx)
            spot_w_list.append(max(w_c0, 0.25) if idx in all_prot_cross else w_c0)

    compiled = {
        "mu_keep_idx": mu_keep_idx,
        "base_idx": torch.tensor(base_mod_list, dtype=torch.long, device=device) if base_mod_list else None,
        "base_w": torch.tensor([base_w_map[i] for i in base_mod_list], dtype=torch.float32, device=device).view(1, 1, -1, 1) if base_mod_list else None,
        "steered_idx": torch.tensor(steered_union, dtype=torch.long, device=device) if steered_union else None,
        "reg_w": reg_w_cpu.to(device),
        "cross_sets": cross_sets,
        "spot_idx": torch.tensor(spot_idx_list, dtype=torch.long, device=device) if spot_idx_list else None,
        "spot_w": torch.tensor(spot_w_list, dtype=torch.float32, device=device).view(1, 1, -1, 1) if spot_idx_list else None,
    }
    if len(_MULTI_REG_PLAN_CACHE) > 64:
        _MULTI_REG_PLAN_CACHE.clear()
    _MULTI_REG_PLAN_CACHE[key] = compiled
    return compiled


def _extract_rp_prompt_ex_masks(
    raw_maps: torch.Tensor,          # [K, H_m, W_m] float32 semantic attention maps
    thresholds: torch.Tensor,        # [K, 1] float32 per-region thresholds in [0.05, 0.92]
    q_bounds: torch.Tensor,          # [2] = [0.10, 0.98]
    softness: float = 0.16,
    ex_mode: str = "prompt_ex_auto_area",  # 'prompt' | 'prompt_ex_order' | 'prompt_ex_auto_area'
) -> torch.Tensor:
    """Regional Prompter `Prompt` / `Prompt-EX` Cross-Attention Threshold Mask Extractor (`[K, H_m * W_m]`).
      - `prompt`: Additive/independent threshold masks (`M_k` open concurrently on overlaps)
      - `prompt_ex_order`: Sequential overwrite in written `BREAK` order (later chunks overwrite earlier chunks!)
      - `prompt_ex_auto_area`: Automatic descending-area `Prompt-EX` overwrite (smaller accessories like `belt`,
        `bag`, `ribbon` automatically carve out of larger garments like `dress`, `coat`!)
    """
    K, H_m, W_m = raw_maps.shape
    S_m = H_m * W_m
    if H_m >= 4 and W_m >= 4:
        sm = F.avg_pool2d(raw_maps.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    else:
        sm = raw_maps
    flat = sm.reshape(K, S_m)
    qb = torch.quantile(flat, q_bounds, dim=-1, keepdim=True)  # [2, K, 1]
    lo, hi = qb[0], qb[1]
    span = (hi - lo).clamp(min=1e-6)
    norm_flat = torch.where(hi - lo > 1e-6, ((flat - lo) / span).clamp(0.0, 1.0), torch.zeros_like(flat))
    m_gate = ((norm_flat - thresholds) / max(float(softness), 1e-3)).clamp(0.0, 1.0)  # [K, S_m]

    if ex_mode == "prompt" or K < 2:
        return m_gate

    areas = (norm_flat > thresholds).float().mean(dim=-1)
    if ex_mode == "prompt_ex_order":
        # Written order 0..K-1: index 0 = lowest priority (first BREAK), index K-1 = highest priority (last BREAK),
        # with core-peak protection so a much larger canopy written later (e.g. `umbrella` after `hair`)
        # never wipes out a smaller item's strong attention peak (`norm_flat[ki] > norm_flat[kj] + 0.08`)!
        m_ex = m_gate.clone()
        for ki in range(K - 1):
            claim_i = torch.zeros((S_m,), device=flat.device, dtype=torch.float32)
            area_i = float(areas[ki].item())
            for kj in range(ki + 1, K):
                if float(areas[kj].item()) <= 1.30 * area_i + 0.02:
                    cj = m_gate[kj]
                else:
                    cj = m_gate[kj] * ((norm_flat[kj] - norm_flat[ki] - 0.04) / 0.16).clamp(0.0, 1.0)
                claim_i = torch.maximum(claim_i, cj)
            m_ex[ki] = m_gate[ki] * (1.0 - 0.85 * claim_i).clamp(0.0, 1.0)
        return m_ex

    # Automatic area priority: largest mask = lowest priority, smallest mask = highest priority!
    order = torch.argsort(areas, descending=True).tolist()
    m_ex = m_gate.clone()
    claimed_above = torch.zeros((S_m,), device=flat.device, dtype=torch.float32)
    for ki in reversed(order):
        m_ex[ki] = m_gate[ki] * (1.0 - 0.85 * claimed_above).clamp(0.0, 1.0)
        claimed_above = torch.maximum(claimed_above, m_gate[ki])
    return m_ex


def _build_body_connected_voronoi_masks(
    raw_grp_maps: torch.Tensor,      # [B_grp, H_m, W_m]
    q_bounds: torch.Tensor,
    q_body: torch.Tensor,
    tau_voronoi: float = 0.14,
) -> torch.Tensor:
    """Expand part-level unique-noun attention peaks (e.g. `maid apron`, `cardigan`, `witch hat`)
    across each character's full head-to-torso column via vertical-elliptical smoothing + soft Voronoi (`[B_grp, H_m * W_m]`)."""
    B_g, H_l, W_l = raw_grp_maps.shape
    S_l = H_l * W_l
    sm3 = F.avg_pool2d(raw_grp_maps.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0).reshape(B_g, S_l) if (H_l >= 4 and W_l >= 4) else raw_grp_maps.reshape(B_g, S_l)
    q = torch.quantile(sm3, q_bounds, dim=-1, keepdim=True)
    norm_m = ((sm3 - q[0]) / (q[1] - q[0]).clamp(min=1e-6)).clamp(0.0, 1.0).view(1, B_g, H_l, W_l)
    kh = max(3, min(H_l if H_l % 2 == 1 else max(H_l - 1, 1), max(7, (H_l // 2) | 1)))
    kw = max(3, min(W_l if W_l % 2 == 1 else max(W_l - 1, 1), max(5, (W_l // 5) | 1)))
    if H_l >= kh and W_l >= kw:
        body_field = F.avg_pool2d(norm_m, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2)).squeeze(0)
    else:
        body_field = norm_m.squeeze(0)
    bf_flat = body_field.reshape(B_g, S_l)
    qb = torch.quantile(bf_flat, q_body, dim=-1, keepdim=True)
    bf_norm = ((bf_flat - qb[0]) / (qb[1] - qb[0]).clamp(min=1e-6)).clamp(0.0, 1.0)
    bg = torch.full((1, S_l), 0.22 / tau_voronoi, device=bf_flat.device, dtype=torch.float32)
    return F.softmax(torch.cat([bf_norm / tau_voronoi, bg], dim=0), dim=0)[:B_g]


def _resolve_clause_open_other_masks(
    src_maps: torch.Tensor,          # [K, H_can, W_can]
    cplan: dict[str, Any],
    h_tok: int,
    w_tok: int,
    S_q: int,
    eff_ex_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert canonical semantic attention maps `src_maps` into per-clause `(M_open [G, S_q], M_other [G, S_q])`."""
    if cplan["has_break_groups"]:
        if cplan["B_grp"] == 1:
            m_grp = _extract_rp_prompt_ex_masks(src_maps, cplan["th_grp"], cplan["q_bounds"], softness=0.16, ex_mode="prompt")
            m_open_can = torch.matmul(cplan["G_of_clause"], m_grp).clamp(0.0, 1.0)
            m_other_can = (0.65 * (1.0 - m_open_can)).clamp(0.0, 1.0)
        elif cplan["body_expand"]:
            m_grp = _build_body_connected_voronoi_masks(src_maps, cplan["q_bounds"], cplan["q_body"], tau_voronoi=0.14)
            m_open_can = torch.matmul(cplan["G_of_clause"], m_grp).clamp(0.0, 1.0)
            m_other_can = (torch.matmul(cplan["repel_g_b"], m_grp).clamp(0.0, 1.0) * (1.0 - m_open_can)).clamp(0.0, 1.0)
        else:
            m_grp = _extract_rp_prompt_ex_masks(src_maps, cplan["th_grp"], cplan["q_bounds"], softness=0.16, ex_mode=eff_ex_mode)
            m_open_can = torch.matmul(cplan["G_of_clause"], m_grp).clamp(0.0, 1.0)
            m_other_can = (torch.matmul(cplan["repel_g_b"], m_grp).clamp(0.0, 1.0) * (1.0 - m_open_can)).clamp(0.0, 1.0)
    else:
        m_ex = _extract_rp_prompt_ex_masks(src_maps, cplan["th_clause"], cplan["q_bounds"], softness=0.16, ex_mode=eff_ex_mode)
        m_open_can = torch.matmul(cplan["same_color"], m_ex).clamp(0.0, 1.0)
        m_any = m_ex.max(dim=0, keepdim=True).values
        m_other_can = (m_any - m_open_can).clamp(0.0, 1.0)

    H_c, W_c = int(src_maps.shape[-2]), int(src_maps.shape[-1])
    G = int(m_open_can.shape[0])
    if (H_c, W_c) != (h_tok, w_tok) and h_tok * w_tok == S_q:
        both = torch.stack([m_open_can, m_other_can], dim=0).view(2, G, H_c, W_c)
        both_r = F.interpolate(both, size=(h_tok, w_tok), mode="bilinear", align_corners=False).view(2, G, S_q)
        return both_r[0], both_r[1]
    if m_open_can.shape[-1] != S_q and S_q % (H_c * W_c) == 0:
        rep = S_q // (H_c * W_c)
        return m_open_can.repeat(1, rep), m_other_can.repeat(1, rep)
    return m_open_can, m_other_can


def _compute_self_spatial_clause_delta(
    P_txt: torch.Tensor,                      # [1, H, S_q, vl] float32 exact attention probs on text slice
    vf_txt: torch.Tensor,                     # [1, H, vl, D] float32 text Values
    clauses: Sequence[CutoffClauseSpec],
    h_tok: int,
    w_tok: int,
    valid_start: int,
    w_own: float = 1.6,
    w_cross: float = -1.2,
    tau: float = 0.25,
    smooth_k: int = 3,
    bg_bias: float = 0.45,
    repel_scope: str = "color_only",
    global_token_weights: Optional[dict[int, float]] = None,
    neg_indices: Optional[Sequence[int]] = None,
    w_neg: float = -3.0,
    non_content_indices: Optional[Sequence[int]] = None,
    step_progress: float = 0.5,
    ex_mode: str = "auto",
    attn_state: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Regional Prompter `Prompt` / `Prompt-EX` Cross-Attention Mask V-Gate Delta (`[1, H, S_q, D]`).

    Replaces per-block `F.softmax` competition with Regional Prompter's semantic Cross-Attention
    accumulation + per-target Threshold + `Prompt-EX` area/order priority carve-out:
      - Inside target's `Prompt-EX` mask (`M_open -> 1`): V-Gate OPEN (`w = w_own`)
      - On another target's mask (`M_other -> 1`):        V-Gate CLOSED (`w = w_cross <= 0`, cancels adapter bleed)
      - On unmasked background:                           Neutral (`w = 1.0` for BREAK groups, `0.35` for 1-char parts)
      - Zero K x K softmax dilution even on crowded 6..12-item & overlapping free-pose scenes!
    """
    _, H, S_q, vl = P_txt.shape
    D = vf_txt.shape[-1]
    vs = min(max(int(valid_start), 0), max(vl - 1, 0))
    G = len(clauses)

    gw_clean = {int(i): float(w) for i, w in (global_token_weights or {}).items() if 0 <= int(i) < vl}
    neg_set = {int(i) for i in (neg_indices or []) if 0 <= int(i) < vl}
    cplan = _get_compiled_self_spatial_plan(
        clauses, vl=vl, vs=vs, repel_scope=repel_scope,
        gw_clean=gw_clean, neg_set=neg_set,
        non_content_indices=non_content_indices, device=vf_txt.device,
    )
    mu = vf_txt.index_select(2, cplan["mu_keep_idx"]).mean(dim=2, keepdim=True)
    delta_out = torch.zeros((1, H, S_q, D), device=vf_txt.device, dtype=torch.float32)

    ex_low = (ex_mode or "auto").strip().lower()
    if ex_low == "prompt":
        eff_ex_mode = "prompt"
    elif ex_low in ("prompt_ex", "prompt-ex", "prompt_ex_order"):
        eff_ex_mode = "prompt_ex_order" if cplan["has_break_groups"] else "prompt_ex_auto_area"
    else:
        eff_ex_mode = "prompt_ex_auto_area"

    warm = 0.78 + 0.22 * min(max(float(step_progress) / 0.15, 0.0), 1.0)
    if (G >= 2 or (G == 1 and cplan["has_break_groups"])) and h_tok * w_tok == S_q:
        P_mean = P_txt.mean(dim=1)[0]                                    # [S_q, vl]
        W_anc = cplan["W_grp"] if cplan["has_break_groups"] else cplan["W_noun"]
        K_anc = int(W_anc.shape[1])

        m_open: Optional[torch.Tensor] = None
        m_other: Optional[torch.Tensor] = None

        if isinstance(attn_state, dict):
            call_i = int(attn_state.get("call_idx", 0) or 0)
            attn_state["call_idx"] = call_i + 1
            n_tot = int(attn_state.get("prev_total_calls", 0) or 0)
            is_multiscale_unet = (n_tot >= 50) or (
                attn_state.get("ema_maps") is not None and tuple(attn_state["ema_maps"].shape[-2:]) != (h_tok, w_tok)
            ) or (
                attn_state.get("step_acc") is not None and tuple(attn_state["step_acc"].shape[-2:]) != (h_tok, w_tok)
            )
            if is_multiscale_unet:
                is_sem_layer = (8 <= min(h_tok, w_tok) <= 36)
                can_h, can_w = 32, 32
            else:
                sem_lo = max(2, n_tot // 8) if n_tot >= 12 else 3
                sem_hi = (n_tot - 3) if n_tot >= 12 else 9999
                is_sem_layer = (sem_lo <= call_i <= sem_hi)
                can_h, can_w = h_tok, w_tok

            if is_sem_layer:
                blk_map = torch.matmul(P_mean, W_anc).transpose(0, 1).view(1, K_anc, h_tok, w_tok).detach()
                if (h_tok, w_tok) != (can_h, can_w):
                    blk_map = F.interpolate(blk_map, size=(can_h, can_w), mode="bilinear", align_corners=False)
                blk_3d = blk_map.squeeze(0)
                prev_acc = attn_state.get("step_acc", None)
                if not torch.is_tensor(prev_acc) or prev_acc.shape != blk_3d.shape:
                    attn_state["step_acc"] = blk_3d
                    attn_state["step_cnt"] = 1
                else:
                    attn_state["step_acc"] = prev_acc + blk_3d
                    attn_state["step_cnt"] = int(attn_state.get("step_cnt", 0)) + 1

            ema_maps = attn_state.get("ema_maps", None)
            if torch.is_tensor(ema_maps) and ema_maps.shape[0] == K_anc:
                scache = attn_state.setdefault("_step_mask_cache", {})
                ckey = (h_tok, w_tok, eff_ex_mode)
                hit_m = scache.get(ckey, None)
                if hit_m is None:
                    hit_m = _resolve_clause_open_other_masks(ema_maps, cplan, h_tok, w_tok, S_q, eff_ex_mode)
                    scache[ckey] = hit_m
                m_open, m_other = hit_m
            else:
                step_acc = attn_state.get("step_acc", None)
                step_cnt = int(attn_state.get("step_cnt", 0) or 0)
                if torch.is_tensor(step_acc) and step_acc.shape[0] == K_anc and step_cnt >= 2:
                    m_open, m_other = _resolve_clause_open_other_masks(
                        step_acc / float(step_cnt), cplan, h_tok, w_tok, S_q, eff_ex_mode,
                    )
        else:
            # Stateless single-call fallback (Diffusers processor / direct unit call)
            inst_map = torch.matmul(P_mean, W_anc).transpose(0, 1).view(K_anc, h_tok, w_tok)
            m_open, m_other = _resolve_clause_open_other_masks(inst_map, cplan, h_tok, w_tok, S_q, eff_ex_mode)

        if m_open is not None and m_other is not None:
            w_bg = 1.0 if cplan["has_break_groups"] else 0.35
            m_unclaimed = (1.0 - (m_open + m_other).clamp(0.0, 1.0))
            delta_w_pos = warm * (m_open * (float(w_own) - 1.0))                                       # [G, S_q]
            delta_w_neg = warm * (m_other * (float(w_cross) - 1.0) + m_unclaimed * (w_bg - 1.0))       # [G, S_q]

            dir_idx = cplan["dir_idx"]
            if dir_idx is not None:
                V_sub = vf_txt.index_select(2, dir_idx) - mu                                           # [1, H, M_dir, D]
                P_sub = P_txt.index_select(3, dir_idx)                                                 # [1, H, S_q, M_dir]
                dw_tok = torch.matmul((delta_w_pos + delta_w_neg).transpose(0, 1), cplan["C_dir"])
                delta_out = delta_out + torch.matmul(P_sub * dw_tok.view(1, 1, S_q, -1), V_sub)

                all_nouns_idx = cplan["all_nouns_idx"]
                if all_nouns_idx is not None:
                    V_mean_g = torch.matmul(cplan["C_mean"], V_sub)                                    # [1, H, G, D]
                    P_nouns = P_txt.index_select(3, all_nouns_idx)                                     # [1, H, S_q, N_noun]
                    P_noun_g = torch.matmul(P_nouns, cplan["W_noun_sub"])                              # [1, H, S_q, G]
                    act_g = cplan["active_g"].view(1, 1, 1, G)
                    has_n_g = cplan["has_noun_g"].view(1, 1, 1, G)
                    if cplan["body_expand"]:
                        neg_only_obj = warm * (m_other * (float(w_cross) - 1.0))
                        coeff_g = (
                            0.78 * delta_w_pos.transpose(0, 1).view(1, 1, S_q, G)
                            + 0.42 * neg_only_obj.transpose(0, 1).view(1, 1, S_q, G)
                        ) * P_noun_g * (act_g * has_n_g)
                    else:
                        coeff_g = 0.42 * delta_w_pos.transpose(0, 1).view(1, 1, S_q, G) * P_noun_g * (act_g * has_n_g)
                        if float(w_cross) < 1.0:
                            neg_only_obj = warm * (m_other * (float(w_cross) - 1.0))
                            P_all_mean = P_nouns.mean(dim=-1, keepdim=True)
                            coeff_g = coeff_g + 0.22 * neg_only_obj.transpose(0, 1).view(1, 1, S_q, G) * P_all_mean * act_g
                    delta_out = delta_out + torch.matmul(coeff_g, V_mean_g)

            gar_idx = cplan["gar_idx"]
            if gar_idx is not None:
                w_cross_safe = max(float(w_cross), 0.35)
                dw_g_mat = delta_w_pos + warm * (m_other * (w_cross_safe - 1.0))
                dw_gar_tok = torch.matmul(dw_g_mat.transpose(0, 1), cplan["C_gar"])
                V_gar = vf_txt.index_select(2, gar_idx) - mu
                P_gar = P_txt.index_select(3, gar_idx)
                delta_out = delta_out + torch.matmul(P_gar * dw_gar_tok.view(1, 1, S_q, -1), V_gar)

    # Global NegPiP & Auto-Negation weights (fused)
    if cplan["glob_idx"] is not None:
        g_idx = cplan["glob_idx"]
        g_dw = cplan["glob_dw"].view(1, 1, 1, -1)
        delta_out = delta_out + torch.matmul(P_txt.index_select(3, g_idx) * g_dw, vf_txt.index_select(2, g_idx) - mu)
    if cplan["neg_only_idx"] is not None:
        n_idx = cplan["neg_only_idx"]
        delta_out = delta_out + (float(w_neg) - 1.0) * torch.matmul(P_txt.index_select(3, n_idx), vf_txt.index_select(2, n_idx) - mu)

    return delta_out


def apply_nregion_bipolar_cross_attention(
    q_bhsd: torch.Tensor,         # [B, H, S_q, D]
    k_bhsd: torch.Tensor,         # [B, H, S_k, D]
    v_bhsd: torch.Tensor,         # [B, H, S_k, D]
    regions: Sequence[RegionSpec],
    h_tok: int,
    w_tok: int,
    valid_len: int = 512,
    valid_start: int = 0,
    bg_mode: str = "voronoi_soft",
    feather: int = 2,
    tau: float = 0.08,
    neg_indices: Optional[Sequence[int]] = None,
    w_neg: float = -3.0,
    attn_mask: Optional[torch.Tensor] = None,
    cross_mask_bias: float = 0.0,
    cond_batch_mask: Optional[Sequence[bool]] = None,
    uncond_valid_len: Optional[int] = None,
    global_token_weights: Optional[dict[int, float]] = None,
    cutoff_clauses: Optional[Sequence[CutoffClauseSpec]] = None,
    cutoff_w_own: float = 1.6,
    cutoff_w_cross: float = -1.2,
    cutoff_tau: float = 0.25,
    cutoff_scope: str = "color_only",
    non_content_indices: Optional[Sequence[int]] = None,
    step_progress: float = 0.5,
    cutoff_ex_mode: str = "auto",
    attn_state: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Exact N-Region Bipolar Cross-Attention Value Repulsion + NegPiP + O(1) RP Prompt-EX Attention-Mask V-Gate
    for Anima & SDXL/SD1.5 UNet. Keeps K and QK-Norm 100% untouched. Returns `[B, H, S_q, D]`."""
    B, H, S_q, D = q_bhsd.shape
    S_k = k_bhsd.shape[2]
    vl = min(int(valid_len), S_k)
    vs = min(max(int(valid_start), 0), max(vl - 1, 0))
    active_regs = [r for r in regions if len(r.token_indices) > 0 and r.weight > 0.0]
    has_neg = bool(neg_indices and len(neg_indices) > 0)
    gw_clean = {int(i): float(w) for i, w in (global_token_weights or {}).items() if 0 <= int(i) < vl}
    has_gw = bool(gw_clean)
    has_cutoff = bool(cutoff_clauses and (len(cutoff_clauses) >= 2 or (len(cutoff_clauses) == 1 and getattr(cutoff_clauses[0], "group_id", -1) >= 0)))
    single_spotlight = (len(active_regs) == 1 and active_regs[0].mask is not None and bg_mode == "exact_mask")

    if len(active_regs) < 2 and not single_spotlight and not has_neg and not has_gw and not has_cutoff:
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)

    cond_flags = [True] * B if (cond_batch_mask is None or len(cond_batch_mask) != B) else list(cond_batch_mask)

    # O(1) RP Prompt-EX Attention-Mask V-Gate path (native BF16 Flash/SDPA base + BF16 logits + `:vl` LSE!)
    if has_cutoff and len(active_regs) < 2 and not single_spotlight:
        out_base = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)
        if not any(cond_flags):
            return out_base
        scale = 1.0 / math.sqrt(D)
        out_c = out_base.clone()
        used_state = False
        for bi in range(B):
            if not cond_flags[bi]:
                continue
            qb, kb = q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1]
            am = attn_mask[bi:bi + 1] if (attn_mask is not None and attn_mask.shape[0] == B) else attn_mask
            logits = torch.matmul(qb, kb.transpose(-2, -1)) * scale
            if am is not None:
                logits = logits.float() + am.float()
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                P_txt = torch.exp(logits[:, :, :, :vl] - lse)
            else:
                lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
                P_txt = torch.exp(logits[:, :, :, :vl].float() - lse)
            vf_txt = v_bhsd[bi:bi + 1, :, :vl, :].float()
            delta = _compute_self_spatial_clause_delta(
                P_txt, vf_txt, cutoff_clauses,  # type: ignore[arg-type]
                h_tok=h_tok, w_tok=w_tok, valid_start=vs,
                w_own=cutoff_w_own, w_cross=cutoff_w_cross, tau=cutoff_tau,
                repel_scope=cutoff_scope,
                global_token_weights=gw_clean, neg_indices=neg_indices, w_neg=w_neg,
                non_content_indices=non_content_indices, step_progress=step_progress,
                ex_mode=cutoff_ex_mode,
                attn_state=(attn_state if not used_state else None),
            )
            used_state = True
            out_c[bi:bi + 1] = (out_base[bi:bi + 1].float() + delta).to(q_bhsd.dtype)
        return out_c

    blend_fields, bg_field = None, None
    if len(active_regs) >= 2 or single_spotlight:
        has_masks = all(r.mask is not None for r in active_regs)
        eff_mode = bg_mode if has_masks else "auto_lr"
        masks_list = [r.mask for r in active_regs] if has_masks else [torch.zeros(1, 2, 2)] * len(active_regs)
        blend_fields, bg_field = _get_cached_spatial_blend_fields(
            masks_list, h_tok, w_tok, bg_mode=eff_mode, feather=feather, tau=tau,
            device=q_bhsd.device, dtype=q_bhsd.dtype, auto_lr_no_masks=(not has_masks),
        )
        if blend_fields.shape[3] != S_q and S_q % (h_tok * w_tok) == 0:
            rep = S_q // (h_tok * w_tok)
            blend_fields = blend_fields.repeat(1, 1, 1, rep, 1)
            if bg_field is not None:
                bg_field = bg_field.repeat(1, 1, rep, 1)

    neg_raw_set = {int(i) for i in (neg_indices or []) if 0 <= int(i) < vl}
    K = len(active_regs)
    # Soft cross-token logit suppression prevents 1/K attention starvation & collapse for multi-region splits (K >= 2)
    eff_cross_bias = float(cross_mask_bias) if cross_mask_bias < 0.0 else (-5.0 if K >= 2 else 0.0)
    mplan = _get_compiled_multi_region_plan(
        active_regs, vl=vl, vs=vs, gw_clean=gw_clean, neg_set=neg_raw_set,
        non_content_indices=non_content_indices, w_neg=w_neg,
        single_spotlight=single_spotlight, device=q_bhsd.device,
        use_soft_cross_bias=(eff_cross_bias < 0.0),
    )
    mu_keep_idx = mplan["mu_keep_idx"]
    base_idx, base_w = mplan["base_idx"], mplan["base_w"]
    steered_idx, reg_w = mplan["steered_idx"], mplan["reg_w"]
    spot_idx, spot_w = mplan["spot_idx"], mplan["spot_w"]

    # Fast Path A: Solo Global NegPiP / Auto-Negation (0 extra SDPA calls — single native B-batch SDPA!)
    if ((K < 2 and not single_spotlight) or blend_fields is None) and uncond_valid_len is None:
        if base_idx is None or not any(cond_flags):
            return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)
        v_mod = v_bhsd.clone()
        for bi in range(B):
            if cond_flags[bi]:
                vf_t = v_bhsd[bi:bi + 1, :, :vl, :].float()
                mu = vf_t.index_select(2, mu_keep_idx).mean(dim=2, keepdim=True)
                v_mod[bi:bi + 1, :, base_idx, :] = (mu + base_w * (vf_t.index_select(2, base_idx) - mu)).to(v_bhsd.dtype)
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_mod, attn_mask=attn_mask)

    # Fast Path B: Single-Call Batched Native Flash/SDPA across uncond + all K regions (supports soft `eff_cross_bias <= 0`!)
    if uncond_valid_len is None and attn_mask is None and blend_fields is not None:
        q_list: list[torch.Tensor] = []
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        m_list: Optional[list[torch.Tensor]] = [] if eff_cross_bias < 0.0 else None
        row_kinds: list[tuple[bool, int]] = []  # (is_cond, slice_len)
        need_bg = bg_field is not None
        if eff_cross_bias < 0.0:
            reg_bias_mat = torch.zeros((K, 1, 1, S_k), device=q_bhsd.device, dtype=q_bhsd.dtype)
            for ri, c_set in enumerate(mplan["cross_sets"]):
                if c_set:
                    reg_bias_mat[ri, 0, 0, c_set] = eff_cross_bias
            zero_bias_1 = torch.zeros((1, 1, 1, S_k), device=q_bhsd.device, dtype=q_bhsd.dtype)
        else:
            reg_bias_mat = None
            zero_bias_1 = None

        for bi in range(B):
            qb, kb, vb = q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1], v_bhsd[bi:bi + 1]
            if not cond_flags[bi]:
                q_list.append(qb)
                k_list.append(kb)
                v_list.append(vb)
                if m_list is not None and zero_bias_1 is not None:
                    m_list.append(zero_bias_1)
                row_kinds.append((False, 1))
                continue
            vf_t = vb[:, :, :vl, :].float()
            mu = vf_t.index_select(2, mu_keep_idx).mean(dim=2, keepdim=True)
            if base_idx is not None:
                v_base = vb.clone()
                v_base[:, :, base_idx, :] = (mu + base_w * (vf_t.index_select(2, base_idx) - mu)).to(vb.dtype)
            else:
                v_base = vb
            V_regs = v_base.expand(K, -1, -1, -1).clone()
            if steered_idx is not None:
                V_regs[:, :, steered_idx, :] = (mu + reg_w * (vf_t.index_select(2, steered_idx) - mu)).to(vb.dtype)
            q_list.append(qb.expand(K, -1, -1, -1))
            k_list.append(kb.expand(K, -1, -1, -1))
            v_list.append(V_regs)
            if m_list is not None and reg_bias_mat is not None:
                m_list.append(reg_bias_mat)
            if need_bg:
                if single_spotlight and spot_idx is not None:
                    v_bg = v_base.clone()
                    v_bg[:, :, spot_idx, :] = (mu + spot_w * (vf_t.index_select(2, spot_idx) - mu)).to(vb.dtype)
                else:
                    v_bg = v_base
                q_list.append(qb)
                k_list.append(kb)
                v_list.append(v_bg)
                if m_list is not None and zero_bias_1 is not None:
                    m_list.append(zero_bias_1)
                row_kinds.append((True, K + 1))
            else:
                row_kinds.append((True, K))

        M_cat = torch.cat(m_list, dim=0) if m_list is not None else None
        O_cat = F.scaled_dot_product_attention(
            torch.cat(q_list, dim=0), torch.cat(k_list, dim=0), torch.cat(v_list, dim=0),
            attn_mask=M_cat,
        )
        blend_k = blend_fields.squeeze(1)  # [K, 1, S_q, 1]
        outs_fast: list[torch.Tensor] = []
        cur = 0
        for is_c, slen in row_kinds:
            if not is_c:
                outs_fast.append(O_cat[cur:cur + 1])
            else:
                acc = (blend_k * O_cat[cur:cur + K]).sum(dim=0, keepdim=True)
                if need_bg and bg_field is not None:
                    acc = acc + bg_field * O_cat[cur + K:cur + K + 1]
                outs_fast.append(acc.to(q_bhsd.dtype))
            cur += slen
        return torch.cat(outs_fast, dim=0)

    # Fallback Path (explicit `attn_mask`, `cross_mask_bias < 0`, or multi-cond `uncond_valid_len`)
    outs = []
    for bi in range(B):
        qb, kb, vb = q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1], v_bhsd[bi:bi + 1]
        am = attn_mask[bi:bi + 1] if (attn_mask is not None and attn_mask.shape[0] == B) else attn_mask

        if not cond_flags[bi]:
            if uncond_valid_len is not None and uncond_valid_len < S_k:
                uv = int(uncond_valid_len)
                am_u = am[:, :, :, :uv] if (am is not None and am.shape[-1] == S_k) else am
                outs.append(F.scaled_dot_product_attention(qb, kb[:, :, :uv, :], vb[:, :, :uv, :], attn_mask=am_u))
            else:
                outs.append(F.scaled_dot_product_attention(qb, kb, vb, attn_mask=am))
            continue

        vf_t = vb[:, :, :vl, :].float()
        mu = vf_t.index_select(2, mu_keep_idx).mean(dim=2, keepdim=True)
        if base_idx is not None:
            v_base = vb.clone()
            v_base[:, :, base_idx, :] = (mu + base_w * (vf_t.index_select(2, base_idx) - mu)).to(vb.dtype)
        else:
            v_base = vb

        if (K < 2 and not single_spotlight) or blend_fields is None:
            outs.append(F.scaled_dot_product_attention(qb, kb, v_base, attn_mask=am))
            continue

        V_regs = v_base.expand(K, -1, -1, -1).clone()
        if steered_idx is not None:
            V_regs[:, :, steered_idx, :] = (mu + reg_w * (vf_t.index_select(2, steered_idx) - mu)).to(vb.dtype)

        acc = torch.zeros_like(qb)
        for ri in range(K):
            am_r = am
            c_set = mplan["cross_sets"][ri]
            if eff_cross_bias < 0.0 and c_set:
                b_vec = torch.zeros((1, 1, 1, S_k), device=qb.device, dtype=qb.dtype)
                b_vec[:, :, :, c_set] = float(eff_cross_bias)
                am_r = b_vec if am_r is None else (am_r + b_vec)
            out_r = F.scaled_dot_product_attention(qb, kb, V_regs[ri:ri + 1], attn_mask=am_r)
            acc = acc + blend_fields[ri] * out_r

        if bg_field is not None:
            if single_spotlight and spot_idx is not None:
                v_bg = v_base.clone()
                v_bg[:, :, spot_idx, :] = (mu + spot_w * (vf_t.index_select(2, spot_idx) - mu)).to(vb.dtype)
            else:
                v_bg = v_base
            out_bg = F.scaled_dot_product_attention(qb, kb, v_bg, attn_mask=am)
            acc = acc + bg_field * out_bg

        outs.append(acc)

    return torch.cat(outs, dim=0)


def apply_nregion_bipolar_single_stream_attention(
    q_bhsd: torch.Tensor,         # [B, H, S_tot, D]
    k_bhsd: torch.Tensor,         # [B, H, S_tot, D]
    v_bhsd: torch.Tensor,         # [B, H, S_tot, D]
    img_start: int,
    img_len: int,
    txt_start: int,
    txt_len: int,
    regions: Sequence[RegionSpec],
    h_tok: int,
    w_tok: int,
    valid_len: int = 512,
    valid_start: int = 0,
    bg_mode: str = "voronoi_soft",
    feather: int = 2,
    tau: float = 0.08,
    neg_indices: Optional[Sequence[int]] = None,
    w_neg: float = -4.0,
    attn_mask: Optional[torch.Tensor] = None,
    cross_mask_bias: float = 0.0,
    cond_batch_mask: Optional[Sequence[bool]] = None,
    global_token_weights: Optional[dict[int, float]] = None,
    cutoff_clauses: Optional[Sequence[CutoffClauseSpec]] = None,
    cutoff_w_own: float = 1.6,
    cutoff_w_cross: float = -1.2,
    cutoff_tau: float = 0.25,
    cutoff_scope: str = "color_only",
    non_content_indices: Optional[Sequence[int]] = None,
    step_progress: float = 0.5,
    cutoff_ex_mode: str = "auto",
    attn_state: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Query-Masked Single-Stream MMDiT Bipolar Value Repulsion + NegPiP + O(1) RP Prompt-EX Attention-Mask V-Gate
    for BOTH Z-Image / Lumina2 (`[TXT | IMG]`) and MOSS-Image (`[IMG | TXT | REF]`).

    Crucial invariant: ONLY image queries `Q_img` see steered `V_txt`; text queries `Q_txt` (and
    any `Q_ref` / pad queries) ALWAYS attend to 100% untouched `V_orig`!
    """
    B, H, S_tot, D = q_bhsd.shape
    S_k = k_bhsd.shape[2]
    vl = min(int(valid_len), int(txt_len))
    vs = min(max(int(valid_start), 0), max(vl - 1, 0))
    active_regs = [r for r in regions if len(r.token_indices) > 0 and r.weight > 0.0]
    has_neg = bool(neg_indices and len(neg_indices) > 0)
    gw_clean = {int(i): float(w) for i, w in (global_token_weights or {}).items() if 0 <= int(i) < vl}
    has_gw = bool(gw_clean)
    has_cutoff = bool(cutoff_clauses and (len(cutoff_clauses) >= 2 or (len(cutoff_clauses) == 1 and getattr(cutoff_clauses[0], "group_id", -1) >= 0)))
    single_spotlight = (len(active_regs) == 1 and active_regs[0].mask is not None and bg_mode == "exact_mask")

    if (len(active_regs) < 2 and not single_spotlight and not has_neg and not has_gw and not has_cutoff) or img_len != h_tok * w_tok:
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)

    cond_flags = [True] * B if (cond_batch_mask is None or len(cond_batch_mask) != B) else list(cond_batch_mask)
    if not any(cond_flags):
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)
    img_end = img_start + img_len

    # O(1) Query-Masked Self-Spatial Comma-Clause Auto-Cutoff path (native BF16 matmul + chunked `:vl` LSE!)
    if has_cutoff and len(active_regs) < 2 and not single_spotlight:
        base_out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)
        out = base_out.clone()
        scale = 1.0 / math.sqrt(D)
        chunk_q = 512
        used_state_ss = False
        for bi in range(B):
            if not cond_flags[bi]:
                continue
            q_img = q_bhsd[bi:bi + 1, :, img_start:img_end, :]
            kb_t = k_bhsd[bi:bi + 1].transpose(-2, -1)
            vf_txt = v_bhsd[bi:bi + 1, :, txt_start:txt_start + vl, :].float()
            am = attn_mask[bi:bi + 1] if (attn_mask is not None and attn_mask.shape[0] == B) else attn_mask
            am_img = am[:, :, img_start:img_end, :] if (am is not None and am.ndim == 4 and am.shape[2] == S_tot) else am

            p_chunks = []
            for q0 in range(0, img_len, chunk_q):
                q1 = min(q0 + chunk_q, img_len)
                qc = q_img[:, :, q0:q1, :]
                l_all = (torch.matmul(qc, kb_t) * scale).float()
                if am_img is not None:
                    am_c = am_img[:, :, q0:q1, :] if (am_img.ndim == 4 and am_img.shape[2] == img_len) else am_img
                    if am_c.dtype == torch.bool:
                        l_all = l_all.masked_fill(~am_c, float("-inf"))
                    else:
                        l_all = l_all + am_c.float()
                lse = torch.logsumexp(l_all, dim=-1, keepdim=True)
                p_chunks.append(torch.exp(l_all[:, :, :, txt_start:txt_start + vl] - lse))
            P_txt = torch.cat(p_chunks, dim=2)  # [1, H, img_len, vl]
            delta = _compute_self_spatial_clause_delta(
                P_txt, vf_txt, cutoff_clauses,  # type: ignore[arg-type]
                h_tok=h_tok, w_tok=w_tok, valid_start=vs,
                w_own=cutoff_w_own, w_cross=cutoff_w_cross, tau=cutoff_tau,
                repel_scope=cutoff_scope,
                global_token_weights=gw_clean, neg_indices=neg_indices, w_neg=w_neg,
                non_content_indices=non_content_indices, step_progress=step_progress,
                ex_mode=cutoff_ex_mode,
                attn_state=(attn_state if not used_state_ss else None),
            )
            used_state_ss = True
            out[bi:bi + 1, :, img_start:img_end, :] = (out[bi:bi + 1, :, img_start:img_end, :].float() + delta).to(q_bhsd.dtype)
        return out

    blend_fields, bg_field = None, None
    if len(active_regs) >= 2 or single_spotlight:
        has_masks = all(r.mask is not None for r in active_regs)
        eff_mode = bg_mode if has_masks else "auto_lr"
        masks_list = [r.mask for r in active_regs] if has_masks else [torch.zeros(1, 2, 2)] * len(active_regs)
        blend_fields, bg_field = _get_cached_spatial_blend_fields(
            masks_list, h_tok, w_tok, bg_mode=eff_mode, feather=feather, tau=tau,
            device=q_bhsd.device, dtype=q_bhsd.dtype, auto_lr_no_masks=(not has_masks),
        )

    neg_raw_set = {int(i) for i in (neg_indices or []) if 0 <= int(i) < vl}
    K = len(active_regs)
    eff_cross_bias_ss = float(cross_mask_bias) if cross_mask_bias < 0.0 else (-4.0 if K >= 3 else 0.0)
    mplan = _get_compiled_multi_region_plan(
        active_regs, vl=vl, vs=vs, gw_clean=gw_clean, neg_set=neg_raw_set,
        non_content_indices=non_content_indices, w_neg=w_neg,
        single_spotlight=single_spotlight, device=q_bhsd.device,
        use_soft_cross_bias=(eff_cross_bias_ss < 0.0),
    )
    mu_keep_idx = mplan["mu_keep_idx"]
    base_idx, base_w = mplan["base_idx"], mplan["base_w"]
    steered_idx, reg_w = mplan["steered_idx"], mplan["reg_w"]
    spot_idx, spot_w = mplan["spot_idx"], mplan["spot_w"]

    # Fast Single-Stream MMDiT execution: NEVER compute redundant 4096-query `base_out` on overwritten `Q_img`!
    outs_ss: list[torch.Tensor] = []
    for bi in range(B):
        qb, kb, vb = q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1], v_bhsd[bi:bi + 1]
        am = attn_mask[bi:bi + 1] if (attn_mask is not None and attn_mask.shape[0] == B) else attn_mask
        if not cond_flags[bi]:
            outs_ss.append(F.scaled_dot_product_attention(qb, kb, vb, attn_mask=am))
            continue

        row_out = torch.empty_like(qb)
        if img_start > 0:
            am_pre = am[:, :, :img_start, :] if (am is not None and am.ndim == 4 and am.shape[2] == S_tot) else am
            row_out[:, :, :img_start, :] = F.scaled_dot_product_attention(qb[:, :, :img_start, :], kb, vb, attn_mask=am_pre)
        if img_end < S_tot:
            am_suf = am[:, :, img_end:, :] if (am is not None and am.ndim == 4 and am.shape[2] == S_tot) else am
            row_out[:, :, img_end:, :] = F.scaled_dot_product_attention(qb[:, :, img_end:, :], kb, vb, attn_mask=am_suf)

        q_img = qb[:, :, img_start:img_end, :]
        am_img = am[:, :, img_start:img_end, :] if (am is not None and am.ndim == 4 and am.shape[2] == S_tot) else am
        vf_txt = vb[:, :, txt_start:txt_start + vl, :].float()
        mu = vf_txt.index_select(2, mu_keep_idx).mean(dim=2, keepdim=True)

        if base_idx is not None:
            v_base = vb.clone()
            v_base[:, :, txt_start + base_idx, :] = (mu + base_w * (vf_txt.index_select(2, base_idx) - mu)).to(vb.dtype)
        else:
            v_base = vb

        if (K < 2 and not single_spotlight) or blend_fields is None:
            row_out[:, :, img_start:img_end, :] = F.scaled_dot_product_attention(q_img, kb, v_base, attn_mask=am_img)
            outs_ss.append(row_out)
            continue

        V_regs = v_base.expand(K, -1, -1, -1).clone()
        if steered_idx is not None:
            V_regs[:, :, txt_start + steered_idx, :] = (mu + reg_w * (vf_txt.index_select(2, steered_idx) - mu)).to(vb.dtype)

        if am_img is None:
            if eff_cross_bias_ss < 0.0:
                m_ss = torch.zeros((K, 1, 1, S_k), device=q_img.device, dtype=q_img.dtype)
                for ri, c_set in enumerate(mplan["cross_sets"]):
                    if c_set:
                        m_ss[ri, 0, 0, [txt_start + i for i in c_set]] = eff_cross_bias_ss
            else:
                m_ss = None
            if bg_field is not None:
                if single_spotlight and spot_idx is not None:
                    v_bg = v_base.clone()
                    v_bg[:, :, txt_start + spot_idx, :] = (mu + spot_w * (vf_txt.index_select(2, spot_idx) - mu)).to(vb.dtype)
                else:
                    v_bg = v_base
                m_all = torch.cat([m_ss, torch.zeros((1, 1, 1, S_k), device=q_img.device, dtype=q_img.dtype)], dim=0) if m_ss is not None else None
                O_all = F.scaled_dot_product_attention(
                    q_img.expand(K + 1, -1, -1, -1), kb.expand(K + 1, -1, -1, -1), torch.cat([V_regs, v_bg], dim=0),
                    attn_mask=m_all,
                )
                acc = (blend_fields.squeeze(1) * O_all[:K]).sum(dim=0, keepdim=True) + bg_field * O_all[K:K + 1]
            else:
                O_regs = F.scaled_dot_product_attention(
                    q_img.expand(K, -1, -1, -1), kb.expand(K, -1, -1, -1), V_regs,
                    attn_mask=m_ss,
                )
                acc = (blend_fields.squeeze(1) * O_regs).sum(dim=0, keepdim=True)
            row_out[:, :, img_start:img_end, :] = acc.to(q_bhsd.dtype)
        else:
            acc = torch.zeros_like(q_img)
            for ri in range(K):
                am_r = am_img
                c_set = mplan["cross_sets"][ri]
                if eff_cross_bias_ss < 0.0 and c_set:
                    b_vec = torch.zeros((1, 1, 1, S_k), device=q_img.device, dtype=q_img.dtype)
                    b_vec[:, :, :, [txt_start + i for i in c_set]] = float(eff_cross_bias_ss)
                    am_r = b_vec if am_r is None else (am_r + b_vec)
                out_r = F.scaled_dot_product_attention(q_img, kb, V_regs[ri:ri + 1], attn_mask=am_r)
                acc = acc + blend_fields[ri] * out_r
            if bg_field is not None:
                if single_spotlight and spot_idx is not None:
                    v_bg = v_base.clone()
                    v_bg[:, :, txt_start + spot_idx, :] = (mu + spot_w * (vf_txt.index_select(2, spot_idx) - mu)).to(vb.dtype)
                else:
                    v_bg = v_base
                acc = acc + bg_field * F.scaled_dot_product_attention(q_img, kb, v_bg, attn_mask=am_img)
            row_out[:, :, img_start:img_end, :] = acc

        outs_ss.append(row_out)

    return torch.cat(outs_ss, dim=0)


def apply_minimax_h3_vgate_attention(
    q_bhsd: torch.Tensor,         # [B, H, S_tot, D] post-RMSNorm & post-MM-RoPE
    k_bhsd: torch.Tensor,         # [B, H, S_tot, D] post-RMSNorm & post-MM-RoPE
    v_bhsd: torch.Tensor,         # [B, H, S_tot, D]
    orig_attn_fn,                 # native `attention_function(q, k, v, heads, skip_reshape=True)` -> [B, S_q, H*D]
    heads: int,
    txt_start: int,
    txt_len: int,
    vid_start: int,
    vid_len: int,
    latent_t: int,
    h_tok: int,
    w_tok: int,
    regions: Sequence[RegionSpec],
    valid_len: int = 512,
    valid_start: int = 0,
    bg_mode: str = "voronoi_soft",
    feather: int = 2,
    tau: float = 0.08,
    neg_indices: Optional[Sequence[int]] = None,
    w_neg: float = -3.0,
    global_token_weights: Optional[dict[int, float]] = None,
    cutoff_clauses: Optional[Sequence[CutoffClauseSpec]] = None,
    cutoff_w_own: float = 1.6,
    cutoff_w_cross: float = -1.2,
    cutoff_tau: float = 0.25,
    cutoff_scope: str = "color_only",
    aud_start: Optional[int] = None,
    aud_len: int = 0,
    steer_audio_global: bool = True,
    cond_batch_mask: Optional[Sequence[bool]] = None,
    non_content_indices: Optional[Sequence[int]] = None,
    step_progress: float = 0.5,
    cutoff_ex_mode: str = "auto",
    attn_state: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Ultra-Low-VRAM Query-Masked Spatio-Temporal V-Gate for `MiniMax-H3` & `MiniMax-H3-Image` (`CFG = 1.0` & `CFG > 1.0`).

    Packed single-stream sequence in `MiniMaxH3Model` / `MiniMaxH3ImageModel`:
      - `MiniMax-H3-Image`: `[text (0..text_len) | ref_img (optional) | video (T=1, H_p, W_p)]`
      - `MiniMax-H3` (AV):  `[text (0..text_len) | cond/ref (optional) | audio (2*audio_t) | video (T=latent_t, H_p, W_p)]`
    """
    B, H, S_tot, D = q_bhsd.shape
    frame_rows = int(h_tok) * int(w_tok)
    eff_t = max(1, int(latent_t))
    if txt_len <= 0 or vid_len <= 0 or vid_len != eff_t * frame_rows:
        return orig_attn_fn(q_bhsd, k_bhsd, v_bhsd, heads, skip_reshape=True)

    # Multi-batch / CFG > 1.0 support: dispatch row-by-row cleanly
    if B > 1:
        cond_flags = [True] * B if (cond_batch_mask is None or len(cond_batch_mask) != B) else list(cond_batch_mask)
        rows = []
        for bi in range(B):
            if not cond_flags[bi]:
                rows.append(orig_attn_fn(q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1], v_bhsd[bi:bi + 1], heads, skip_reshape=True))
            else:
                rows.append(apply_minimax_h3_vgate_attention(
                    q_bhsd[bi:bi + 1], k_bhsd[bi:bi + 1], v_bhsd[bi:bi + 1],
                    orig_attn_fn=orig_attn_fn, heads=heads,
                    txt_start=txt_start, txt_len=txt_len, vid_start=vid_start, vid_len=vid_len,
                    latent_t=latent_t, h_tok=h_tok, w_tok=w_tok, regions=regions,
                    valid_len=valid_len, valid_start=valid_start, bg_mode=bg_mode,
                    feather=feather, tau=tau, neg_indices=neg_indices, w_neg=w_neg,
                    global_token_weights=global_token_weights, cutoff_clauses=cutoff_clauses,
                    cutoff_w_own=cutoff_w_own, cutoff_w_cross=cutoff_w_cross,
                    cutoff_tau=cutoff_tau, cutoff_scope=cutoff_scope,
                    aud_start=aud_start, aud_len=aud_len, steer_audio_global=steer_audio_global,
                    non_content_indices=non_content_indices, step_progress=step_progress,
                    cutoff_ex_mode=cutoff_ex_mode, attn_state=(attn_state if bi == 0 else None),
                ))
        return torch.cat(rows, dim=0)

    # Vision-prefix alignment: user text tokens always sit at the tail of `[txt_start : txt_start + txt_len]`
    p_len = int(valid_len)
    vis_prefix = max(0, int(txt_len) - p_len) if p_len > 0 else 0
    vl = min(p_len, int(txt_len) - vis_prefix)
    if vl <= 0:
        return orig_attn_fn(q_bhsd, k_bhsd, v_bhsd, heads, skip_reshape=True)
    vs = min(max(int(valid_start), 0), max(vl - 1, 0))
    p0 = int(txt_start) + vis_prefix
    p1 = p0 + vl

    active_regs = [r for r in regions if len(r.token_indices) > 0 and r.weight > 0.0]
    neg_local = {int(i) for i in (neg_indices or []) if 0 <= int(i) < vl}
    gw_clean = {int(i): float(w) for i, w in (global_token_weights or {}).items() if 0 <= int(i) < vl}
    has_neg = bool(neg_local)
    has_gw = bool(gw_clean)
    has_cutoff = bool(cutoff_clauses and (len(cutoff_clauses) >= 2 or (len(cutoff_clauses) == 1 and getattr(cutoff_clauses[0], "group_id", -1) >= 0)))
    single_spotlight = (len(active_regs) == 1 and active_regs[0].mask is not None and bg_mode == "exact_mask")

    if len(active_regs) < 2 and not single_spotlight and not has_neg and not has_gw and not has_cutoff:
        return orig_attn_fn(q_bhsd, k_bhsd, v_bhsd, heads, skip_reshape=True)

    vid_end = int(vid_start) + int(vid_len)

    # ---- PATH A: O(1) Memory-Bounded Pooled + Head-Chunked LSE Self-Spatial Auto-Cutoff ----
    if has_cutoff and len(active_regs) < 2 and not single_spotlight:
        base_flat = orig_attn_fn(q_bhsd, k_bhsd, v_bhsd, heads, skip_reshape=True)  # [1, S_tot, H*D]
        warm = min(max((float(step_progress) - 0.08) / 0.12, 0.0), 1.0)
        if warm <= 1e-4 and not has_gw and not has_neg:
            return base_flat

        vf_txt = v_bhsd[:, :, p0:p1, :].float()                                      # [1, H, vl, D]
        kb_txt_t = k_bhsd[:, :, p0:p1, :].float().transpose(-2, -1)                  # [1, H, D, vl]
        scale = 1.0 / math.sqrt(D)

        garment_all = {int(i) for c in cutoff_clauses for i in getattr(c, "garment_indices", []) if 0 <= int(i) < vl}  # type: ignore[union-attr]
        if cutoff_scope == "color_only":
            steered_for_mu = {int(i) for c in cutoff_clauses for i in c.target_indices if 0 <= int(i) < vl}  # type: ignore[union-attr]
        else:
            steered_for_mu = {int(i) for c in cutoff_clauses for i in c.anchor_indices if 0 <= int(i) < vl and int(i) not in garment_all}  # type: ignore[union-attr]
        neg_like_c = neg_local | {i for i, wv in gw_clean.items() if wv <= 0.0}
        mu = _compute_safe_mu_shared(
            vf_txt, vs=vs, vl=vl,
            steered_indices=steered_for_mu | set(gw_clean.keys()),
            neg_like_indices=neg_like_c,
            non_content_indices=non_content_indices,
        )

        # 2. Compute RP Prompt-EX attention masks on a lightweight spatial grid (<= 32x32, < 2 MB VRAM!)
        G = len(cutoff_clauses)  # type: ignore[arg-type]
        cplan_mm = _get_compiled_self_spatial_plan(
            cutoff_clauses, vl=vl, vs=vs, repel_scope=cutoff_scope,  # type: ignore[arg-type]
            gw_clean=gw_clean, neg_set=neg_local,
            non_content_indices=non_content_indices, device=q_bhsd.device,
        )
        ex_low_mm = (cutoff_ex_mode or "auto").strip().lower()
        eff_ex_mm = "prompt" if ex_low_mm == "prompt" else (
            ("prompt_ex_order" if cplan_mm["has_break_groups"] else "prompt_ex_auto_area")
            if ex_low_mm in ("prompt_ex", "prompt-ex", "prompt_ex_order") else "prompt_ex_auto_area"
        )
        if warm > 1e-4:
            q_vid_5d = q_bhsd[:, :, vid_start:vid_end, :].view(1, H, eff_t, h_tok, w_tok, D)
            q_2d = q_vid_5d.mean(dim=2)
            ph, pw = min(h_tok, 32), min(w_tok, 32)
            if ph < h_tok or pw < w_tok:
                q_pool = F.adaptive_avg_pool2d(
                    q_2d.permute(0, 1, 4, 2, 3).reshape(H * D, h_tok, w_tok), (ph, pw)
                ).reshape(1, H, D, ph * pw).permute(0, 1, 3, 2).float()
            else:
                q_pool = q_2d.reshape(1, H, ph * pw, D).float()

            P_pool = F.softmax(torch.matmul(q_pool, kb_txt_t) * scale, dim=-1).mean(dim=1)[0]
            W_anc_mm = cplan_mm["W_grp"] if cplan_mm["has_break_groups"] else cplan_mm["W_noun"]
            K_anc_mm = int(W_anc_mm.shape[1])
            pool_map = torch.matmul(P_pool, W_anc_mm).transpose(0, 1).view(K_anc_mm, ph, pw)
            m_open_2d, m_other_2d = _resolve_clause_open_other_masks(pool_map, cplan_mm, h_tok, w_tok, frame_rows, eff_ex_mm)
            w_bg_mm = 1.0 if cplan_mm["has_break_groups"] else 0.35
            m_uncl_mm = (1.0 - (m_open_2d + m_other_2d).clamp(0.0, 1.0))
            dw_2d = warm * (
                m_open_2d * (float(cutoff_w_own) - 1.0)
                + m_other_2d * (float(cutoff_w_cross) - 1.0)
                + m_uncl_mm * (w_bg_mm - 1.0)
            )
            dw_full = dw_2d.repeat(1, eff_t) if eff_t > 1 else dw_2d
        else:
            dw_full = torch.zeros((G, vid_len), device=q_bhsd.device, dtype=torch.float32)

        exclude_global = set(gw_clean.keys()) | neg_local
        clause_toks = []
        if warm > 1e-4:
            for gi, c in enumerate(cutoff_clauses):  # type: ignore[union-attr]
                g_prot = set(getattr(c, "garment_indices", []) or [])
                raw_t = c.target_indices if cutoff_scope == "color_only" else c.anchor_indices
                toks = [int(i) for i in raw_t if 0 <= int(i) < vl and int(i) not in exclude_global and int(i) not in g_prot]
                if toks:
                    clause_toks.append((gi, toks))
        n_list = sorted(neg_local - set(gw_clean.keys()))

        q_vid = q_bhsd[:, :, vid_start:vid_end, :]
        vid_out_bhsd = base_flat[:, vid_start:vid_end, :].view(1, vid_len, H, D).permute(0, 2, 1, 3).float()
        chunk_h = 8
        chunk_q = 256
        for h0 in range(0, H, chunk_h):
            h1 = min(h0 + chunk_h, H)
            kb_h_t = k_bhsd[:, h0:h1, :, :].float().transpose(-2, -1)
            vf_h = vf_txt[:, h0:h1, :, :]
            mu_h = mu[:, h0:h1, :, :]
            for q0 in range(0, vid_len, chunk_q):
                q1 = min(q0 + chunk_q, vid_len)
                qc = q_vid[:, h0:h1, q0:q1, :].float()
                l_all = torch.matmul(qc, kb_h_t) * scale
                lse = torch.logsumexp(l_all, dim=-1, keepdim=True)
                P_c = torch.exp(l_all[:, :, :, p0:p1] - lse)
                d_c = torch.zeros((1, h1 - h0, q1 - q0, D), device=q_bhsd.device, dtype=torch.float32)
                for gi, toks in clause_toks:
                    dw_q = dw_full[gi, q0:q1].view(1, 1, q1 - q0, 1)
                    d_c = d_c + dw_q * torch.matmul(P_c[:, :, :, toks], vf_h[:, :, toks, :] - mu_h)
                for idx, wv in gw_clean.items():
                    d_c = d_c + (wv - 1.0) * torch.matmul(P_c[:, :, :, idx:idx + 1], vf_h[:, :, idx:idx + 1, :] - mu_h)
                if n_list:
                    d_c = d_c + (float(w_neg) - 1.0) * torch.matmul(P_c[:, :, :, n_list], vf_h[:, :, n_list, :] - mu_h)
                vid_out_bhsd[:, h0:h1, q0:q1, :] = vid_out_bhsd[:, h0:h1, q0:q1, :] + d_c

        out_flat = base_flat.clone()
        out_flat[:, vid_start:vid_end, :] = vid_out_bhsd.to(base_flat.dtype).permute(0, 2, 1, 3).contiguous().view(1, vid_len, H * D)
        return out_flat

    # ---- PATH B: Regional Prompter / Color Mask / Comma Multi-Char / Global NegPiP & Auto-Neg ----
    v_txt_orig = v_bhsd[:, :, p0:p1, :].clone()
    vf_txt = v_txt_orig.float()

    all_reg_local = {int(i) for r in active_regs for i in r.token_indices if 0 <= int(i) < vl}
    all_local_w = {int(i) for r in active_regs for i in r.local_token_weights.keys() if 0 <= int(i) < vl}
    other_neg_local = {int(i) for r in active_regs for i, wv in r.local_token_weights.items() if 0 <= int(i) < vl and float(wv) <= 0.0}
    nc_mm = {int(i) for i in (non_content_indices or []) if 0 <= int(i) < vl}
    all_prot_cross = {int(i) for r in active_regs for i in getattr(r, "protected_cross_indices", set()) if 0 <= int(i) < vl}
    all_neut_cross = {int(i) for r in active_regs for i in getattr(r, "neutral_cross_indices", set()) if 0 <= int(i) < vl} | nc_mm
    gw_local = set(gw_clean.keys())
    neg_like_b = (neg_local - nc_mm) | other_neg_local | {i for i, wv in gw_clean.items() if wv <= 0.0}

    mu = _compute_safe_mu_shared(
        vf_txt, vs=vs, vl=vl,
        steered_indices=set() if len(active_regs) >= 2 else ((all_reg_local - all_neut_cross) | all_local_w | gw_local),
        neg_like_indices=neg_like_b,
        non_content_indices=non_content_indices,
    )

    # Precompute global-steered text V slice (`v_base_txt`: applies global NegPiP & Auto-Negation)
    v_base_txt = v_txt_orig.clone()
    if has_gw:
        for idx, wv in gw_clean.items():
            v_base_txt[:, :, idx, :] = (mu[:, :, 0, :] + wv * (vf_txt[:, :, idx, :] - mu[:, :, 0, :])).to(v_bhsd.dtype)
    if has_neg:
        for idx in (neg_local - gw_local):
            v_base_txt[:, :, idx, :] = (mu[:, :, 0, :] + float(w_neg) * (vf_txt[:, :, idx, :] - mu[:, :, 0, :])).to(v_bhsd.dtype)

    try:
        # 1. Non-video prefix (`0 .. vid_start`: text, cond/ref, and optional audio) with untouched V!
        out_parts = []
        if vid_start > 0:
            out_pre = orig_attn_fn(q_bhsd[:, :, :vid_start, :], k_bhsd, v_bhsd, heads, skip_reshape=True)
            # Optionally steer audio queries on global NegPiP / natural-language negation (e.g. `no music`)
            if (
                steer_audio_global
                and (has_gw or has_neg)
                and aud_start is not None
                and aud_len > 0
                and 0 <= aud_start < aud_start + aud_len <= vid_start
            ):
                v_bhsd[:, :, p0:p1, :] = v_base_txt
                out_aud = orig_attn_fn(q_bhsd[:, :, aud_start:aud_start + aud_len, :], k_bhsd, v_bhsd, heads, skip_reshape=True)
                out_pre = out_pre.clone()
                out_pre[:, aud_start:aud_start + aud_len, :] = out_aud
            out_parts.append(out_pre)

        # 2. Target video / image queries (`vid_start .. vid_end`, 1 or `latent_t` frames!)
        q_vid = q_bhsd[:, :, vid_start:vid_end, :]
        if len(active_regs) < 2 and not single_spotlight:
            v_bhsd[:, :, p0:p1, :] = v_base_txt
            out_vid = orig_attn_fn(q_vid, k_bhsd, v_bhsd, heads, skip_reshape=True)
        else:
            has_masks = all(r.mask is not None for r in active_regs)
            eff_mode = bg_mode if has_masks else "auto_lr"
            masks_list = [r.mask for r in active_regs] if has_masks else [torch.zeros(1, 2, 2)] * len(active_regs)
            blend_2d, bg_2d = build_spatial_blend_fields(
                masks_list, h_tok, w_tok, bg_mode=eff_mode, feather=feather, tau=tau,
                device=q_bhsd.device, dtype=torch.float32,
            )  # blend_2d: [K, 1, 1, frame_rows, 1]
            # Broadcast 2D spatial weights across `eff_t` frames -> [K, 1, vid_len, 1]
            blend_flat = blend_2d.squeeze(1)  # [K, 1, frame_rows, 1]
            if eff_t > 1:
                blend_flat = blend_flat.repeat(1, 1, eff_t, 1)

            acc_vid = torch.zeros((1, vid_len, H * D), device=q_bhsd.device, dtype=torch.float32)
            for ri, reg in enumerate(active_regs):
                vr_txt = v_base_txt.clone()
                own_local = {int(i) for i in reg.token_indices if 0 <= int(i) < vl and int(i) not in neg_local and int(i) not in gw_local}
                cross_local = (all_reg_local - own_local) - neg_local - gw_local
                w_o = 1.0 + (float(reg.w_own) - 1.0) * float(reg.weight)
                w_c_raw = 1.0 + (float(reg.w_cross) - 1.0) * float(reg.weight)
                w_c = (w_c_raw / float(len(active_regs) - 1)) if (len(active_regs) > 2 and w_c_raw < 0.0) else w_c_raw
                for idx in own_local:
                    if idx in all_neut_cross:
                        continue
                    vr_txt[:, :, idx, :] = (mu[:, :, 0, :] + w_o * (vf_txt[:, :, idx, :] - mu[:, :, 0, :])).to(v_bhsd.dtype)
                for idx in cross_local:
                    if idx in all_neut_cross:
                        continue
                    w_eff = 0.0 if idx in other_neg_local else (max(w_c, 0.25) if idx in all_prot_cross else w_c)
                    vr_txt[:, :, idx, :] = (mu[:, :, 0, :] + w_eff * (vf_txt[:, :, idx, :] - mu[:, :, 0, :])).to(v_bhsd.dtype)
                for idx, w_loc in reg.local_token_weights.items():
                    if 0 <= int(idx) < vl:
                        vr_txt[:, :, int(idx), :] = (mu[:, :, 0, :] + float(w_loc) * (vf_txt[:, :, int(idx), :] - mu[:, :, 0, :])).to(v_bhsd.dtype)

                v_bhsd[:, :, p0:p1, :] = vr_txt
                out_r = orig_attn_fn(q_vid, k_bhsd, v_bhsd, heads, skip_reshape=True)
                acc_vid = acc_vid + blend_flat[ri] * out_r.float()

            if bg_2d is not None:
                bg_flat = bg_2d.squeeze(0)  # [1, frame_rows, 1]
                if eff_t > 1:
                    bg_flat = bg_flat.repeat(1, eff_t, 1)
                if single_spotlight:
                    v_bg_txt = v_base_txt.clone()
                    reg0 = active_regs[0]
                    w_c0 = 1.0 + (float(reg0.w_cross) - 1.0) * float(reg0.weight)
                    for idx in {int(i) for i in reg0.token_indices if 0 <= int(i) < vl and int(i) not in neg_local and int(i) not in gw_local}:
                        v_bg_txt[:, :, idx, :] = (mu[:, :, 0, :] + w_c0 * (vf_txt[:, :, idx, :] - mu[:, :, 0, :])).to(v_bhsd.dtype)
                    v_bhsd[:, :, p0:p1, :] = v_bg_txt
                else:
                    v_bhsd[:, :, p0:p1, :] = v_base_txt
                out_bg = orig_attn_fn(q_vid, k_bhsd, v_bhsd, heads, skip_reshape=True)
                acc_vid = acc_vid + bg_flat * out_bg.float()

            out_vid = acc_vid.to(q_bhsd.dtype)
        out_parts.append(out_vid)

        # 3. Optional trailing tokens after `vid_end` (if any custom layout ever appends rows)
        if vid_end < S_tot:
            v_bhsd[:, :, p0:p1, :] = v_txt_orig
            out_parts.append(orig_attn_fn(q_bhsd[:, :, vid_end:, :], k_bhsd, v_bhsd, heads, skip_reshape=True))

        return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=1)
    finally:
        v_bhsd[:, :, p0:p1, :] = v_txt_orig


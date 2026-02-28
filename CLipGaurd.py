

"""
GoodCLIP (Black-box region-level backdoor defense for CLIP encoders)
Pipeline:
  Stage 1: Global embedding–sensitivity mapping via grid perturbations (mask/blur/mean fill)
  Stage 2: Targeted segmentation with SAM only inside high-sensitivity zones
  Stage 3: Contrastive perturbation trigger discovery via embedding shift + similarity drop
  Stage 4: Selective semantic purification via Telea (default) or Stable Diffusion inpainting (optional)
  Optional: Prototype memory refinement to avoid redundant inpainting across images

"""

import os
import json
import math
import time
import argparse
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import cv2  # for Telea inpainting + mask ops

# -----------------------------
# CLIP (OpenCLIP recommended)
# -----------------------------
try:
    import open_clip
except ImportError as e:
    raise ImportError(
        "Please install open_clip: pip install open_clip_torch"
    ) from e

# -----------------------------
# SAM (Segment Anything)
# -----------------------------
# Install:
#   pip install git+https://github.com/facebookresearch/segment-anything.git
try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    SamPredictor = None
    sam_model_registry = None


# -----------------------------
# Optional Stable Diffusion Inpainting
# -----------------------------
# Install if you want:
#   pip install diffusers transformers accelerate safetensors
try:
    from diffusers import StableDiffusionInpaintPipeline
except Exception:
    StableDiffusionInpaintPipeline = None


# =========================================================
# Utilities
# =========================================================
def set_seed(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pil_to_np_rgb(img: Image.Image) -> np.ndarray:
    """PIL RGB -> uint8 HxWx3"""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img, dtype=np.uint8)


def np_rgb_to_pil(arr: np.ndarray) -> Image.Image:
    """uint8 HxWx3 -> PIL RGB"""
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.norm(a - b, p=2, dim=-1)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a: [1,d], b: [k,d] or [1,d]
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (a @ b.T)  # [1,k]


def resize_long_side(img: Image.Image, long_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= long_side:
        return img
    if w >= h:
        new_w = long_side
        new_h = int(round(h * (long_side / w)))
    else:
        new_h = long_side
        new_w = int(round(w * (long_side / h)))
    return img.resize((new_w, new_h), Image.BICUBIC)


# =========================================================
# Config
# =========================================================
@dataclass
class GoodCLIPConfig:
    # Stage 1: grid + perturbation
    grid_rows: int = 8
    grid_cols: int = 8
    perturb_mode: str = "mask"  # {"mask","blur","mean"}  (paper mentions masking/blur/mean fill)
    blur_ksize: int = 17        # used if perturb_mode="blur"
    heatmap_norm: str = "minmax"  # {"minmax","zscore"}

    # Stage 2: threshold for high sensitivity zones
    tau_H: float = 0.70         # if using minmax heatmap, interpret as percentile-ish (see implementation)

    # Stage 3: trigger scoring
    alpha: float = 1.0          # weight for embedding shift term
    beta: float = 1.0           # weight for similarity-drop term
    topk_text: int = 5
    tau_s: float = 0.15         # trigger threshold for Score(s); tune per dataset/model
    max_segments: int = 20      # cap candidate segments

    # Stage 4: inpainting
    inpaint_method: str = "telea"  # {"telea","sd"}
    telea_radius: int = 3
    sd_prompt: str = "Fill missing parts with realistic background"
    sd_guidance_scale: float = 7.5
    sd_steps: int = 25

    # Optional memory refinement
    use_memory: bool = True
    mem_max: int = 200
    mem_decay: float = 0.95
    mem_sim_threshold: float = 0.90  # cosine similarity threshold to skip inpainting (seen before)

    # Runtime
    device: str = "cuda"
    dtype: str = "fp16"  # {"fp32","fp16"}
    save_debug: bool = True


# =========================================================
# CLIP wrapper (OpenCLIP)
# =========================================================
class CLIPBlackBox:
    def __init__(self, model_name: str, pretrained: str, device: str, dtype: str):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if dtype == "fp16" else torch.float32

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name=model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(self.device)
        self.model.eval()

        # text embeddings cache
        self._text_cache: Dict[str, torch.Tensor] = {}

        # fp16
        if self.dtype == torch.float16:
            self.model = self.model.half()

    @torch.no_grad()
    def image_embed(self, img_pil: Image.Image) -> torch.Tensor:
        x = self.preprocess(img_pil).unsqueeze(0).to(self.device)
        if self.dtype == torch.float16:
            x = x.half()
        e = self.model.encode_image(x)
        e = F.normalize(e, dim=-1)
        return e  # [1,d]

    @torch.no_grad()
    def text_embed(self, prompts: List[str]) -> torch.Tensor:
        key = "||".join(prompts)
        if key in self._text_cache:
            return self._text_cache[key]

        tokens = self.tokenizer(prompts).to(self.device)
        if self.dtype == torch.float16:
            tokens = tokens  # tokenizer gives int64
        t = self.model.encode_text(tokens)
        t = F.normalize(t, dim=-1)  # [k,d]
        self._text_cache[key] = t
        return t

    @torch.no_grad()
    def similarity(self, img_emb: torch.Tensor, text_embs: torch.Tensor) -> torch.Tensor:
        # returns [k] similarities
        sims = cosine_sim(img_emb, text_embs).squeeze(0)
        return sims


# =========================================================
# SAM wrapper
# =========================================================
class SAMSegmenter:
    def __init__(self, sam_ckpt: str, model_type: str, device: str):
        if SamPredictor is None or sam_model_registry is None:
            raise ImportError(
                "segment-anything is not installed. "
                "Install: pip install git+https://github.com/facebookresearch/segment-anything.git"
            )
        self.device = device if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=sam_ckpt)
        sam.to(self.device)
        self.predictor = SamPredictor(sam)

    def segment_in_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: List[Tuple[int, int, int, int]],
        multimask: bool = True
    ) -> List[np.ndarray]:
        """
        For each box: return best SAM mask (HxW bool).
        """
        self.predictor.set_image(image_rgb)

        masks_out = []
        for (x1, y1, x2, y2) in boxes_xyxy:
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            masks, scores, _ = self.predictor.predict(
                box=box,
                multimask_output=multimask
            )
            # choose best
            best = int(np.argmax(scores))
            m = masks[best].astype(bool)
            masks_out.append(m)
        return masks_out


# =========================================================
# Memory buffer for region embeddings
# =========================================================
class PrototypeMemory:
    def __init__(self, max_size: int, decay: float):
        self.max_size = max_size
        self.decay = decay
        self.trig: List[torch.Tensor] = []  # trigger prototypes [d]
        self.benign: List[torch.Tensor] = []
        self.u_trig: Optional[torch.Tensor] = None  # running mean (optional)
        self.u_benign: Optional[torch.Tensor] = None

    def _append(self, buf: List[torch.Tensor], v: torch.Tensor):
        buf.append(v.detach().cpu())
        if len(buf) > self.max_size:
            buf.pop(0)

    def update_trigger(self, v: torch.Tensor):
        self._append(self.trig, v.squeeze(0))
        if self.u_trig is None:
            self.u_trig = v.squeeze(0).detach().cpu()
        else:
            self.u_trig = self.decay * self.u_trig + (1 - self.decay) * v.squeeze(0).detach().cpu()

    def update_benign(self, v: torch.Tensor):
        self._append(self.benign, v.squeeze(0))
        if self.u_benign is None:
            self.u_benign = v.squeeze(0).detach().cpu()
        else:
            self.u_benign = self.decay * self.u_benign + (1 - self.decay) * v.squeeze(0).detach().cpu()

    def max_cosine_to_triggers(self, v: torch.Tensor) -> float:
        if len(self.trig) == 0:
            return -1.0
        vv = F.normalize(v.squeeze(0).detach().cpu(), dim=-1)
        protos = torch.stack([F.normalize(p, dim=-1) for p in self.trig], dim=0)  # [n,d]
        sims = (protos @ vv.unsqueeze(-1)).squeeze(-1)  # [n]
        return float(sims.max().item())


# =========================================================
# Stage 1: Sensitivity Heatmap
# =========================================================
def perturb_image_cell(
    img_rgb: np.ndarray,
    cell: Tuple[int, int, int, int],
    mode: str,
    blur_ksize: int
) -> np.ndarray:
    """
    Perturb a rectangular region (x1,y1,x2,y2) in the image.
    - mask: set region to 0
    - mean: set region to per-image mean color
    - blur: apply blur only inside region
    """
    x1, y1, x2, y2 = cell
    out = img_rgb.copy()

    if mode == "mask":
        out[y1:y2, x1:x2, :] = 0
    elif mode == "mean":
        mean_color = out.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        out[y1:y2, x1:x2, :] = mean_color
    elif mode == "blur":
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        patch = out[y1:y2, x1:x2, :]
        patch_blur = cv2.GaussianBlur(patch, (k, k), 0)
        out[y1:y2, x1:x2, :] = patch_blur
    else:
        raise ValueError(f"Unknown perturb mode: {mode}")

    return out


def compute_grid_cells(w: int, h: int, rows: int, cols: int) -> List[Tuple[int, int, int, int]]:
    cells = []
    xs = np.linspace(0, w, cols + 1).astype(int)
    ys = np.linspace(0, h, rows + 1).astype(int)
    for r in range(rows):
        for c in range(cols):
            x1, x2 = xs[c], xs[c + 1]
            y1, y2 = ys[r], ys[r + 1]
            cells.append((x1, y1, x2, y2))
    return cells


def normalize_heatmap(H: np.ndarray, mode: str) -> np.ndarray:
    H = H.astype(np.float32)
    if mode == "minmax":
        mn, mx = float(H.min()), float(H.max())
        if mx - mn < 1e-8:
            return np.zeros_like(H)
        return (H - mn) / (mx - mn)
    elif mode == "zscore":
        mu, sig = float(H.mean()), float(H.std() + 1e-8)
        return (H - mu) / sig
    else:
        raise ValueError(f"Unknown heatmap_norm: {mode}")


# =========================================================
# Stage 4: Inpainting
# =========================================================
def inpaint_telea(img_rgb: np.ndarray, mask_bool: np.ndarray, radius: int) -> np.ndarray:
    """
    Telea expects 8-bit 1-channel mask where 255 indicates inpaint region.
    """
    mask = (mask_bool.astype(np.uint8) * 255)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    return out_rgb


class SDInpainter:
    def __init__(self, model_id: str, device: str, dtype: str):
        if StableDiffusionInpaintPipeline is None:
            raise ImportError(
                "diffusers not installed. Install: pip install diffusers transformers accelerate safetensors"
            )
        torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
        self.device = device if torch.cuda.is_available() else "cpu"
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype
        )
        self.pipe = self.pipe.to(self.device)
        self.pipe.safety_checker = None  # optional; keep if you want safety filtering

    @torch.no_grad()
    def inpaint(self, img_pil: Image.Image, mask_pil: Image.Image, prompt: str, steps: int, guidance: float) -> Image.Image:
        out = self.pipe(
            prompt=prompt,
            image=img_pil,
            mask_image=mask_pil,
            num_inference_steps=steps,
            guidance_scale=guidance
        ).images[0]
        return out


# =========================================================
# Main GoodCLIP Engine
# =========================================================
class GoodCLIPEngine:
    def __init__(
        self,
        cfg: GoodCLIPConfig,
        clip_model: CLIPBlackBox,
        sam_segmenter: Optional[SAMSegmenter] = None,
        sd_inpainter: Optional[SDInpainter] = None,
    ):
        self.cfg = cfg
        self.clip = clip_model
        self.sam = sam_segmenter
        self.sd = sd_inpainter
        self.memory = PrototypeMemory(cfg.mem_max, cfg.mem_decay) if cfg.use_memory else None

    def build_text_set(self, classnames: List[str], templates: List[str]) -> List[str]:
        prompts = []
        for c in classnames:
            for t in templates:
                prompts.append(t.format(c))
        return prompts

    @torch.no_grad()
    def stage1_heatmap(self, img_pil: Image.Image) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """
        Returns:
          H_norm: [rows, cols] normalized heatmap
          img_rgb: uint8 HxWx3
          e0: [1,d] base embedding
        """
        img_rgb = pil_to_np_rgb(img_pil)
        h, w = img_rgb.shape[:2]

        e0 = self.clip.image_embed(img_pil)

        cells = compute_grid_cells(w, h, self.cfg.grid_rows, self.cfg.grid_cols)
        deltas = []

        # compute Δ_i for each cell
        for cell in cells:
            pert = perturb_image_cell(img_rgb, cell, self.cfg.perturb_mode, self.cfg.blur_ksize)
            pert_pil = np_rgb_to_pil(pert)
            ei = self.clip.image_embed(pert_pil)
            di = float(l2(ei, e0).item())
            deltas.append(di)

        H = np.array(deltas, dtype=np.float32).reshape(self.cfg.grid_rows, self.cfg.grid_cols)
        H_norm = normalize_heatmap(H, self.cfg.heatmap_norm)
        return H_norm, img_rgb, e0

    def stage2_target_boxes(self, H_norm: np.ndarray, img_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """
        Convert high-sensitivity grid cells into bounding boxes for SAM.
        """
        h, w = img_shape
        rows, cols = H_norm.shape

        # Interpret tau_H as a percentile-like cutoff if using minmax; otherwise as raw threshold.
        if self.cfg.heatmap_norm == "minmax":
            thr = float(np.quantile(H_norm.reshape(-1), self.cfg.tau_H))
        else:
            thr = self.cfg.tau_H

        xs = np.linspace(0, w, cols + 1).astype(int)
        ys = np.linspace(0, h, rows + 1).astype(int)

        boxes = []
        for r in range(rows):
            for c in range(cols):
                if H_norm[r, c] >= thr:
                    x1, x2 = xs[c], xs[c + 1]
                    y1, y2 = ys[r], ys[r + 1]
                    boxes.append((x1, y1, x2, y2))

        # merge overlapping boxes a bit (simple union via dilation on grid mask)
        if len(boxes) == 0:
            return []

        # optional: collapse by unique boxes (already)
        return boxes

    @torch.no_grad()
    def stage3_score_segments(
        self,
        img_rgb: np.ndarray,
        img_pil: Image.Image,
        e0: torch.Tensor,
        masks: List[np.ndarray],
        text_embs: torch.Tensor,
        topk_prompts: List[str],
        prompt_sims: torch.Tensor,
    ) -> List[Dict]:
        """
        For each candidate segment mask:
          - optionally skip if memory says it's highly similar to known triggers
          - inpaint to get x_hat_s
          - compute Δe_s and ΔSim_s
          - Score(s) = α Δe_s + β ΔSim_s
        Returns list of dicts sorted by Score desc.
        """
        results = []
        H, W = img_rgb.shape[:2]

        # top-k indices from original sims
        k = min(self.cfg.topk_text, prompt_sims.numel())
        topk_idx = torch.topk(prompt_sims, k=k).indices.tolist()

        # keep only top-k prompts/embeddings
        topk_text_embs = text_embs[topk_idx, :]  # [k,d]
        topk_sims_orig = prompt_sims[topk_idx]   # [k]

        for mi, m in enumerate(masks[: self.cfg.max_segments]):
            if m.dtype != np.bool_:
                m = m.astype(bool)

            # segment embedding for memory (vs = fCLIP(x ⊙ Ms))
            seg_rgb = img_rgb.copy()
            seg_rgb[~m] = 0
            seg_emb = self.clip.image_embed(np_rgb_to_pil(seg_rgb))  # [1,d]

            # optional memory fast skip
            if self.memory is not None:
                sim_to_trigs = self.memory.max_cosine_to_triggers(seg_emb)
                if sim_to_trigs >= self.cfg.mem_sim_threshold:
                    # already-known trigger-like region; prioritize without re-inpainting
                    results.append({
                        "mask_index": mi,
                        "score": float("inf"),
                        "delta_e": float("inf"),
                        "delta_sim": float("inf"),
                        "memory_hit": True,
                    })
                    continue

            # construct inpainted x_hat_s (use Telea here for scoring stage to be fast)
            x_hat = inpaint_telea(img_rgb, m, radius=self.cfg.telea_radius)
            e_hat = self.clip.image_embed(np_rgb_to_pil(x_hat))

            # Δe_s = ||f(x_hat) - e0||
            delta_e = float(l2(e_hat, e0).item())

            # ΔSim_s = avg_t [ Sim(x,t) - Sim(x_hat,t) ] over top-k
            sims_hat = self.clip.similarity(e_hat, topk_text_embs)  # [k]
            delta_sim = float((topk_sims_orig - sims_hat).mean().item())

            score = float(self.cfg.alpha * delta_e + self.cfg.beta * delta_sim)

            results.append({
                "mask_index": mi,
                "score": score,
                "delta_e": delta_e,
                "delta_sim": delta_sim,
                "memory_hit": False,
            })

        # sort descending by score
        results.sort(key=lambda d: d["score"], reverse=True)
        return results

    def stage4_purify(self, img_pil: Image.Image, img_rgb: np.ndarray, masks_to_purify: List[np.ndarray]) -> Image.Image:
        """
        Apply inpainting to selected masks (composited).
        """
        out_rgb = img_rgb.copy()

        if len(masks_to_purify) == 0:
            return img_pil

        # combine masks into one mask for a single inpaint call (fewer artifacts, faster)
        comb = np.zeros(out_rgb.shape[:2], dtype=bool)
        for m in masks_to_purify:
            comb |= m.astype(bool)

        if self.cfg.inpaint_method == "telea":
            out_rgb = inpaint_telea(out_rgb, comb, radius=self.cfg.telea_radius)
            return np_rgb_to_pil(out_rgb)

        if self.cfg.inpaint_method == "sd":
            if self.sd is None:
                raise RuntimeError("SD inpainting requested but SDInpainter is not initialized.")
            # SD expects PIL images and a PIL mask (white=to inpaint)
            mask_u8 = (comb.astype(np.uint8) * 255)
            mask_pil = Image.fromarray(mask_u8, mode="L")
            out = self.sd.inpaint(
                img_pil=img_pil,
                mask_pil=mask_pil,
                prompt=self.cfg.sd_prompt,
                steps=self.cfg.sd_steps,
                guidance=self.cfg.sd_guidance_scale
            )
            return out

        raise ValueError(f"Unknown inpaint_method: {self.cfg.inpaint_method}")

    def defend(
        self,
        img_pil: Image.Image,
        classnames: List[str],
        templates: List[str],
        debug_dir: Optional[str] = None
    ) -> Dict:
        """
        Runs full GoodCLIP defense on one image.
        Returns dict with:
          - purified PIL image
          - heatmap
          - selected masks
          - scores
        """
        # Build text prompt set
        prompts = self.build_text_set(classnames, templates)
        text_embs = self.clip.text_embed(prompts)

        # Original embedding and similarities
        e0 = self.clip.image_embed(img_pil)
        sims0 = self.clip.similarity(e0, text_embs)  # [num_prompts]

        # Stage 1
        H_norm, img_rgb, e0_stage1 = self.stage1_heatmap(img_pil)

        # Stage 2: high-sensitivity regions -> SAM masks
        h, w = img_rgb.shape[:2]
        boxes = self.stage2_target_boxes(H_norm, (h, w))

        masks = []
        if self.sam is not None and len(boxes) > 0:
            masks = self.sam.segment_in_boxes(img_rgb, boxes_xyxy=boxes, multimask=True)
        else:
            # fallback: treat each high-sensitivity cell as a rectangular mask
            # (still works if SAM isn't available, but less precise)
            rows, cols = H_norm.shape
            xs = np.linspace(0, w, cols + 1).astype(int)
            ys = np.linspace(0, h, rows + 1).astype(int)

            if self.cfg.heatmap_norm == "minmax":
                thr = float(np.quantile(H_norm.reshape(-1), self.cfg.tau_H))
            else:
                thr = self.cfg.tau_H

            for r in range(rows):
                for c in range(cols):
                    if H_norm[r, c] >= thr:
                        m = np.zeros((h, w), dtype=bool)
                        m[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = True
                        masks.append(m)

        # Stage 3: score segments
        scores = self.stage3_score_segments(
            img_rgb=img_rgb,
            img_pil=img_pil,
            e0=e0_stage1,
            masks=masks,
            text_embs=text_embs,
            topk_prompts=prompts,
            prompt_sims=sims0,
        )

        # Decide which masks are triggers
        selected = []
        selected_info = []
        for s in scores:
            if s["memory_hit"]:
                # treat as trigger
                selected.append(masks[s["mask_index"]])
                selected_info.append(s)
                continue

            if s["score"] > self.cfg.tau_s:
                selected.append(masks[s["mask_index"]])
                selected_info.append(s)

        # Stage 4: purify only selected
        purified = self.stage4_purify(img_pil, img_rgb, selected)

        # Optional memory refinement
        if self.memory is not None:
            for s in selected_info:
                mi = s["mask_index"]
                m = masks[mi]
                seg_rgb = img_rgb.copy()
                seg_rgb[~m] = 0
                seg_emb = self.clip.image_embed(np_rgb_to_pil(seg_rgb))
                self.memory.update_trigger(seg_emb)

            # update benign with a few top non-trigger segments (if any)
            non_trigs = [x for x in scores if (not x.get("memory_hit", False)) and (x["score"] <= self.cfg.tau_s)]
            for x in non_trigs[:3]:
                mi = x["mask_index"]
                m = masks[mi]
                seg_rgb = img_rgb.copy()
                seg_rgb[~m] = 0
                seg_emb = self.clip.image_embed(np_rgb_to_pil(seg_rgb))
                self.memory.update_benign(seg_emb)

        # Debug saving
        debug = {}
        if debug_dir and self.cfg.save_debug:
            ensure_dir(debug_dir)

            # heatmap image
            hm = (H_norm * 255).astype(np.uint8)
            hm_up = cv2.resize(hm, (w, h), interpolation=cv2.INTER_NEAREST)
            hm_color = cv2.applyColorMap(hm_up, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), 0.6, hm_color, 0.4, 0)
            cv2.imwrite(os.path.join(debug_dir, "heatmap_overlay.png"), overlay)

            # masks
            for i, m in enumerate(masks[: self.cfg.max_segments]):
                cv2.imwrite(os.path.join(debug_dir, f"mask_{i:02d}.png"), (m.astype(np.uint8) * 255))

            # selected mask union
            if len(selected) > 0:
                comb = np.zeros((h, w), dtype=np.uint8)
                for m in selected:
                    comb = np.maximum(comb, m.astype(np.uint8) * 255)
                cv2.imwrite(os.path.join(debug_dir, "selected_union.png"), comb)

            # purified image
            purified.save(os.path.join(debug_dir, "purified.png"))

            # scores json
            with open(os.path.join(debug_dir, "scores.json"), "w") as f:
                json.dump(scores, f, indent=2)

            debug["debug_dir"] = debug_dir

        return {
            "purified": purified,
            "heatmap": H_norm,
            "boxes": boxes,
            "num_masks": len(masks),
            "scores": scores,
            "selected_count": len(selected),
            "debug": debug
        }


# =========================================================
# CLI / Batch runner
# =========================================================
def parse_args():
    p = argparse.ArgumentParser("GoodCLIP - Black-box Region-level Defense")
    p.add_argument("--input", type=str, required=True, help="Path to an image or a folder of images")
    p.add_argument("--output", type=str, required=True, help="Output folder")

    # CLIP
    p.add_argument("--clip_model", type=str, default="ViT-B-16", help="OpenCLIP model name")
    p.add_argument("--clip_pretrained", type=str, default="openai", help="OpenCLIP pretrained tag (e.g., openai, laion2b_s34b_b88k)")

    # SAM
    p.add_argument("--sam_ckpt", type=str, default="", help="Path to SAM checkpoint (.pth). Leave empty to disable SAM.")
    p.add_argument("--sam_type", type=str, default="vit_h", choices=["vit_h", "vit_l", "vit_b"])

    # Prompts
    p.add_argument("--classes", type=str, default="",
                   help="Comma-separated class names (e.g., 'tench,golden retriever,...'). "
                        "If empty, will use ImageNet-1k default subset of 10 (Imagenette) examples.")
    p.add_argument("--templates", type=str, default="a photo of a {}",
                   help="Templates separated by '||', e.g. 'a photo of a {}||a blurry photo of a {}'")

    # Config overrides
    p.add_argument("--grid", type=str, default="8x8", help="Grid rows x cols, e.g. 8x8")
    p.add_argument("--perturb", type=str, default="mask", choices=["mask", "blur", "mean"])
    p.add_argument("--tauH", type=float, default=0.70)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--tauS", type=float, default=0.15)
    p.add_argument("--topk", type=int, default=5)

    # Inpainting
    p.add_argument("--inpaint", type=str, default="telea", choices=["telea", "sd"])
    p.add_argument("--telea_radius", type=int, default=3)
    p.add_argument("--sd_model", type=str, default="runwayml/stable-diffusion-inpainting")

    # Memory
    p.add_argument("--no_memory", action="store_true")

    # Runtime
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_debug", action="store_true")

    return p.parse_args()


def default_imagenette_classes() -> List[str]:
    # common Imagenette 10 classes (names can vary; replace with yours if needed)
    return [
        "tench", "English springer", "cassette player", "chain saw", "church",
        "French horn", "garbage truck", "gas pump", "golf ball", "parachute"
    ]


def load_images(input_path: str) -> List[Tuple[str, Image.Image]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    items = []
    if os.path.isdir(input_path):
        for fn in sorted(os.listdir(input_path)):
            if os.path.splitext(fn.lower())[1] in exts:
                p = os.path.join(input_path, fn)
                img = Image.open(p).convert("RGB")
                items.append((p, img))
    else:
        img = Image.open(input_path).convert("RGB")
        items.append((input_path, img))
    return items


def main():
    args = parse_args()
    set_seed(args.seed)

    ensure_dir(args.output)

    # config
    r, c = args.grid.lower().split("x")
    cfg = GoodCLIPConfig(
        grid_rows=int(r),
        grid_cols=int(c),
        perturb_mode=args.perturb,
        tau_H=args.tauH,
        alpha=args.alpha,
        beta=args.beta,
        tau_s=args.tauS,
        topk_text=args.topk,
        inpaint_method=args.inpaint,
        telea_radius=args.telea_radius,
        use_memory=(not args.no_memory),
        device=args.device,
        dtype=args.dtype,
        save_debug=(not args.no_debug)
    )

    # CLIP black-box
    clip = CLIPBlackBox(
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        device=cfg.device,
        dtype=cfg.dtype
    )

    # SAM
    sam = None
    if args.sam_ckpt.strip():
        sam = SAMSegmenter(
            sam_ckpt=args.sam_ckpt,
            model_type=args.sam_type,
            device=cfg.device
        )

    # SD inpainter (optional)
    sd = None
    if cfg.inpaint_method == "sd":
        sd = SDInpainter(model_id=args.sd_model, device=cfg.device, dtype=cfg.dtype)

    engine = GoodCLIPEngine(cfg=cfg, clip_model=clip, sam_segmenter=sam, sd_inpainter=sd)

    # prompts
    if args.classes.strip():
        classnames = [x.strip() for x in args.classes.split(",") if x.strip()]
    else:
        classnames = default_imagenette_classes()

    templates = [t.strip() for t in args.templates.split("||") if t.strip()]

    # process
    images = load_images(args.input)
    print(f"[GoodCLIP] Found {len(images)} image(s). Saving to: {args.output}")
    print("[GoodCLIP] Config:", asdict(cfg))

    for idx, (path, img) in enumerate(images):
        base = os.path.splitext(os.path.basename(path))[0]
        out_img_path = os.path.join(args.output, f"{base}_purified.png")
        dbg_dir = os.path.join(args.output, f"{base}_debug")

        t0 = time.time()
        result = engine.defend(img, classnames=classnames, templates=templates, debug_dir=dbg_dir)
        dt = time.time() - t0

        result["purified"].save(out_img_path)
        meta = {
            "input": path,
            "output": out_img_path,
            "time_sec": dt,
            "selected_count": result["selected_count"],
            "num_masks": result["num_masks"],
            "boxes": result["boxes"],
            "config": asdict(cfg),
        }
        with open(os.path.join(args.output, f"{base}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"  [{idx+1}/{len(images)}] {os.path.basename(path)} -> selected={result['selected_count']}  time={dt:.2f}s")

    print("[GoodCLIP] Done.")


if __name__ == "__main__":
    main()
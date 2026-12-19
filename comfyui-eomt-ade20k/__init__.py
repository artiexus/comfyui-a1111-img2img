"""EoMT ADE20K semantic segmentation for ControlNet "seg" models.

Outputs a colour map in the 150-class ADE20K palette that control_v11p_sd15_seg and
ControlNet++ seg (ADE20K) were trained on. Models are Hugging Face folders
(config.json + preprocessor_config.json + model.safetensors) placed in models/segmentation/.

Weights: https://huggingface.co/tue-mps (MIT). Code: written for this install; no network access,
no pickle loading (safetensors only, use_safetensors=True).
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import folder_paths
import comfy.model_management as mm

from .ade20k_palette import PALETTE

SEG_DIR = os.path.join(folder_paths.models_dir, "segmentation")
os.makedirs(SEG_DIR, exist_ok=True)
folder_paths.add_model_folder_path("segmentation", SEG_DIR)

_CACHE = {}


def _model_dirs():
    out = []
    for base in folder_paths.get_folder_paths("segmentation"):
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            p = os.path.join(base, d)
            if os.path.isfile(os.path.join(p, "config.json")) and os.path.isfile(os.path.join(p, "model.safetensors")):
                out.append(d)
    return out or ["(put EoMT model folders in models/segmentation)"]


def _resolve(name):
    for base in folder_paths.get_folder_paths("segmentation"):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(name)


def _load(name, dtype):
    key = (name, dtype)
    if key not in _CACHE:
        from transformers import AutoImageProcessor, EomtForUniversalSegmentation
        path = _resolve(name)
        processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        model = EomtForUniversalSegmentation.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=dtype).eval()
        _CACHE.clear()
        _CACHE[key] = (processor, model)
    return _CACHE[key]


class EoMTADE20KSegmentation:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (_model_dirs(),),
                "precision": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("seg_map",)
    FUNCTION = "segment"
    CATEGORY = "ControlNet Preprocessors/Semantic Segmentation"
    DESCRIPTION = "EoMT (CVPR 2025) ADE20K segmentation -> ADE20K colour map for ControlNet seg models."

    @torch.inference_mode()
    def segment(self, image, model, precision):
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        processor, net = _load(model, dtype)
        device = mm.get_torch_device()
        mm.soft_empty_cache()
        net.to(device)
        palette = torch.tensor(PALETTE, dtype=torch.uint8, device=device)
        outs = []
        try:
            for img in image:  # [H, W, 3] float 0..1
                h, w = int(img.shape[0]), int(img.shape[1])
                pil = Image.fromarray((img.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
                inputs = processor(images=pil, return_tensors="pt")
                pv = inputs["pixel_values"].to(device, dtype)
                offsets = inputs.get("patch_offsets")
                o = net(pixel_values=pv, patch_offsets=offsets) if offsets is not None else net(pixel_values=pv)
                if offsets:  # sliding-window semantic model
                    o.masks_queries_logits = o.masks_queries_logits.float()
                    o.class_queries_logits = o.class_queries_logits.float()
                    seg = processor.post_process_semantic_segmentation(o, target_sizes=[(h, w)])[0]
                else:        # padded single-pass model (semantic or panoptic): dense per-pixel class scores
                    from transformers.models.eomt.image_processing_eomt import get_target_size
                    masks = F.interpolate(o.masks_queries_logits.float(), size=get_target_size(processor.size), mode="bilinear")
                    masks = processor.unpad_image(masks, [(h, w)], processor.size)[0]          # [Q, h, w]
                    cls = o.class_queries_logits.float().softmax(-1)[0, :, :-1]               # [Q, C]
                    seg = torch.einsum("qc,qhw->chw", cls, masks.sigmoid()).argmax(0)
                outs.append(palette[seg.long().clamp(0, 149)].float() / 255.0)
        finally:
            net.to("cpu")
            mm.soft_empty_cache()
        return (torch.stack(outs).cpu(),)


NODE_CLASS_MAPPINGS = {"EoMTADE20KSegmentation": EoMTADE20KSegmentation}
NODE_DISPLAY_NAME_MAPPINGS = {"EoMTADE20KSegmentation": "EoMT ADE20K Segmentation (for ControlNet seg)"}

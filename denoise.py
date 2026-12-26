"""ComfyUI node that removes the "GPT-flavoured" noise from anime images.

Ported from gpt-anime-denoise (MIT licence, https://github.com/CXP-2024/gpt-anime-denoise).
The project's recommended default is implemented unchanged:

    downscale to 60% (box filter) -> Real-ESRGAN x4plus anime 6B -> resize back
    -> L0 gradient smoothing with lambda = 0.001

The model is loaded from ComfyUI's own ``models/upscale_models`` registry, so
``RealESRGAN_x4plus_anime_6B.pth`` has to be in that folder.  The node works on
ComfyUI IMAGE tensors, keeps the input size, processes batches image by image
and passes the alpha channel through untouched.

The super-resolution / L0 remapping code is a direct port of the reference
implementation; it keeps the exact memory-bounded banding and float64 L0 maths
so the result matches the upstream command line tool.
"""
from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager

# AMD ROCm: by default MIOpen benchmarks every convolution algorithm the first
# time it sees a new input size.  FAST picks a kernel by heuristics instead.
# The upstream tool sets this before torch loads; a custom node is imported
# after torch, but setting it here still helps if MIOpen has not been used yet.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
from PIL import Image

import comfy.model_management as model_management
import folder_paths

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "RealESRGAN_x4plus_anime_6B.pth"
DEFAULT_DOWNSCALE = 0.6
DEFAULT_L0_LAMBDA = 0.001

# L0 gradient minimisation parameters (Xu et al. 2011); only lambda is exposed.
L0_KAPPA = 2.0
L0_BETA_MAX = 1e5

# Exact memory-bounded super-resolution (same constants as the upstream tool).
HEAD_HALO = 96       # input rows: the RRDB trunk has ~92 stacked 3x3 convs
TAIL_HALO = 3        # input rows: the tail is 4 3x3 convs around two 2x upsamples
HEAD_BYTES = 3500    # per input pixel for the trunk, with headroom
TAIL_BYTES = 16000   # per input pixel of a tail band

MAX_CACHED_MODELS = 4
_MODEL_CACHE: dict[tuple[str, int, int, str], object] = {}


# ---------------------------------------------------------------------------
# ComfyUI plumbing
# ---------------------------------------------------------------------------

def _available_models():
    """The upscale models ComfyUI knows about, with the recommended one first."""
    try:
        names = list(folder_paths.get_filename_list("upscale_models"))
    except Exception:  # folder_paths is only fully configured inside ComfyUI
        logger.warning("Could not list upscale_models; falling back to the default model name.", exc_info=True)
        names = []
    if DEFAULT_MODEL_NAME in names:
        names.remove(DEFAULT_MODEL_NAME)
        names.insert(0, DEFAULT_MODEL_NAME)
    elif not names:
        # Keep the node usable so it can show a useful "model not found" error.
        names = [DEFAULT_MODEL_NAME]
    return names


def _model_path(model_name):
    path = folder_paths.get_full_path("upscale_models", model_name)
    if path is None:
        folders = "；".join(folder_paths.get_folder_paths("upscale_models"))
        raise FileNotFoundError(
            f"找不到放大模型 {model_name!r}。请把 {DEFAULT_MODEL_NAME} 放进 ComfyUI 的 "
            f"models/upscale_models 目录（当前目录：{folders}），然后刷新节点列表。"
        )
    return path


def _load_upscale_model(path, device):
    """Load an upscale model the same way ComfyUI's Load Upscale Model node does."""
    import comfy.model_patcher
    import comfy.utils
    from spandrel import ImageModelDescriptor, ModelLoader, canonicalize_state_dict

    state_dict = comfy.utils.load_torch_file(path, safe_load=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in state_dict:
        state_dict = comfy.utils.state_dict_prefix_replace(state_dict, {"module.": ""})
    # The same canonicalisation spandrel's own load_from_file() performs
    # (unwraps model/params keys and the common module./netG. prefixes).
    state_dict = canonicalize_state_dict(state_dict)
    descriptor = ModelLoader().load_from_state_dict(state_dict)
    if not isinstance(descriptor, ImageModelDescriptor):
        raise ValueError(f"{path} 不是单图像超分模型（spandrel 未能识别为 ImageModelDescriptor）。")
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ValueError(
            f"{path} 不是 3 通道输入/输出的模型（输入 {descriptor.input_channels}、"
            f"输出 {descriptor.output_channels} 通道）；GPT Anime Denoise 只支持 RGB 超分模型。"
        )
    descriptor.eval()
    # Register the model with ComfyUI's model manager (the built-in loader does
    # exactly this), so ComfyUI can offload/evict it instead of it lingering in
    # a private GPU cache while a large diffusion model needs the VRAM.
    descriptor.patcher = comfy.model_patcher.CoreModelPatcher(
        descriptor.model,
        load_device=device,
        offload_device=model_management.unet_offload_device(),
    )
    return descriptor


def _get_model(model_name, device):
    """Load (or reuse) the selected model description; ComfyUI owns its placement."""
    path = _model_path(model_name)
    absolute = os.path.abspath(path)
    stat = os.stat(path)
    key = (absolute, stat.st_mtime_ns, stat.st_size, str(device))
    descriptor = _MODEL_CACHE.get(key)
    if descriptor is not None:
        return descriptor

    descriptor = _load_upscale_model(path, device)
    # Drop stale entries for the same file (e.g. model replaced while ComfyUI was running).
    for old in [k for k in _MODEL_CACHE if k[0] == absolute and k != key]:
        _MODEL_CACHE.pop(old, None)
    while len(_MODEL_CACHE) >= MAX_CACHED_MODELS:
        _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
    _MODEL_CACHE[key] = descriptor
    logger.info("Loaded upscale model %s on %s", path, device)
    return descriptor


def _ensure_model_loaded(descriptor, device):
    """Ask ComfyUI's memory manager to put the model on the compute device."""
    patcher = getattr(descriptor, "patcher", None)
    load_models_gpu = getattr(model_management, "load_models_gpu", None)
    if patcher is None or not callable(load_models_gpu):
        # Older/atypical ComfyUI without the model loader API: use it directly.
        descriptor.model.to(device).eval()
        return
    load_models_gpu([patcher], force_full_load=True)


def _interrupted():
    fn = getattr(model_management, "processing_interrupted", None)
    return bool(fn()) if callable(fn) else False


def _raise_if_interrupted():
    fn = getattr(model_management, "throw_exception_if_processing_interrupted", None)
    if callable(fn):
        fn()


# ---------------------------------------------------------------------------
# Super-resolution (ported from gpt-anime-denoise/denoise.py)
# ---------------------------------------------------------------------------

class _Cancelled(Exception):
    """Raised when ComfyUI's cancel button is pressed during a long step."""


def _check(stop):
    if stop is not None and stop():
        raise _Cancelled()


def _is_oom(err):
    comfy_is_oom = getattr(model_management, "is_oom", None)
    if callable(comfy_is_oom):
        try:
            if comfy_is_oom(err):
                return True
        except Exception:
            pass
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(err, oom)) or "out of memory" in str(err).lower()


def _clear(device):
    """Release the backend's cached blocks after a big step (a no-op on the CPU)."""
    soft_empty_cache = getattr(model_management, "soft_empty_cache", None)
    if callable(soft_empty_cache):
        try:
            soft_empty_cache(force=True)
            return
        except TypeError:  # older ComfyUI without the force argument
            try:
                soft_empty_cache()
                return
            except Exception:
                pass
        except Exception:
            pass
    name = str(device)
    if name.startswith("cuda"):
        torch.cuda.empty_cache()
    elif name.startswith("mps"):
        torch.mps.empty_cache()


def _free_bytes(device):
    name = str(device)
    if name.startswith("cuda"):
        return torch.cuda.mem_get_info()[0]
    if name.startswith("mps"):
        try:
            return torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        except Exception:  # older PyTorch lacks recommended_max_memory
            pass
    get_free_memory = getattr(model_management, "get_free_memory", None)
    if callable(get_free_memory):
        try:
            return get_free_memory(device)
        except Exception:
            pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return 4 << 30


def _rrdb_split(model):
    """(trunk, tail) of a plain RRDB ESRGAN, split at its first upsample; None otherwise."""
    seq = getattr(model, "model", None)
    if getattr(model, "shuffle_factor", None) or not isinstance(seq, torch.nn.Sequential):
        return None
    ups = [i for i, m in enumerate(seq) if isinstance(m, torch.nn.Upsample)]
    return (seq[:ups[0]], seq[ups[0]:]) if ups else None


def _bands(n, step, halo):
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        yield r0, r1, max(0, r0 - halo), min(n, r1 + halo)


def _run_bands(fn, n, budget, per_row, halo, stop, device="cpu"):
    """Call fn(r0, r1, a, b) over exact bands; on out-of-memory, halve and redo."""
    rows = max(8, int(budget / max(per_row, 1)) - 2 * halo)
    while True:
        try:
            for r0, r1, a, b in _bands(n, rows, halo):
                _check(stop)
                fn(r0, r1, a, b)
            return
        except Exception as err:
            if not _is_oom(err):
                raise
            _clear(device)
            if rows <= 8:
                raise
            rows = max(8, rows // 2)


def _upscale_whole(model, im, device, stop=None):
    _check(stop)
    t = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        y = model(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    _check(stop)
    return Image.fromarray((y * 255 + 0.5).astype(np.uint8))


def _trunk_channels(trunk):
    """Number of feature channels coming out of the RRDB trunk."""
    for module in trunk.modules():
        if isinstance(module, torch.nn.Conv2d):
            return module.out_channels
    return 64


def upscale(model, im, device, stop=None):
    """Super-resolve with the result of a single whole-image pass but bounded memory."""
    split = _rrdb_split(model)
    if split is None:  # other architectures: whole image
        return _upscale_whole(model, im, device, stop)
    trunk, tail = split
    channels = _trunk_channels(trunk)
    W, H = im.size
    x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        budget = _free_bytes(device) * 0.6
        head_per_row = W * HEAD_BYTES * channels / 64.0
        tail_per_row = W * TAIL_BYTES * channels / 64.0
        if H * head_per_row <= budget:
            f = trunk(x.to(device))
        else:  # very large image: trunk in exact bands, features gathered on the CPU
            f = torch.empty((1, channels, H, W), dtype=torch.float32)

            def head_band(r0, r1, a, b):
                f[:, :, r0:r1] = trunk(x[:, :, a:b].to(device))[:, :, r0 - a:r1 - a].cpu()

            _run_bands(head_band, H, budget, head_per_row, HEAD_HALO, stop, device)

        out = {}

        def tail_band(r0, r1, a, b):
            y = tail(f[:, :, a:b].to(device)).clamp_(0, 1)
            s = y.shape[2] // (b - a)
            if "img" not in out:
                out["img"] = np.empty((H * s, W * s, 3), np.uint8)
            y = y[0, :, (r0 - a) * s:(r1 - a) * s].permute(1, 2, 0).cpu().numpy()
            out["img"][r0 * s:r1 * s] = (y * 255 + 0.5).astype(np.uint8)

        _run_bands(tail_band, H, _free_bytes(device) * 0.6, tail_per_row, TAIL_HALO, stop, device)
    del f
    _clear(device)
    return Image.fromarray(out["img"])


def _sr_at(model, src, device, downscale, stop=None):
    """Downscale (box filter), upscale with the model, resize back to the input size."""
    W, H = src.size
    small = src.resize((max(1, round(W * downscale)), max(1, round(H * downscale))), Image.Resampling.BOX)
    return upscale(model, small, device, stop=stop).resize((W, H), Image.Resampling.LANCZOS)


@contextmanager
def _fp32_convolutions():
    """Match the upstream result: cuDNN's TF32 rounding is disabled for the model pass.

    The original script disables it globally; for a ComfyUI node the previous
    setting is restored so other nodes are not affected.
    """
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


# ---------------------------------------------------------------------------
# L0 gradient minimisation (ported from gpt-anime-denoise/denoise.py)
# ---------------------------------------------------------------------------

def l0_smooth(img, lam, kappa=L0_KAPPA, beta_max=L0_BETA_MAX, device="cpu", stop=None):
    """L0 gradient minimisation (Xu et al. 2011) on an HxWx3 float image in [0, 1].

    Flattens small ripples inside flat colour areas while keeping lines and
    colour edges.  On CUDA it runs the same float64 maths with torch.fft; on
    MPS (no float64) it runs in float32; on the CPU it uses numpy float64.
    """
    if str(device).startswith(("cuda", "mps")):
        try:
            return _l0_torch(img, lam, kappa, beta_max, device, stop)
        except Exception as err:
            if not _is_oom(err):
                raise
            _clear(device)  # very large image: fall back to the CPU path
    S = img.astype(np.float64)
    H, W, _ = S.shape
    fx = np.zeros((H, W))
    fx[0, 0], fx[0, -1] = -1, 1
    fy = np.zeros((H, W))
    fy[0, 0], fy[-1, 0] = -1, 1
    otf = np.abs(np.fft.fft2(fx)) ** 2 + np.abs(np.fft.fft2(fy)) ** 2
    N1 = np.fft.fft2(S, axes=(0, 1))
    beta = 2 * lam
    while beta < beta_max:
        _check(stop)
        h = np.roll(S, -1, 1) - S
        v = np.roll(S, -1, 0) - S
        t = (h ** 2 + v ** 2).sum(2) < lam / beta
        h[t] = 0
        v[t] = 0
        div = (np.roll(h, 1, 1) - h) + (np.roll(v, 1, 0) - v)
        S = np.real(np.fft.ifft2((N1 + beta * np.fft.fft2(div, axes=(0, 1))) / (1 + beta * otf)[..., None], axes=(0, 1)))
        beta *= kappa
    return S.clip(0, 1)


def _l0_torch(img, lam, kappa, beta_max, device, stop=None):
    dt = torch.float32 if str(device).startswith("mps") else torch.float64  # Metal has no float64
    S = torch.from_numpy(np.ascontiguousarray(img, np.float64)).to(device=device, dtype=dt).permute(2, 0, 1)  # 3,H,W
    _, H, W = S.shape
    fx = torch.zeros(H, W, dtype=dt, device=device)
    fx[0, 0], fx[0, -1] = -1, 1
    fy = torch.zeros(H, W, dtype=dt, device=device)
    fy[0, 0], fy[-1, 0] = -1, 1
    otf = torch.fft.fft2(fx).abs() ** 2 + torch.fft.fft2(fy).abs() ** 2
    N1 = torch.fft.fft2(S)
    beta = 2 * lam
    while beta < beta_max:
        _check(stop)
        h = torch.roll(S, -1, 2) - S
        v = torch.roll(S, -1, 1) - S
        t = (h ** 2 + v ** 2).sum(0, keepdim=True) < lam / beta
        h = h.masked_fill(t, 0)
        v = v.masked_fill(t, 0)
        div = (torch.roll(h, 1, 2) - h) + (torch.roll(v, 1, 1) - v)
        S = torch.fft.ifft2((N1 + beta * torch.fft.fft2(div)) / (1 + beta * otf)).real
        beta *= kappa
    out = S.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    del S, N1, otf
    return out


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------

def _to_uint8(rgb):
    """Quantise a float RGB tensor in [0, 1] to 8-bit like the upstream tool."""
    arr = rgb.detach().cpu().to(torch.float32).numpy()
    return np.clip(np.floor(arr * 255.0 + 0.5), 0, 255).astype(np.uint8)


def _denoise_pil(src, model, device, downscale, l0_strength, stop):
    """SR at ``downscale`` then optional L0 smoothing; returns an RGB PIL image."""
    with _fp32_convolutions():
        result = _sr_at(model, src, device, downscale, stop=stop)
    if l0_strength > 0:
        arr = np.asarray(result.convert("RGB"), np.float64) / 255.0
        arr = l0_smooth(arr, float(l0_strength), device=device, stop=stop)
        result = Image.fromarray((arr * 255 + 0.5).astype(np.uint8))
    return result


def _shared_tuning_inputs():
    """The model / strength selectors shared by the plain and masked nodes."""
    models = _available_models()
    default_model = DEFAULT_MODEL_NAME if DEFAULT_MODEL_NAME in models else models[0]
    return {
        "model_name": (models, {
            "default": default_model,
            "tooltip": (
                f"来自 ComfyUI models/upscale_models 的超分模型；推荐 "
                f"{DEFAULT_MODEL_NAME}。该文件需已放在该目录。"
            ),
        }),
        "downscale": ("FLOAT", {
            "default": DEFAULT_DOWNSCALE,
            "min": 0.1,
            "max": 1.0,
            "step": 0.01,
            "tooltip": "超分前先把图像缩到的比例。推荐 0.6（60%）；更小去纹理更强、细节损失也更多。",
        }),
        "l0_strength": ("FLOAT", {
            "default": DEFAULT_L0_LAMBDA,
            "min": 0.0,
            "max": 0.1,
            "step": 0.0001,
            "tooltip": (
                "L0 梯度最小化强度 λ。推荐 0.001；常用范围 0.0005–0.002。"
                "越大越平（0.01 会抹掉腮红/淡渐变），等于 0 时跳过 L0。"
            ),
        }),
    }


def _prepare_image(image):
    """Convert a ComfyUI IMAGE to a CPU float32 [B,H,W,C] tensor."""
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError(f"image 应为 [B,H,W,C] 张量，实际为 {tuple(image.shape)}。")
    channels = image.shape[-1]
    if channels not in (1, 3, 4):
        raise ValueError(f"image 的通道数应为 1、3 或 4，实际为 {channels}。")
    image = image.detach().to("cpu")
    if image.dtype != torch.float32:
        if image.dtype.is_floating_point:
            image = image.to(torch.float32)
        else:  # tolerate uint8 IMAGE producers: 0..255 -> 0..1
            image = image.to(torch.float32) / 255.0
    return image


def _validate_strengths(downscale, l0_strength):
    try:
        downscale = float(downscale)
        l0_strength = float(l0_strength)
    except (TypeError, ValueError) as err:
        raise ValueError("downscale 和 l0_strength 必须是数字。") from err
    if not math.isfinite(downscale) or not 0.0 < downscale <= 1.0:
        raise ValueError(f"downscale 必须在 (0, 1] 范围内，实际为 {downscale}。")
    if not math.isfinite(l0_strength) or l0_strength < 0.0:
        raise ValueError(f"l0_strength 必须是有限的非负数，实际为 {l0_strength}。")
    return downscale, l0_strength


def _prepare_mask(mask, batch, height, width):
    """Normalise a ComfyUI MASK to CPU float32 [B,H,W] in [0, 1].

    Accepts [H,W], [B,H,W], [B,H,W,1] and [B,1,H,W].  A mask of a different
    resolution is resized bilinearly to the image size; a batch-1 mask is
    broadcast to the image batch.
    """
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    elif mask.ndim == 4:
        if mask.shape[1] == 1 and mask.shape[-1] != 1:
            mask = mask[:, 0]
        elif mask.shape[-1] == 1:
            mask = mask[..., 0]
        else:
            raise ValueError(
                f"mask 应为 [H,W]、[B,H,W] 或单通道的 4 维张量，实际为 {tuple(mask.shape)}。"
            )
    elif mask.ndim != 3:
        raise ValueError(
            f"mask 应为 [H,W]、[B,H,W] 或单通道的 4 维张量，实际为 {tuple(mask.shape)}。"
        )
    mask = mask.detach().to("cpu", torch.float32)
    if mask.shape[1:] != (height, width):
        mask = torch.nn.functional.interpolate(
            mask.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
    mask = mask.clamp(0.0, 1.0)
    if mask.shape[0] == 1:
        mask = mask.expand(batch, -1, -1)
    elif mask.shape[0] != batch:
        raise ValueError(
            f"mask 的批大小应为 1 或与 image 相同（{batch}），实际为 {mask.shape[0]}。"
        )
    return mask


def _denoise_batch(image, model_name, downscale, l0_strength):
    """Run the upstream default pipeline on a prepared [B,H,W,C] CPU tensor."""
    device = model_management.get_torch_device()
    descriptor = _get_model(model_name, device)
    _ensure_model_loaded(descriptor, device)
    model = descriptor.model
    stop = _interrupted

    channels = image.shape[-1]
    results = []
    for index in range(image.shape[0]):
        frame = image[index]
        alpha = frame[..., 3:4] if channels == 4 else None
        rgb = frame[..., :3]
        grayscale = channels == 1
        if grayscale:
            rgb = rgb.expand(-1, -1, 3)
        src = Image.fromarray(_to_uint8(rgb))
        try:
            out = _denoise_pil(src, model, device, downscale, l0_strength, stop)
        except _Cancelled:
            _raise_if_interrupted()
            raise
        out_rgb = torch.from_numpy(np.asarray(out, np.float32) / 255.0)
        if grayscale:
            out_rgb = out_rgb[..., :1]
        if alpha is not None:
            out_rgb = torch.cat((out_rgb, alpha), dim=-1)
        results.append(out_rgb)
    return torch.stack(results, dim=0)


class GPTAnimeDenoise:
    """Remove GPT image-model fish-scale noise (upstream's default recipe)."""

    CATEGORY = "image/denoise"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "denoise"
    SEARCH_ALIASES = ["gpt", "anime", "denoise", "fish scale", "esrgan", "l0",
                      "去噪", "动漫去噪", "鱼鳞纹"]
    DESCRIPTION = (
        "Removes the fish-scale texture GPT image models leave in anime images "
        "(ported from gpt-anime-denoise). Default recipe: downscale to 60%, "
        "Real-ESRGAN x4plus anime 6B, resize back, L0 gradient smoothing 0.001. "
        "Keeps image size and alpha. lambda=0 skips L0."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "要处理的一张或多张图像；批处理逐张去噪，RGBA 的 alpha 保持不变。",
                }),
                **_shared_tuning_inputs(),
            }
        }

    def denoise(self, image, model_name=DEFAULT_MODEL_NAME, downscale=DEFAULT_DOWNSCALE,
                l0_strength=DEFAULT_L0_LAMBDA):
        image = _prepare_image(image)
        downscale, l0_strength = _validate_strengths(downscale, l0_strength)
        if image.shape[0] == 0:
            return (image,)
        return (_denoise_batch(image, model_name, downscale, l0_strength),)


class GPTAnimeDenoiseMasked:
    """Masked variant: only the area selected by MASK is denoised."""

    CATEGORY = "image/denoise"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "denoise"
    SEARCH_ALIASES = ["gpt", "anime", "denoise", "mask", "masked", "advanced",
                      "inpaint", "去噪", "掩码", "高级", "局部去噪"]
    DESCRIPTION = (
        "Masked version of GPT Anime Denoise. Runs the same Real-ESRGAN 60% + "
        "L0 0.001 recipe, then blends it with the original using the mask: "
        "1 = denoise, 0 = keep the original, intermediate values = blend weight. "
        "Pixels outside the mask and the RGBA alpha channel are preserved. "
        "The full image is processed and then blended, so there is no crop seam "
        "at the mask edge; use a soft mask for a gradual transition."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "要处理的一张或多张图像；批处理逐张处理，RGBA 的 alpha 保持不变。",
                }),
                "mask": ("MASK", {
                    "tooltip": (
                        "白色/1 的区域执行去噪，黑色/0 保持原图，中间值作为混合权重。"
                        "批大小可为 1 或与 image 相同；尺寸不同时双线性缩放。"
                        "整图计算后按 mask 混合，避免裁剪区域带来的边界接缝；"
                        "硬边 mask 的结果是硬过渡，需要柔边可先用 FeatherMask 处理 mask。"
                    ),
                }),
                **_shared_tuning_inputs(),
            }
        }

    def denoise(self, image, mask, model_name=DEFAULT_MODEL_NAME, downscale=DEFAULT_DOWNSCALE,
                l0_strength=DEFAULT_L0_LAMBDA):
        image = _prepare_image(image)
        downscale, l0_strength = _validate_strengths(downscale, l0_strength)
        if image.shape[0] == 0:
            return (image,)

        mask = _prepare_mask(mask, image.shape[0], image.shape[1], image.shape[2])
        channels = image.shape[-1]
        color_channels = 1 if channels == 1 else 3
        if not bool(mask.any()):
            return (image,)

        denoised = _denoise_batch(image, model_name, downscale, l0_strength)
        weight = mask.unsqueeze(-1)
        blended = (image[..., :color_channels] * (1.0 - weight)
                   + denoised[..., :color_channels] * weight)
        if channels == 4:
            blended = torch.cat((blended, image[..., 3:4]), dim=-1)
        return (blended,)


NODE_CLASS_MAPPINGS = {
    "GPTAnimeDenoise": GPTAnimeDenoise,
    "GPTAnimeDenoiseMasked": GPTAnimeDenoiseMasked,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GPTAnimeDenoise": "GPT Anime Denoise",
    "GPTAnimeDenoiseMasked": "GPT Anime Denoise Advanced (Mask)",
}

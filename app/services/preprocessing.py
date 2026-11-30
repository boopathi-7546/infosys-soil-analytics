"""OpenCV preprocessing for the CNN: colour correction, background removal, resize,
noise reduction, and quality assessment.

All functions operate on BGR uint8 numpy arrays (OpenCV convention).
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import base64
import cv2
import numpy as np

from .. import config

DATA_PROCESSED_DIR = Path("data/processed")


def decode_bgr(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return img


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode image")
    return buf.tobytes()


def gray_world(img: np.ndarray, strength: float = 0.25, max_gain: float = 0.15) -> np.ndarray:
    """Gentle colour-cast correction (partial gray-world).

    Full gray-world would turn a red soil grey, destroying the colour signal the model needs to
    tell soil types apart. The correction is blended (strength) and each channel gain is clamped.
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    gain = np.clip(1.0 + strength * (gain - 1.0), 1.0 - max_gain, 1.0 + max_gain)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def normalize_illumination(img: np.ndarray) -> np.ndarray:
    """CLAHE on the lightness channel only: evens out shadows/highlights, leaves hue untouched."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def remove_background(img: np.ndarray) -> np.ndarray:
    """GrabCut with a centre-weighted rectangle. Background pixels become black.
    If segmentation fails or keeps too little of the image, the input is returned unchanged."""
    h, w = img.shape[:2]
    rect = (int(w * 0.05), int(h * 0.05), int(w * 0.90), int(h * 0.90))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        scale = 256 / max(h, w)
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        sm = np.zeros(small.shape[:2], np.uint8)
        sh, sw = small.shape[:2]
        srect = (int(sw * 0.05), int(sh * 0.05), int(sw * 0.90), int(sh * 0.90))
        cv2.grabCut(small, sm, srect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where((sm == cv2.GC_FGD) | (sm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    except cv2.error:
        return img
    if (fg > 0).mean() < 0.35:
        return img
    return cv2.bitwise_and(img, img, mask=fg)


def reduce_noise(img: np.ndarray) -> np.ndarray:
    """Gentle Gaussian noise filtering before CNN feature extraction."""
    return cv2.GaussianBlur(img, (3, 3), 0)


def preprocess(
    img: np.ndarray,
    size: int = config.MODEL_INPUT_SIZE,
    bg_removal: bool = True,
) -> np.ndarray:
    """Full preprocessing pipeline:
    colour balance -> CLAHE illumination -> noise reduction -> (optional bg removal) -> resize.
    """
    out = gray_world(img)
    out = normalize_illumination(out)
    out = reduce_noise(out)
    if bg_removal:
        out = remove_background(out)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def inspect_and_preprocess(img_bgr: np.ndarray, image_id: int) -> dict[str, Any]:
    """Evaluates image quality, applies preprocessing, saves output artifact,
    and returns normalization statistics.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    quality_ok = True
    rejection_reason = None

    if mean_val < 30.0:
        quality_ok = False
        rejection_reason = f"Image too dark (mean brightness {mean_val:.1f} < 30)"
    elif blur_score < 40.0:
        quality_ok = False
        rejection_reason = f"Image severely blurred (variance {blur_score:.1f} < 40)"

    processed = preprocess(img_bgr, size=config.MODEL_INPUT_SIZE, bg_removal=True)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_PROCESSED_DIR / f"{image_id}_proc.jpg"
    cv2.imwrite(str(out_file), processed, [cv2.IMWRITE_JPEG_QUALITY, 92])

    rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_rgb = [round(float(rgb[:, :, c].mean()), 4) for c in range(3)]

    return {
        "processed_path": str(out_file).replace("\\", "/"),
        "width": config.MODEL_INPUT_SIZE,
        "height": config.MODEL_INPUT_SIZE,
        "mean_rgb": mean_rgb,
        "quality_ok": quality_ok,
        "rejection_reason": rejection_reason,
    }


def remove_background_with_mask(
    img: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """GrabCut background removal returning (foreground_img, mask, grabcut_succeeded).

    Returns:
        foreground_img : BGR image with background pixels blacked out.
        mask           : uint8 binary mask (255 = foreground, 0 = background).
        grabcut_succeeded : False if GrabCut failed or kept < 35% of the image.
    """
    h, w = img.shape[:2]
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        scale = 256 / max(h, w)
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        sm = np.zeros(small.shape[:2], np.uint8)
        sh, sw = small.shape[:2]
        srect = (int(sw * 0.05), int(sh * 0.05), int(sw * 0.90), int(sh * 0.90))
        cv2.grabCut(small, sm, srect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where((sm == cv2.GC_FGD) | (sm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    except cv2.error:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return img.copy(), full_mask, False

    if (fg > 0).mean() < 0.35:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return img.copy(), full_mask, False

    foreground = cv2.bitwise_and(img, img, mask=fg)
    return foreground, fg, True


def preprocess_with_stages(
    img_bytes: bytes,
    size: int = 224,
    bg_removal: bool = True,
) -> Dict[str, Any]:
    """Run the full preprocessing pipeline and return all intermediate stages.

    Returns a dict with keys:
        original_b64         : base64 JPEG of the original image (original dimensions)
        color_corrected_b64  : base64 JPEG after gray-world + CLAHE
        foreground_b64       : base64 JPEG foreground-only (background blacked out)
        removed_bg_b64       : base64 JPEG showing only the removed (background) region
                               on a neutral grey canvas (makes the removed area visible)
        final_b64            : base64 JPEG of the final 224×224 output fed to the CNN
        original_width       : int
        original_height      : int
        final_size           : int (always = size parameter)
        grabcut_succeeded    : bool
    """
    original = decode_bgr(img_bytes)
    oh, ow = original.shape[:2]

    # Stage 1: original
    original_b64 = base64.b64encode(encode_jpeg(original)).decode()

    # Stage 2: colour correction (gray-world + CLAHE)
    color_corrected = gray_world(original)
    color_corrected = normalize_illumination(color_corrected)
    color_corrected_b64 = base64.b64encode(encode_jpeg(color_corrected)).decode()

    # Stage 3 & 4: background removal
    after_noise = reduce_noise(color_corrected)
    if bg_removal:
        foreground, mask, grabcut_ok = remove_background_with_mask(after_noise)
    else:
        h, w = after_noise.shape[:2]
        foreground = after_noise.copy()
        mask = np.full((h, w), 255, dtype=np.uint8)
        grabcut_ok = False

    foreground_b64 = base64.b64encode(encode_jpeg(foreground)).decode()

    # Stage 4: show removed pixels on a neutral grey canvas
    if grabcut_ok:
        # Invert mask to get background region
        bg_mask = cv2.bitwise_not(mask)
        grey_canvas = np.full_like(after_noise, 128, dtype=np.uint8)
        removed_region = cv2.bitwise_and(after_noise, after_noise, mask=bg_mask)
        grey_part = cv2.bitwise_and(grey_canvas, grey_canvas, mask=cv2.bitwise_not(bg_mask))
        removed_bg_img = cv2.add(removed_region, grey_part)
    else:
        # No background removed – show a uniform grey image with annotation
        removed_bg_img = np.full_like(after_noise, 180, dtype=np.uint8)
    removed_bg_b64 = base64.b64encode(encode_jpeg(removed_bg_img)).decode()

    # Stage 5: resize to final CNN input
    final = cv2.resize(foreground, (size, size), interpolation=cv2.INTER_AREA)
    final_b64 = base64.b64encode(encode_jpeg(final)).decode()

    return {
        "original_b64": original_b64,
        "color_corrected_b64": color_corrected_b64,
        "foreground_b64": foreground_b64,
        "removed_bg_b64": removed_bg_b64,
        "final_b64": final_b64,
        "original_width": ow,
        "original_height": oh,
        "final_size": size,
        "grabcut_succeeded": grabcut_ok,
    }


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Feature-preserving augmentation (training only).
    Geometry and lighting changes only; no hue shifts because soil colour is critical.
    """
    h, w = img.shape[:2]
    out = img

    angle = float(rng.uniform(-25, 25))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, float(rng.uniform(1.0, 1.15)))
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.5:
        out = cv2.flip(out, 0)

    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-20, 20))
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.3:
        noise = rng.normal(0, 4, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out

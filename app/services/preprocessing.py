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


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode PNG image")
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
    """Soil-aware GrabCut background removal. Background pixels become black.
    If segmentation fails, the input is returned unchanged."""
    fg_img, _mask, ok = remove_background_with_mask(img)
    return fg_img if ok else img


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


def _build_soil_grabcut_seed(small: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Build a GrabCut seed mask using sky (HSV+position) and vegetation (Excess Green) cues.

    Returns:
        (seed_mask, has_scene_bg_cues)
    """
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    b_f, g_f, r_f = (
        small[:, :, 0].astype(np.float32),
        small[:, :, 1].astype(np.float32),
        small[:, :, 2].astype(np.float32),
    )

    row_norm = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]

    # Sky cue: blue/cyan sky or bright low-saturation overcast sky in the upper 72%
    blue_sky = (h_ch >= 85) & (h_ch <= 135) & (s_ch >= 28) & (v_ch >= 90) & (row_norm < 0.72)
    overcast_sky = (s_ch <= 48) & (v_ch >= 180) & (row_norm < 0.65)
    sky_mask = blue_sky | overcast_sky

    # Green vegetation / grass cue: Excess Green Index (2G - R - B) + green hue
    exg = 2.0 * g_f - r_f - b_f
    veg_mask = (exg > 22.0) & (h_ch >= 30) & (h_ch <= 90) & (s_ch >= 35) & (v_ch >= 30)

    bg_cue = sky_mask | veg_mask
    bg_ratio = float(bg_cue.mean())

    if bg_ratio < 0.03:
        return np.zeros((sh, sw), dtype=np.uint8), False

    sm = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
    sm[bg_cue] = cv2.GC_PR_BGD

    # Mark definite background seeds where sky/veg is confident (eroded slightly to avoid border bleed)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    definite_bg = cv2.erode(bg_cue.astype(np.uint8) * 255, kernel, iterations=1) > 0
    if not definite_bg.any():
        definite_bg = bg_cue
    sm[definite_bg] = cv2.GC_BGD

    # Mark definite foreground soil seeds in lower/non-bg region
    fg_candidate = (~bg_cue) & (v_ch > 8) & (v_ch < 248)
    definite_fg = fg_candidate & (row_norm >= 0.35)
    if definite_fg.mean() < 0.03:
        definite_fg = fg_candidate
    if definite_fg.any():
        sm[definite_fg] = cv2.GC_FGD

    return sm, True


def remove_background_with_mask(
    img: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Soil-aware GrabCut background removal returning (foreground_img, mask, grabcut_succeeded).

    Uses sky (HSV + vertical position) and vegetation (Excess Green Index) cues to
    initialize GrabCut when a field scene is detected, falling back to centre-weighted
    rectangle initialization for isolated soil samples.

    Returns:
        foreground_img    : BGR image with background pixels blacked out (or original on failure).
        mask              : uint8 binary mask (255 = foreground, 0 = background).
        grabcut_succeeded : False if image is degenerate/uniform, GrabCut failed, or
                            no meaningful foreground/background split was found.
    """
    if img is None or img.size == 0:
        return img, np.zeros((1, 1), dtype=np.uint8), False

    h, w = img.shape[:2]
    full_mask = np.full((h, w), 255, dtype=np.uint8)

    if h < 16 or w < 16 or float(img.std()) < 3.0:
        return img.copy(), full_mask, False

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        scale = 256 / max(h, w)
        small = cv2.resize(
            img,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        sh, sw = small.shape[:2]

        sm, has_scene_cues = _build_soil_grabcut_seed(small)
        if has_scene_cues:
            # Ensure both foreground and background seeds exist for GrabCut GMMs
            has_fg = np.any((sm == cv2.GC_FGD) | (sm == cv2.GC_PR_FGD))
            has_bg = np.any((sm == cv2.GC_BGD) | (sm == cv2.GC_PR_BGD))
            if not (has_fg and has_bg):
                return img.copy(), full_mask, False
            cv2.grabCut(small, sm, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        else:
            srect = (int(sw * 0.05), int(sh * 0.05), int(sw * 0.90), int(sh * 0.90))
            cv2.grabCut(small, sm, srect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)

        fg_small = np.where((sm == cv2.GC_FGD) | (sm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

        # Clean small holes inside soil and stray specks in sky/grass
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, close_k)
        fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_OPEN, open_k)

        # Drop tiny disconnected foreground islands (< 1% of image area)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_small, connectivity=8)
        min_area = 0.01 * sh * sw
        cleaned = np.zeros_like(fg_small)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == lbl] = 255
        fg_small = cleaned

        fg_resized = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = np.where(fg_resized > 127, 255, 0).astype(np.uint8)
    except cv2.error:
        return img.copy(), full_mask, False

    fg_ratio = float((fg > 0).mean())
    if fg_ratio < 0.12 or fg_ratio > 0.995:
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
        original_b64         : base64 JPEG of the untouched original image
        color_corrected_b64  : base64 JPEG after gray-world + CLAHE
        foreground_b64       : base64 PNG (RGBA) with transparent background when segmentation succeeds
        removed_bg_b64       : base64 PNG showing actual removed background pixels on a contrasting
                               dark canvas, or None if segmentation failed
        final_b64            : base64 JPEG of the final size×size output fed to the CNN
        original_width       : int
        original_height      : int
        final_size           : int (always = size parameter)
        grabcut_succeeded    : bool
        foreground_ratio     : float (0.0 to 1.0)
    """
    original = decode_bgr(img_bytes)
    oh, ow = original.shape[:2]

    # Stage 1: untouched original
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

    fg_ratio = round(float((mask > 0).mean()), 4)

    # Stage 3: PNG with transparent alpha channel for removed background
    if grabcut_ok:
        fg_bgra = cv2.cvtColor(foreground, cv2.COLOR_BGR2BGRA)
        fg_bgra[:, :, 3] = mask
    else:
        fg_bgra = cv2.cvtColor(after_noise, cv2.COLOR_BGR2BGRA)
        fg_bgra[:, :, 3] = 255
    foreground_b64 = base64.b64encode(encode_png(fg_bgra)).decode()

    # Stage 4: Actual removed pixels from the original image on a contrasting dark slate canvas
    removed_bg_b64: Optional[str] = None
    if grabcut_ok:
        bg_mask = cv2.bitwise_not(mask)
        contrast_canvas = np.full_like(original, (59, 41, 30), dtype=np.uint8)  # #1E293B in BGR
        removed_region = cv2.bitwise_and(original, original, mask=bg_mask)
        canvas_part = cv2.bitwise_and(contrast_canvas, contrast_canvas, mask=mask)
        removed_bg_img = cv2.add(removed_region, canvas_part)
        removed_bg_b64 = base64.b64encode(encode_png(removed_bg_img)).decode()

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
        "foreground_ratio": fg_ratio,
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

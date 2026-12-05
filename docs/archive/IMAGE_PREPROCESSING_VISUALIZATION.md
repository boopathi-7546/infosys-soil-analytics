# Image Preprocessing Visualization Guide

## 1. Overview

SoilSense AI exposes all five intermediate stages of its OpenCV preprocessing pipeline so farmers and reviewers can visually inspect what happens to a soil photo before it is passed to the EfficientNet-B0 CNN classifier.

The existing CNN inference pipeline (`preprocess()` in `app/services/preprocessing.py`) and the existing `GET /api/images/{image_id}/preprocessed` and `GET /api/images/{image_id}/preprocess` endpoints are preserved unchanged.

---

## 2. The Five Preprocessing Stages

Implemented in `preprocess_with_stages()` in `app/services/preprocessing.py`:

| Stage | Label | Transformation Applied | Output Dimensions |
|---|---|---|---|
| **Stage 1** | **Original Image** | Raw uploaded JPEG/PNG decoded in BGR without modification. | Original (`W × H`) |
| **Stage 2** | **Colour-Corrected** | Partial Gray-World colour balance (`strength=0.25`, `max_gain=0.15`) followed by CLAHE (`clipLimit=2.0`, `tileGridSize=8×8`) on the LAB lightness (`L`) channel. | Original (`W × H`) |
| **Stage 3** | **Background-Removed (Foreground)** | Gentle `3×3` Gaussian noise reduction followed by soil-aware GrabCut segmentation (initialized from HSV sky + Excess Green vegetation cues, or centre rectangle for isolated samples). Returned as **PNG (RGBA)** with transparent background (`alpha = 0`). | Original (`W × H`) |
| **Stage 4** | **Removed Background** | Actual pixels removed from the original image (e.g., sky, grass) composited onto a dark contrasting slate (`#1E293B`) canvas (**PNG**), or `null` when segmentation fails. | Original (`W × H`) |
| **Stage 5** | **Final 224×224 Input** | Resized (`INTER_AREA`) to `224 × 224` pixels (or the requested `size` query parameter) — the exact image fed into EfficientNet-B0. | `224 × 224` (default) |

### GrabCut Fallback Behaviour
If the image is uniform/degenerate (`std < 3.0`), GrabCut fails (`cv2.error`), or segmentation keeps `< 12%` or `> 99.5%` of the image:
- `grabcut_succeeded` is returned as `false` (and `grabcut_applied: false` on Stages 3 and 4).
- No artificial mask is generated; the original colour-corrected image is retained for Stage 3 and Stage 5.
- Stage 4 returns `image_b64: null` and the dashboard displays an honest failure notice instead of a placeholder image.

---

## 3. API Endpoint

### `GET /api/images/{image_id}/preprocessing-stages`

- **Authentication:** Required (`Authorization: Bearer <JWT>`)
- **Ownership Check:** Enforced via `_get_farmer_image_or_404()`. A farmer cannot view another farmer's image stages (`404 Not Found`).
- **Query Parameters:**
  - `size` (optional, integer, default `224`, range `32–1024`): output width/height for Stage 5.

#### Example Response Structure
```json
{
  "image_id": 12,
  "grabcut_succeeded": true,
  "original_width": 800,
  "original_height": 600,
  "final_size": 224,
  "stages": [
    {
      "stage": 1,
      "label": "Original Image",
      "description": "Raw uploaded image before any processing.",
      "image_b64": "<base64-encoded-jpeg>",
      "width": 800,
      "height": 600,
      "format": "jpeg"
    },
    {
      "stage": 2,
      "label": "Colour-Corrected",
      "description": "After partial gray-world colour balance and CLAHE illumination normalisation.",
      "image_b64": "<base64-encoded-jpeg>",
      "width": 800,
      "height": 600,
      "format": "jpeg"
    },
    {
      "stage": 3,
      "label": "Foreground Only",
      "description": "Background removed using GrabCut segmentation. Background pixels are blacked out.",
      "image_b64": "<base64-encoded-jpeg>",
      "width": 800,
      "height": 600,
      "format": "jpeg",
      "grabcut_applied": true
    },
    {
      "stage": 4,
      "label": "Removed Background Preview",
      "description": "Pixels classified as background shown on a neutral grey canvas.",
      "image_b64": "<base64-encoded-jpeg>",
      "width": 800,
      "height": 600,
      "format": "jpeg",
      "grabcut_applied": true
    },
    {
      "stage": 5,
      "label": "Final 224×224 Input",
      "description": "Resized to 224×224 pixels — the exact tensor fed to the EfficientNet-B0 CNN.",
      "image_b64": "<base64-encoded-jpeg>",
      "width": 224,
      "height": 224,
      "format": "jpeg"
    }
  ]
}
```

---

## 4. Dashboard Visualization

In `app/static/index.html`:
- Open **Analyze Soil** in the sidebar.
- Upload a soil photo (or capture one using the camera) and click **Upload & Preprocess**.
- The **OpenCV Image Preprocessing** card displays:
  - The existing **Original vs CLAHE Preprocessed (224 × 224)** side-by-side comparison.
  - The new **5-Stage OpenCV Preprocessing Pipeline** grid showing all five stages with stage badges, pixel dimensions, descriptions, GrabCut status badge, loading/error states, and a **Download** button on each card.

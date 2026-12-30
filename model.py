# =============================================================================
#  model.py  V9 Pretrained UNet + Vital-Stain Fusion + ConvNeXt-Tiny V2 (Fast)
# =============================================================================

import io, os, gc, ctypes, base64, tempfile, cv2
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import timm
import segmentation_models_pytorch as smp

CLF_V2_PATH = Path(
    Path(__file__).resolve().parent / "model" / "best_roi_classifier_v2.pth"
)
UNET_V9_PATH = Path(
    Path(__file__).resolve().parent / "model" / "best_lesion_unet_V9_pretrained.pth"
)

DEVICE = "cpu"
torch.set_num_threads(1)

DEFAULT_IMG_SIZE = 384
UNET_SIZE = 320
MAX_INPUT_SIDE = 512
UNET_THRESHOLD = 0.56
VIDEO_SAMPLE_FRAMES = 5

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = ["Benign", "Leukoplakia", "Normal", "OSCC"]
CLASS_CALIBRATION = np.array([1.0, 1.45, 1.0, 2.10], dtype=np.float32)

RISK_CONFIG = {
    "Normal":      {"score": 1, "level": "LOW",    "urgency": "Routine follow-up in 12 months."},
    "Benign":      {"score": 3, "level": "LOW",    "urgency": "Monitor every 6 months. No immediate intervention."},
    "Leukoplakia": {"score": 6, "level": "MEDIUM", "urgency": "Biopsy recommended within 4-6 weeks. Refer to oral surgeon."},
    "OSCC":        {"score": 9, "level": "HIGH",   "urgency": "Urgent referral to oncologist. Do not delay treatment."},
}

CLINICAL_DESC = {
    "Normal": "Oral tissue appears healthy with normal mucosal architecture. No signs of dysplasia or malignancy detected. Regular surface morphology with intact epithelial barrier.",
    "Benign": "Benign oral lesion detected. Non-malignant tissue changes observed with no invasive growth pattern. Regular monitoring advised to track any changes.",
    "Leukoplakia": "Oral leukoplakia detected with white mucosal patch on epithelial surface. Hyperkeratosis and possible dysplastic changes present. Pre-malignant condition with risk of transformation to OSCC. Biopsy strongly recommended.",
    "OSCC": "Oral squamous cell carcinoma detected. Malignant epithelial cells with irregular morphology and invasive growth pattern. Stromal infiltration observed. Immediate oncological review and staging required.",
}


def _release_ram():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _resize_max_side_rgb(rgb: np.ndarray, max_side: int = MAX_INPUT_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = cv2.resize(
            rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def _load_normalized_rgb(image_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image_bytes)) as raw_pil:
        pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
        return _resize_max_side_rgb(np.asarray(pil, dtype=np.uint8))


def _extract_video_frames(video_bytes: bytes, max_frames: int = VIDEO_SAMPLE_FRAMES) -> list[np.ndarray]:
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    frames = []
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(video_bytes)
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            indices = np.linspace(0, max(0, total - 1), num=min(max_frames, total), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(_resize_max_side_rgb(rgb))
        else:
            step = 10
            i = 0
            while len(frames) < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if i % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(_resize_max_side_rgb(rgb))
                i += 1
        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    if not frames:
        raise ValueError("Could not decode any valid frames from uploaded video.")
    return frames


def _apply_clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def _resize_pad_square(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    nw = max(1, min(size, round(w * scale)))
    nh = max(1, min(size, round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def _crop_from_mask(rgb: np.ndarray, binary_mask: np.ndarray, margin: float = 0.35) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = rgb.shape[:2]
    ys, xs = np.where(binary_mask > 0)
    if len(xs) < 15 or len(ys) < 15:
        dx, dy = int(0.12 * w), int(0.12 * h)
        box = (dx, dy, w - dx, h - dy)
        return rgb[dy : h - dy, dx : w - dx], box

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    min_side = min(w, h, 150)
    bw = max(x2 - x1, int(min_side / (1.0 + 2.0 * margin)))
    bh = max(y2 - y1, int(min_side / (1.0 + 2.0 * margin)))
    half_w = int(round(0.5 * bw * (1.0 + 2.0 * margin)))
    half_h = int(round(0.5 * bh * (1.0 + 2.0 * margin)))
    nx1 = max(0, cx - half_w)
    ny1 = max(0, cy - half_h)
    nx2 = min(w, cx + half_w)
    ny2 = min(h, cy + half_h)

    if (nx2 - nx1) < 32 or (ny2 - ny1) < 32:
        return rgb, (0, 0, w, h)
    return rgb[ny1:ny2, nx1:nx2], (nx1, ny1, nx2, ny2)


def _detect_vital_stain_mask(orig_rgb: np.ndarray) -> np.ndarray:
    """Detects full toluidine-blue & purple-violet vital stains while rejecting neutral silver retractors."""
    h, w = orig_rgb.shape[:2]
    hsv = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2HSV)

    # Cover full cobalt/cyan-blue to purple-violet dye range (H: 85-168) even when blended over pink mucosa (S >= 45)
    blue_violet_stain = cv2.inRange(hsv, np.array([85, 45, 35]), np.array([168, 255, 255]))

    # Silver retractors have nearly equal R, G, B (|B - G| <= 6); blue/violet stain has B clearly above G (>= 10)
    r, g, b = cv2.split(orig_rgb)
    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
    chroma_ok = (((bi - gi) >= 10) & (((ri + bi) // 2 - gi) >= 12)).astype(np.uint8) * 255
    stain = cv2.bitwise_and(blue_violet_stain, chroma_ok)

    border_mask = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = int(0.10 * h), int(0.75 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    border_mask[y0:y1, x0:x1] = 255
    stain_roi = cv2.bitwise_and(stain, border_mask)

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    stain_roi = cv2.morphologyEx(stain_roi, cv2.MORPH_OPEN, open_k)
    stain_roi = cv2.morphologyEx(stain_roi, cv2.MORPH_CLOSE, close_k)
    return (stain_roi > 0).astype(np.uint8)

def _segment_lesion(orig_rgb: np.ndarray, clahe_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    orig_h, orig_w = clahe_rgb.shape[:2]

    # Check vital-stain first; keep focal stained lesion even in wide video frames (>= 35 px)
    stain_mask = _detect_vital_stain_mask(orig_rgb)
    min_stain_px = max(35, int(0.0005 * orig_w * orig_h))
    if stain_mask.sum() >= min_stain_px:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(stain_mask, connectivity=8)
        cleaned = np.zeros_like(stain_mask)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_stain_px:
                cleaned[labels == lbl] = 1
        if cleaned.sum() > 0:
            return cleaned, 0.90

    uckpt = torch.load(UNET_V9_PATH, map_location=DEVICE, mmap=True, weights_only=False)
    unet_model = smp.Unet(
        encoder_name=uckpt.get("encoder_name", "timm-mobilenetv3_large_100"),
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(DEVICE)
    unet_model.load_state_dict(uckpt["model_state_dict"], assign=True)
    unet_model.eval()
    del uckpt
    _release_ram()

    scale = min(UNET_SIZE / orig_w, UNET_SIZE / orig_h)
    new_w = max(1, min(UNET_SIZE, round(orig_w * scale)))
    new_h = max(1, min(UNET_SIZE, round(orig_h * scale)))

    resized = cv2.resize(clahe_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left = (UNET_SIZE - new_w) // 2
    top = (UNET_SIZE - new_h) // 2

    canvas = np.zeros((UNET_SIZE, UNET_SIZE, 3), dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    arr = (canvas.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        probs = torch.sigmoid(unet_model(tensor)).squeeze().cpu().numpy()

    del unet_model, tensor, arr, canvas, resized
    _release_ram()

    unpadded = probs[top : top + new_h, left : left + new_w]
    full_prob = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    max_prob = float(full_prob.max())
    binary_mask = (full_prob >= UNET_THRESHOLD).astype(np.uint8)
    if binary_mask.sum() == 0 and max_prob >= 0.28:
        binary_mask = (full_prob >= 0.32).astype(np.uint8)
    del probs, unpadded, full_prob

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    min_pixels = int(0.008 * orig_w * orig_h)
    cleaned = np.zeros_like(binary_mask)
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        cx, cy = centroids[lbl]
        in_oral_center = (0.20 * orig_w <= cx <= 0.80 * orig_w) and (0.12 * orig_h <= cy <= 0.68 * orig_h)
        if area >= min_pixels and in_oral_center:
            cleaned[labels == lbl] = 1
    return cleaned, max_prob


def _classify_roi_with_gradcam(roi_rgb: np.ndarray, full_size: tuple[int, int], box: tuple[int, int, int, int]):
    cckpt = torch.load(CLF_V2_PATH, map_location=DEVICE, mmap=True, weights_only=False)
    img_size = int(cckpt.get("img_size", DEFAULT_IMG_SIZE))
    clf_model = timm.create_model(
        cckpt.get("model_name", "convnext_tiny.fb_in22k_ft_in1k"),
        pretrained=False,
        num_classes=len(CLASS_NAMES),
    ).to(DEVICE)
    clf_model.load_state_dict(cckpt["model_state_dict"], assign=True)
    clf_model.eval()
    del cckpt
    _release_ram()

    sq = _resize_pad_square(roi_rgb, img_size)
    arr = (sq.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    base_t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    logits_sum = torch.zeros(len(CLASS_NAMES), dtype=torch.float32)
    with torch.inference_mode():
        for t in (base_t, torch.flip(base_t, dims=[3])):
            logits_sum += clf_model(t).squeeze(0).cpu()
    avg_logits = (logits_sum / 2.0) / 0.65
    raw_probs = torch.softmax(avg_logits, dim=0).numpy()

    cal_probs = raw_probs * CLASS_CALIBRATION
    cal_probs = cal_probs / cal_probs.sum()
    pred_idx = int(np.argmax(cal_probs))

    with torch.inference_mode():
        feats = clf_model.forward_features(base_t)
        head_w = clf_model.head.fc.weight[pred_idx].view(1, -1, 1, 1)
        cam = F.relu((feats * head_w).sum(1)).squeeze().cpu().numpy()

    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    del clf_model, feats, head_w, base_t, arr, sq
    _release_ram()

    orig_w, orig_h = full_size
    x1, y1, x2, y2 = box
    roi_cam = cv2.resize(cam, (max(1, x2 - x1), max(1, y2 - y1)), interpolation=cv2.INTER_CUBIC)
    full_heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)
    full_heatmap[y1:y2, x1:x2] = np.clip(roi_cam, 0.0, 1.0)
    return full_heatmap, pred_idx, cal_probs


def _encode_overlay(orig_rgb: np.ndarray, heatmap: np.ndarray, binary_mask: np.ndarray) -> tuple[str, str]:
    img_np = orig_rgb.astype(np.float32)

    hm_rgb = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32)
    mask = np.clip((heatmap - 0.35) / 0.65, 0.0, 1.0)[..., None]
    gcam_ov = ((1.0 - 0.50 * mask) * img_np + (0.50 * mask) * hm_rgb).astype(np.uint8)
    hot = (heatmap >= 0.60).astype(np.uint8) * 255
    c_hot, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gcam_ov, c_hot, -1, (255, 255, 0), 2)
    _, buf_g = cv2.imencode(".jpg", cv2.cvtColor(gcam_ov, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    gcam_b64 = base64.b64encode(buf_g.tobytes()).decode("utf-8")
    del hm_rgb, mask, gcam_ov, hot, buf_g

    tint = np.zeros_like(img_np)
    tint[:, :, 0] = 255.0
    tint[:, :, 1] = 60.0
    m3 = binary_mask[..., None].astype(np.float32)
    seg_ov = ((1.0 - 0.38 * m3) * img_np + (0.38 * m3) * tint).astype(np.uint8)
    c_seg, _ = cv2.findContours(binary_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(seg_ov, c_seg, -1, (0, 229, 255), 3)
    _, buf_s = cv2.imencode(".jpg", cv2.cvtColor(seg_ov, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    seg_b64 = base64.b64encode(buf_s.tobytes()).decode("utf-8")
    del tint, m3, seg_ov, buf_s, img_np

    return gcam_b64, seg_b64


def _predict_rgb(orig_rgb: np.ndarray) -> dict:
    orig_h, orig_w = orig_rgb.shape[:2]
    clahe_rgb = _apply_clahe_rgb(orig_rgb)

    binary_mask, max_lesion_prob = _segment_lesion(orig_rgb, clahe_rgb)
    roi_rgb, box = _crop_from_mask(clahe_rgb, binary_mask, margin=0.35)
    del clahe_rgb
    _release_ram()

    heatmap, pred_idx, probs = _classify_roi_with_gradcam(roi_rgb, (orig_w, orig_h), box)
    if max_lesion_prob >= 0.89 and binary_mask.sum() > 0:
        probs = probs.copy()
        probs[2] *= 0.05  # Vital-stained mucosa is non-normal
        probs = probs / probs.sum()
        pred_idx = int(np.argmax(probs))
    if max_lesion_prob >= 0.89 and binary_mask.sum() > 0:
        probs = probs.copy()
        probs[2] *= 0.05  # Vital-stained mucosa is non-normal
        probs = probs / probs.sum()
        pred_idx = int(np.argmax(probs))
    del roi_rgb
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0

    if pred_class == "Normal" and confidence >= 75.0 and max_lesion_prob < 0.72:
        binary_mask = np.zeros_like(binary_mask)

    lesion_area_pct = round(float(binary_mask.mean() * 100.0), 2)
    gcam_b64, seg_b64 = _encode_overlay(orig_rgb, heatmap, binary_mask)
    del heatmap, binary_mask
    _release_ram()

    risk = RISK_CONFIG[pred_class]

    return {
        "predicted_class":      pred_class,
        "confidence":           round(confidence, 2),
        "probabilities":        {c: round(float(probs[i]) * 100, 2)
                                 for i, c in enumerate(CLASS_NAMES)},
        "gradcam_b64":          gcam_b64,
        "segmentation_b64":     seg_b64,
        "lesion_area_pct":      lesion_area_pct,
        "risk_score":           risk["score"],
        "risk_level":           risk["level"],
        "recommendation":       risk["urgency"],
        "clinical_description": CLINICAL_DESC[pred_class],
    }


def predict(file_bytes: bytes, is_video: bool = False) -> dict:
    if not is_video:
        orig_rgb = _load_normalized_rgb(file_bytes)
        res = _predict_rgb(orig_rgb)
        del orig_rgb
        _release_ram()
        return res

    frames = _extract_video_frames(file_bytes, max_frames=VIDEO_SAMPLE_FRAMES)
    candidates = frames[1:] if len(frames) > 2 else frames
    best_frame = candidates[0]
    best_score = -1.0
    for frame in candidates:
        stain = _detect_vital_stain_mask(frame)
        sharpness = float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        score = float(stain.sum()) * 10.0 + min(sharpness, 500.0)
        if score > best_score:
            best_score = score
            best_frame = frame
    res = _predict_rgb(best_frame)
    del frames, candidates, best_frame
    _release_ram()
    return res





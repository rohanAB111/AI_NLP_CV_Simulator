"""Verified computational engines for Computer Vision Modules 8-11 (CDAC PGCP-AI)."""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# ==============================================================================
# MODULE 8: OpenCV Foundations — Color Spaces, Filters, Thresholds & Morphology
# ==============================================================================
def process_opencv_basics(
    rgb_img: np.ndarray,
    color_mode: str = "RGB",
    brightness: int = 0,
    contrast: float = 1.0,
    filter_type: str = "None",
    kernel_size: int = 5,
    threshold_mode: str = "None",
    thresh_val: int = 127,
    morph_op: str = "None",
) -> Dict[str, Any]:
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    k = max(3, min(15, k))

    adj = cv2.convertScaleAbs(rgb_img, alpha=float(contrast), beta=int(brightness))

    if filter_type == "Gaussian Blur":
        filtered = cv2.GaussianBlur(adj, (k, k), 0)
    elif filter_type == "Median Filter":
        filtered = cv2.medianBlur(adj, k)
    elif filter_type == "Bilateral Filter":
        filtered = cv2.bilateralFilter(adj, d=k, sigmaColor=75, sigmaSpace=75)
    elif filter_type == "Sharpen":
        sharp_k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        filtered = cv2.filter2D(adj, -1, sharp_k)
    else:
        filtered = adj.copy()

    gray = cv2.cvtColor(filtered, cv2.COLOR_RGB2GRAY)
    if color_mode == "Grayscale":
        display_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif color_mode == "HSV Visualization":
        display_img = cv2.cvtColor(filtered, cv2.COLOR_RGB2HSV)
    elif color_mode == "LAB Visualization":
        display_img = cv2.cvtColor(filtered, cv2.COLOR_RGB2LAB)
    else:
        display_img = filtered.copy()

    binary_used = False
    if threshold_mode == "Global Binary":
        _, bin_img = cv2.threshold(gray, int(thresh_val), 255, cv2.THRESH_BINARY)
        binary_used = True
    elif threshold_mode == "Otsu Automatic":
        otsu_t, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = int(otsu_t)
        binary_used = True
    elif threshold_mode == "Adaptive Gaussian":
        bin_img = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, max(3, k), 2)
        binary_used = True
    else:
        bin_img = None

    morph_kernel = np.ones((k, k), np.uint8)
    target = bin_img if binary_used else display_img
    if morph_op == "Erosion":
        target = cv2.erode(target, morph_kernel, iterations=1)
    elif morph_op == "Dilation":
        target = cv2.dilate(target, morph_kernel, iterations=1)
    elif morph_op == "Opening":
        target = cv2.morphologyEx(target, cv2.MORPH_OPEN, morph_kernel)
    elif morph_op == "Closing":
        target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, morph_kernel)

    final_rgb = cv2.cvtColor(target, cv2.COLOR_GRAY2RGB) if target.ndim == 2 else target

    return {
        "processed_rgb": final_rgb,
        "gray": gray,
        "effective_threshold": int(thresh_val),
        "shape": rgb_img.shape,
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
    }


# ==============================================================================
# MODULE 9: Edge Detection, Corners, ORB Keypoints, BoVW & Transfer Learning
# ==============================================================================
def run_edges_and_features(
    rgb_img: np.ndarray,
    edge_method: str = "Canny",
    canny_low: int = 60,
    canny_high: int = 160,
    sobel_ksize: int = 3,
    harris_k: float = 0.04,
    harris_thresh_pct: float = 0.02,
    orb_max_kp: int = 200,
    bovw_clusters: int = 8,
) -> Dict[str, Any]:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    sk = int(sobel_ksize)
    if sk % 2 == 0:
        sk += 1
    sk = max(3, min(7, sk))

    if edge_method == "Canny":
        edges = cv2.Canny(gray, int(canny_low), int(canny_high))
    elif edge_method == "Sobel Magnitude":
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sk)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sk)
        mag = np.sqrt(gx**2 + gy**2)
        edges = np.uint8(np.clip((mag / (mag.max() + 1e-6)) * 255, 0, 255))
    elif edge_method == "Prewitt":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), -1, kx)
        gy = cv2.filter2D(gray.astype(np.float32), -1, ky)
        mag = np.sqrt(gx**2 + gy**2)
        edges = np.uint8(np.clip((mag / (mag.max() + 1e-6)) * 255, 0, 255))
    else:
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=sk))
        edges = np.uint8(np.clip((lap / (lap.max() + 1e-6)) * 255, 0, 255))

    gray_f = np.float32(gray)
    dst = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=float(harris_k))
    dst_dil = cv2.dilate(dst, None)
    harris_overlay = rgb_img.copy()
    corner_mask = dst_dil > float(harris_thresh_pct) * max(float(dst_dil.max()), 1e-6)
    harris_overlay[corner_mask] = [220, 30, 30]
    harris_count = int(np.sum(corner_mask))

    orb = cv2.ORB_create(nfeatures=int(orb_max_kp))
    kps, desc = orb.detectAndCompute(gray, None)
    orb_img = cv2.drawKeypoints(rgb_img, kps, None, color=(20, 145, 70), flags=0)

    if desc is not None and len(desc) >= max(2, int(bovw_clusters)):
        k_vw = max(2, min(int(bovw_clusters), len(desc)))
        km = KMeans(n_clusters=k_vw, n_init=5, random_state=42)
        vw_ids = km.fit_predict(desc.astype(np.float32))
        counts = np.bincount(vw_ids, minlength=k_vw)
        bovw_df = pd.DataFrame({"Visual Word": [f"VW_{i}" for i in range(k_vw)], "Frequency": counts})
    else:
        bovw_df = pd.DataFrame({"Visual Word": ["VW_0"], "Frequency": [0 if desc is None else len(desc)]})

    edge_density = round(float(np.mean(edges > 30) * 100), 2)

    return {
        "edges_img": edges,
        "edge_density_pct": edge_density,
        "harris_img": harris_overlay,
        "harris_pixel_hits": harris_count,
        "orb_img": orb_img,
        "orb_kp_count": len(kps),
        "bovw_df": bovw_df,
    }


def simulate_transfer_learning(backbone: str, frozen_pct: int, dataset_size: int) -> Dict[str, Any]:
    specs = {
        "AlexNet": {"total_params_m": 61.1, "base_top1": 63.3, "layers": 8},
        "ResNet-50": {"total_params_m": 25.6, "base_top1": 76.1, "layers": 50},
        "MobileNetV2": {"total_params_m": 3.5, "base_top1": 71.9, "layers": 53},
        "ViT-Base/16": {"total_params_m": 86.6, "base_top1": 81.8, "layers": 12},
    }
    sp = specs.get(backbone, specs["ResNet-50"])
    trainable_frac = max(0.02, (100 - int(frozen_pct)) / 100.0)
    trainable_m = round(sp["total_params_m"] * trainable_frac, 2)
    frozen_m = round(sp["total_params_m"] - trainable_m, 2)

    ratio = trainable_m / max(0.1, dataset_size / 1000.0)
    if dataset_size < 500 and frozen_pct < 60:
        risk = "High (Too many trainable params for small dataset — freeze more backbone layers)"
    elif dataset_size >= 5000 and frozen_pct > 90:
        risk = "Underfitting Risk (Large dataset allows unfreezing top residual/attention blocks)"
    else:
        risk = "Well-Balanced (Good bias-variance trade-off for Transfer Learning)"

    return {
        "backbone": backbone,
        "total_params_m": sp["total_params_m"],
        "frozen_params_m": frozen_m,
        "trainable_params_m": trainable_m,
        "imagenet_top1": sp["base_top1"],
        "estimated_speedup": f"{round(1.0 / max(0.18, trainable_frac), 1)}x faster vs. from-scratch",
        "overfitting_assessment": risk,
        "param_per_k_samples": round(ratio, 2),
    }


# ==============================================================================
# MODULE 10: 2D Convolution, ResNet Skip Gradients & ViT Patch Attention
# ==============================================================================
CONV_KERNELS = {
    "Horizontal Edge (Sobel Y)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
    "Vertical Edge (Sobel X)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
    "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "Box Blur (Low-Pass)": np.ones((3, 3), dtype=np.float32) / 9.0,
    "Emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
}


def run_conv_and_resnet_lab(
    rgb_img: np.ndarray,
    kernel_name: str = "Vertical Edge (Sobel X)",
    stride: int = 1,
    padding: int = 1,
    apply_relu: bool = True,
    network_depth: int = 34,
) -> Dict[str, Any]:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    kernel = CONV_KERNELS.get(kernel_name, CONV_KERNELS["Vertical Edge (Sobel X)"])
    k = kernel.shape[0]
    p = int(padding)
    s = max(1, int(stride))

    padded = np.pad(gray, ((p, p), (p, p)), mode="constant", constant_values=0)
    full_conv = cv2.filter2D(padded, cv2.CV_32F, kernel)
    inner = full_conv[k // 2 : padded.shape[0] - k // 2, k // 2 : padded.shape[1] - k // 2]
    fmap = inner[::s, ::s]
    if apply_relu:
        fmap = np.maximum(fmap, 0.0)

    fmap_vis = np.uint8(np.clip((np.abs(fmap) / (np.abs(fmap).max() + 1e-6)) * 255, 0, 255))
    formula_h = (h - k + 2 * p) // s + 1
    formula_w = (w - k + 2 * p) // s + 1

    layers = np.arange(1, int(network_depth) + 1)
    plain_grad = 0.86 ** layers
    resnet_grad = 1.0 / (1.0 + 0.015 * layers)
    grad_df = pd.DataFrame({"Layer Depth": layers, "Plain CNN Gradient Norm": plain_grad, "ResNet (Skip) Gradient Norm": resnet_grad})

    return {
        "feature_map_vis": fmap_vis,
        "input_shape": (h, w),
        "output_shape": (formula_h, formula_w),
        "actual_shape": fmap.shape,
        "grad_df": grad_df,
    }


def run_vit_patch_lab(rgb_img: np.ndarray, patch_size: int = 32, query_patch_idx: int = 0) -> Dict[str, Any]:
    """Slice image into ViT patches, compute linear patch embeddings & cosine self-attention map."""
    p = int(patch_size)
    img_sq = cv2.resize(rgb_img, (256, 256), interpolation=cv2.INTER_AREA)
    grid = 256 // p
    n_patches = grid * grid

    grid_overlay = img_sq.copy()
    for i in range(0, 256, p):
        cv2.line(grid_overlay, (i, 0), (i, 255), (25, 95, 165), 1)
        cv2.line(grid_overlay, (0, i), (255, i), (25, 95, 165), 1)

    patches = []
    for r in range(grid):
        for c in range(grid):
            patch = img_sq[r * p : (r + 1) * p, c * p : (c + 1) * p, :].astype(np.float32).ravel() / 255.0
            pos_feat = np.array([r / max(1, grid - 1), c / max(1, grid - 1)], dtype=np.float32) * 0.25
            patches.append(np.concatenate([patch, pos_feat]))
    E = np.stack(patches, axis=0)

    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
    En = E / norms
    scores = (En @ En.T) * 6.0
    scores -= np.max(scores, axis=1, keepdims=True)
    attn = np.exp(scores) / np.sum(np.exp(scores), axis=1, keepdims=True)

    q_idx = max(0, min(n_patches - 1, int(query_patch_idx)))
    q_r, q_c = divmod(q_idx, grid)
    cv2.rectangle(grid_overlay, (q_c * p, q_r * p), ((q_c + 1) * p - 1, (q_r + 1) * p - 1), (235, 40, 40), 3)

    attn_grid = attn[q_idx].reshape(grid, grid)
    attn_norm = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-6)
    attn_up = cv2.resize(np.uint8(attn_norm * 255), (256, 256), interpolation=cv2.INTER_NEAREST)
    heatmap_bgr = cv2.applyColorMap(attn_up, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img_sq, 0.52, heatmap_rgb, 0.48, 0)

    return {
        "grid_overlay": grid_overlay,
        "attention_overlay": blended,
        "grid_dim": grid,
        "num_patches": n_patches,
        "patch_vector_dim": p * p * 3,
        "query_rc": (q_r, q_c),
        "top_attended_weight": round(float(attn[q_idx].max()), 4),
    }


# ==============================================================================
# MODULE 11: Object Detection (IoU, NMS, YOLO vs R-CNN), Matching & Inpainting
# ==============================================================================
def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def run_nms_simulation(
    rgb_img: np.ndarray,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
) -> Dict[str, Any]:
    """Simulate raw YOLO/Faster-RCNN overlapping proposals and apply live Confidence + NMS filtering."""
    h, w = rgb_img.shape[:2]
    raw_boxes = [
        {"id": "B1", "cls": "Object_A", "conf": 0.94, "box": [int(0.08 * w), int(0.24 * h), int(0.41 * w), int(0.82 * h)]},
        {"id": "B2", "cls": "Object_A", "conf": 0.81, "box": [int(0.11 * w), int(0.27 * h), int(0.43 * w), int(0.80 * h)]},
        {"id": "B3", "cls": "Object_A", "conf": 0.56, "box": [int(0.06 * w), int(0.21 * h), int(0.39 * w), int(0.79 * h)]},
        {"id": "B4", "cls": "Object_B", "conf": 0.89, "box": [int(0.52 * w), int(0.38 * h), int(0.90 * w), int(0.82 * h)]},
        {"id": "B5", "cls": "Object_B", "conf": 0.72, "box": [int(0.55 * w), int(0.42 * h), int(0.88 * w), int(0.84 * h)]},
        {"id": "B6", "cls": "Object_C", "conf": 0.64, "box": [int(0.70 * w), int(0.10 * h), int(0.92 * w), int(0.38 * h)]},
        {"id": "B7", "cls": "Noise_FP", "conf": 0.28, "box": [int(0.42 * w), int(0.08 * h), int(0.60 * w), int(0.32 * h)]},
    ]

    before_img = rgb_img.copy()
    for b in raw_boxes:
        x1, y1, x2, y2 = b["box"]
        cv2.rectangle(before_img, (x1, y1), (x2, y2), (220, 70, 50), 2)
        cv2.putText(before_img, f"{b['id']}:{b['conf']:.2f}", (x1 + 3, max(16, y1 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 40, 30), 1)

    candidates = sorted([b for b in raw_boxes if b["conf"] >= float(conf_thresh)], key=lambda d: d["conf"], reverse=True)
    kept = []
    suppressed = []
    for cand in candidates:
        max_iou = max((compute_iou(cand["box"], k["box"]) for k in kept), default=0.0)
        if max_iou <= float(iou_thresh):
            kept.append(cand)
        else:
            suppressed.append((cand["id"], round(max_iou, 3)))

    after_img = rgb_img.copy()
    for b in kept:
        x1, y1, x2, y2 = b["box"]
        cv2.rectangle(after_img, (x1, y1), (x2, y2), (20, 155, 70), 3)
        cv2.putText(after_img, f"{b['cls']} ({b['conf']:.2f})", (x1 + 3, max(18, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 130, 55), 2)

    return {
        "before_img": before_img,
        "after_img": after_img,
        "raw_count": len(raw_boxes),
        "kept_count": len(kept),
        "suppressed": suppressed,
    }


def run_cv_applications_lab(
    rgb_img: np.ndarray,
    second_rgb_img: np.ndarray | None = None,
    lowe_ratio: float = 0.75,
    min_contour_area: int = 800,
    inpaint_radius: int = 5,
) -> Dict[str, Any]:
    """Run live OpenCV Object/Contour Detection, ORB Image Matching, and Image Recreation (Inpainting)."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    det_img = rgb_img.copy()
    faces_found = 0
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_clf = cv2.CascadeClassifier(cascade_path)
        faces = face_clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        faces_found = len(faces)
        for (x, y, fw, fh) in faces:
            cv2.rectangle(det_img, (x, y), (x + fw, y + fh), (20, 90, 210), 3)
            cv2.putText(det_img, "Face", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 90, 210), 2)
    except Exception:
        pass

    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obj_count = 0
    for cnt in contours:
        if cv2.contourArea(cnt) >= float(min_contour_area):
            x, y, cw, ch = cv2.boundingRect(cnt)
            cv2.rectangle(det_img, (x, y), (x + cw, y + ch), (20, 150, 80), 2)
            obj_count += 1

    if second_rgb_img is None:
        h, w = rgb_img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 14, 0.92)
        img2 = cv2.warpAffine(rgb_img, M, (w, h), borderValue=(235, 235, 235))
    else:
        img2 = cv2.resize(second_rgb_img, (rgb_img.shape[1], rgb_img.shape[0]))

    g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=300)
    kp1, des1 = orb.detectAndCompute(gray, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    good_matches = []
    if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        raw_m = bf.knnMatch(des1, des2, k=2)
        for pair in raw_m:
            if len(pair) == 2 and pair[0].distance < float(lowe_ratio) * pair[1].distance:
                good_matches.append(pair[0])
    good_matches = sorted(good_matches, key=lambda m: m.distance)[:35]
    match_vis = cv2.drawMatches(rgb_img, kp1, img2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    h, w = rgb_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(mask, (int(0.2 * w), int(0.35 * h)), (int(0.8 * w), int(0.65 * h)), 255, 8)
    cv2.circle(mask, (int(0.5 * w), int(0.5 * h)), 14, 255, -1)
    damaged = rgb_img.copy()
    damaged[mask > 0] = [255, 255, 255]
    recreated = cv2.inpaint(damaged, mask, inpaintRadius=max(1, int(inpaint_radius)), flags=cv2.INPAINT_TELEA)

    return {
        "detected_img": det_img,
        "faces_found": faces_found,
        "contours_found": obj_count,
        "match_vis": match_vis,
        "good_matches_count": len(good_matches),
        "damaged_img": damaged,
        "recreated_img": recreated,
    }


DETECTOR_COMPARISON_DF = pd.DataFrame(
    [
        {"Architecture": "R-CNN (2014)", "Type": "Two-Stage", "Region Proposal": "Selective Search (CPU)", "Speed (FPS)": "~0.02 FPS", "Task": "Object Detection"},
        {"Architecture": "Fast R-CNN (2015)", "Type": "Two-Stage", "Region Proposal": "Selective Search + RoI Pool", "Speed (FPS)": "~0.5 FPS", "Task": "Object Detection"},
        {"Architecture": "Faster R-CNN (2015)", "Type": "Two-Stage", "Region Proposal": "Learned RPN (GPU)", "Speed (FPS)": "~7–17 FPS", "Task": "Object Detection"},
        {"Architecture": "Mask R-CNN (2017)", "Type": "Two-Stage", "Region Proposal": "RPN + RoIAlign + Mask Head", "Speed (FPS)": "~5 FPS", "Task": "Instance Segmentation"},
        {"Architecture": "YOLO Family (v1–v11)", "Type": "Single-Stage", "Region Proposal": "Unified Grid / Anchor-Free", "Speed (FPS)": "45–150+ FPS", "Task": "Real-Time Detection"},
    ]
)

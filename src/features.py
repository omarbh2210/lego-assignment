import cv2
import numpy as np

FEATURE_NAMES = [
    "fg_area_ratio", "mean_diff_score",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "bbox_aspect", "bbox_fill_ratio", "width_per_area",
    "num_components", "largest_comp_ratio", "second_comp_ratio", "comp_dx", "comp_dy",
    "gap_col_ratio", "max_gap_width_ratio", "min_mid_col_height", "min_mid_col_chroma",
    "centroid_x", "centroid_y", "std_x", "std_y", "top_half_ratio", "right_half_ratio",
    "mean_h", "mean_s", "mean_v",
    "hue_red_orange", "hue_yellow_green", "hue_cyan_blue", "hue_purple_magenta",
    "canny_edge_ratio", "sobel_x_ratio",
]

def compute_reference_background(empty_image_paths):
    """Averages empty training frames in LAB space to suppress sensor noise."""
    acc = None
    count = 0
    for p in empty_image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        acc = lab if acc is None else acc + lab
        count += 1
    if count == 0:
        raise ValueError("No valid empty training images found to build reference background.")
    return acc / count

def extract_image_features(img_bgr: np.ndarray, bg_lab: np.ndarray, return_mask: bool = False):
    """Extracts 33 foreground silhouette, gap-valley, color, and vertical-edge features."""
    h, w = img_bgr.shape[:2]
    total_px = float(h * w)

    blur = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    dL = np.abs(lab[:, :, 0] - bg_lab[:, :, 0])
    da = np.abs(lab[:, :, 1] - bg_lab[:, :, 1])
    db = np.abs(lab[:, :, 2] - bg_lab[:, :, 2])
    chroma_diff = da + db
    diff_score = 0.22 * dL + 1.2 * chroma_diff

    raw_mask = (diff_score > 22.0).astype(np.uint8) * 255
    raw_mask[:12, :] = 0
    raw_mask[-12:, :] = 0
    raw_mask[:, :12] = 0
    raw_mask[:, -12:] = 0

    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Vertical opening (6x1) erases thin horizontal paper-seam lines inside gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((6, 1), np.uint8))
    # Tall vertical close (15x1) bridges horizontal seams between stacked bricks without closing horizontal gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 1), np.uint8))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw_comps = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= 600:
            raw_comps.append((area, lbl))

    clean_mask = np.zeros_like(mask)
    valid_comps = []
    if raw_comps:
        max_area = max(a for a, _ in raw_comps)
        min_keep_area = max(600, int(0.06 * max_area))
        for area, lbl in raw_comps:
            if area >= min_keep_area:
                clean_mask[labels == lbl] = 255
                valid_comps.append((area, lbl))
    valid_comps.sort(key=lambda t: t[0], reverse=True)

    fg_ys, fg_xs = np.where(clean_mask > 0)
    fg_count = len(fg_xs)
    fg_area_ratio = fg_count / total_px
    mean_diff = float(np.mean(diff_score))

    if fg_count == 0:
        feats = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        feats[1] = mean_diff
        feats[18] = 0.5
        feats[19] = 0.5
        return (feats, clean_mask) if return_mask else feats

    x_min, x_max = int(fg_xs.min()), int(fg_xs.max())
    y_min, y_max = int(fg_ys.min()), int(fg_ys.max())
    bw = float(x_max - x_min + 1)
    bh = float(y_max - y_min + 1)

    bbox_x = x_min / w
    bbox_y = y_min / h
    bbox_w = bw / w
    bbox_h = bh / h
    bbox_aspect = bw / (bh + 1e-5)
    bbox_fill_ratio = fg_count / (bw * bh + 1e-5)
    width_per_area = bbox_w / (fg_area_ratio + 1e-5)

    num_components = float(len(valid_comps))
    largest_comp_ratio = valid_comps[0][0] / fg_count
    second_comp_ratio = (valid_comps[1][0] / fg_count) if len(valid_comps) > 1 else 0.0
    if len(valid_comps) > 1:
        c1 = centroids[valid_comps[0][1]]
        c2 = centroids[valid_comps[1][1]]
        comp_dx = abs(float(c1[0] - c2[0])) / w
        comp_dy = abs(float(c1[1] - c2[1])) / h
    else:
        comp_dx, comp_dy = 0.0, 0.0

    roi_mask = clean_mask[y_min : y_max + 1, x_min : x_max + 1] > 0
    col_heights = np.sum(roi_mask, axis=0).astype(np.float64)
    empty_cols = (col_heights == 0)
    gap_col_ratio = float(np.sum(empty_cols)) / (bw + 1e-5)

    max_run, cur_run = 0, 0
    for is_empty in empty_cols:
        if is_empty:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    max_gap_width_ratio = max_run / float(w)

    if bw >= 10:
        m_start = int(0.2 * bw)
        m_end = max(m_start + 1, int(0.8 * bw))
        mid_heights = col_heights[m_start:m_end]
        med_h = float(np.median(col_heights)) + 1e-5
        min_mid_col_height = float(np.min(mid_heights)) / med_h

        roi_chroma = chroma_diff[y_min : y_max + 1, x_min + m_start : x_min + m_end]
        col_chroma = np.mean(roi_chroma, axis=0)
        min_mid_col_chroma = float(np.min(col_chroma)) / (float(np.max(col_chroma)) + 1e-5)
    else:
        min_mid_col_height = 1.0
        min_mid_col_chroma = 1.0

    centroid_x = float(np.mean(fg_xs)) / w
    centroid_y = float(np.mean(fg_ys)) / h
    std_x = float(np.std(fg_xs)) / w
    std_y = float(np.std(fg_ys)) / h

    mid_y = y_min + 0.5 * bh
    mid_x = x_min + 0.5 * bw
    top_half_ratio = float(np.sum(fg_ys < mid_y)) / fg_count
    right_half_ratio = float(np.sum(fg_xs > mid_x)) / fg_count

    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    fg_hsv = hsv[clean_mask > 0]
    mean_h = float(np.mean(fg_hsv[:, 0])) / 180.0
    mean_s = float(np.mean(fg_hsv[:, 1])) / 255.0
    mean_v = float(np.mean(fg_hsv[:, 2])) / 255.0

    sat_hues = fg_hsv[fg_hsv[:, 1] > 45, 0]
    if len(sat_hues) > 0:
        hue_ro = float(np.sum((sat_hues < 20) | (sat_hues >= 165))) / fg_count
        hue_yg = float(np.sum((sat_hues >= 20) & (sat_hues < 85))) / fg_count
        hue_cb = float(np.sum((sat_hues >= 85) & (sat_hues < 130))) / fg_count
        hue_pm = float(np.sum((sat_hues >= 130) & (sat_hues < 165))) / fg_count
    else:
        hue_ro = hue_yg = hue_cb = hue_pm = 0.0

    gray_roi = cv2.cvtColor(blur[y_min : y_max + 1, x_min : x_max + 1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_roi, 60, 150)
    canny_edge_ratio = float(np.sum(edges > 0)) / total_px

    sobel_x = np.abs(cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3))
    sobel_x_ratio = float(np.sum(sobel_x > 80.0)) / total_px

    feats = np.array([
        fg_area_ratio, mean_diff,
        bbox_x, bbox_y, bbox_w, bbox_h, bbox_aspect, bbox_fill_ratio, width_per_area,
        num_components, largest_comp_ratio, second_comp_ratio, comp_dx, comp_dy,
        gap_col_ratio, max_gap_width_ratio, min_mid_col_height, min_mid_col_chroma,
        centroid_x, centroid_y, std_x, std_y, top_half_ratio, right_half_ratio,
        mean_h, mean_s, mean_v,
        hue_ro, hue_yg, hue_cb, hue_pm,
        canny_edge_ratio, sobel_x_ratio,
    ], dtype=np.float64)

    return (feats, clean_mask) if return_mask else feats
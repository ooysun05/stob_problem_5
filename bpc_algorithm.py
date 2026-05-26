# -*- coding: utf-8 -*-
"""
대상할래말래 BPC Final Code

- Bayer / Quad-Bayer CFA RAW 생성
- 64x64 반복 BP Mask 삽입
- 최종 Detection: Threshold Accumulation Detection
- Correction: Mean / Median / Edge-directed / Wide Search
- 결과 폴더명: 대상할래말래 BPC results

실행 방법
1. 이 파일과 같은 위치에 images 폴더를 만든다.
2. images 폴더 안에 Kodak 이미지 24장을 넣는다.
3. python 대상할래말래_BPC_final.py 실행
"""

import cv2
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ============================================================
# 0. 설정값
# ============================================================

MAX_IMAGES = 24
TILE_SIZE = 64
RESULTS_FOLDER = Path("대상할래말래 BPC results")

CORRECTION_WINDOW = 5

# Single-frame Threshold Detection 기준값
HOT_THRESH = 250
DEAD_THRESH = 5
ADAPTIVE_THRESH = 100

# 최종 Detection: 24장 중 12장 이상에서 같은 좌표가 BP로 검출되면 최종 BP로 판단
ACCUMULATION_RATIO = 0.5

# Cluster Handling 조건
CLUSTER_WINDOW = 5
CLUSTER_COUNT_THRESH = 2
WIDE_SEARCH_WINDOWS = [7, 9, 11]


# ============================================================
# 1. 이미지 불러오기
# ============================================================

def load_images(max_images=24):
    image_folder = Path("images")
    image_files = (
        sorted(list(image_folder.glob("**/*.png")))
        + sorted(list(image_folder.glob("**/*.jpg")))
        + sorted(list(image_folder.glob("**/*.jpeg")))
    )

    if len(image_files) == 0:
        raise FileNotFoundError("images 폴더 안에 이미지 파일이 없습니다.")

    image_files = image_files[:max_images]
    images = []

    for image_path in image_files:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            print(f"이미지 불러오기 실패: {image_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # CFA 처리를 위해 4의 배수 크기로 crop
        h, w = img_rgb.shape[:2]
        h4 = (h // 4) * 4
        w4 = (w // 4) * 4
        img_rgb = img_rgb[:h4, :w4]

        images.append((image_path.stem, img_rgb))
        print(f"불러온 이미지: {image_path.name} / 사용 크기: {w4} x {h4}")

    if len(images) == 0:
        raise RuntimeError("사용 가능한 이미지가 없습니다.")

    # 모든 이미지 크기를 가장 작은 공통 크기로 맞춤
    min_h = min(img.shape[0] for _, img in images)
    min_w = min(img.shape[1] for _, img in images)
    min_h = (min_h // 4) * 4
    min_w = (min_w // 4) * 4

    return [(name, img[:min_h, :min_w]) for name, img in images]


# ============================================================
# 2. CFA Pattern 생성
# 0 = R, 1 = G, 2 = B
# ============================================================

def make_color_map(height, width, pattern="bayer"):
    if pattern == "bayer":
        y, x = np.indices((height, width))
        color_map = np.ones((height, width), dtype=np.uint8)
        color_map[(y % 2 == 0) & (x % 2 == 0)] = 0  # R
        color_map[(y % 2 == 1) & (x % 2 == 1)] = 2  # B
        return color_map

    if pattern == "quad":
        tile = np.array([
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 1, 2, 2],
            [1, 1, 2, 2]
        ], dtype=np.uint8)

        color_map = np.tile(tile, (height // 4 + 1, width // 4 + 1))
        return color_map[:height, :width]

    raise ValueError("pattern은 'bayer' 또는 'quad'만 가능합니다.")


def rgb_to_cfa_raw(img_rgb, color_map):
    raw = np.zeros(color_map.shape, dtype=np.uint8)
    raw[color_map == 0] = img_rgb[:, :, 0][color_map == 0]
    raw[color_map == 1] = img_rgb[:, :, 1][color_map == 1]
    raw[color_map == 2] = img_rgb[:, :, 2][color_map == 2]
    return raw


# ============================================================
# 3. Demosaic
# ============================================================

def simple_demosaic(raw, color_map, kernel_size=5):
    raw_f = raw.astype(np.float32)
    height, width = raw.shape
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)

    for ch in range(3):
        known = (color_map == ch).astype(np.float32)
        values = raw_f * known

        numerator = cv2.filter2D(values, -1, kernel, borderType=cv2.BORDER_REFLECT)
        denominator = cv2.filter2D(known, -1, kernel, borderType=cv2.BORDER_REFLECT)

        channel = np.zeros_like(raw_f)
        valid = denominator > 0
        channel[valid] = numerator[valid] / denominator[valid]
        channel[color_map == ch] = raw_f[color_map == ch]

        rgb[:, :, ch] = channel

    return np.clip(rgb, 0, 255).astype(np.uint8)


def demosaic_bayer_auto(raw, reference_rgb=None, selected_code=None):
    code_list = [
        ("BayerRG2RGB", cv2.COLOR_BayerRG2RGB),
        ("BayerBG2RGB", cv2.COLOR_BayerBG2RGB),
        ("BayerGR2RGB", cv2.COLOR_BayerGR2RGB),
        ("BayerGB2RGB", cv2.COLOR_BayerGB2RGB),
    ]

    if selected_code is not None:
        return cv2.cvtColor(raw, selected_code), selected_code, "selected"

    if reference_rgb is None:
        result = cv2.cvtColor(raw, cv2.COLOR_BayerBG2RGB)
        return result, cv2.COLOR_BayerBG2RGB, "BayerBG2RGB"

    best_img = None
    best_code = None
    best_name = None
    best_psnr = -1

    for name, code in code_list:
        result = cv2.cvtColor(raw, code)
        psnr = peak_signal_noise_ratio(reference_rgb, result, data_range=255)

        if psnr > best_psnr:
            best_psnr = psnr
            best_img = result
            best_code = code
            best_name = name

    return best_img, best_code, best_name


def demosaic_raw(raw, color_map, pattern, reference_rgb=None, bayer_code=None):
    if pattern == "bayer":
        return demosaic_bayer_auto(raw, reference_rgb, bayer_code)

    if pattern == "quad":
        result = simple_demosaic(raw, color_map, kernel_size=5)
        return result, None, "simple_quad"

    raise ValueError("pattern은 'bayer' 또는 'quad'만 가능합니다.")


# ============================================================
# 4. BP Mask 생성 및 BP 삽입
# ============================================================

def make_periodic_bp_mask(height, width, tile_size=64):
    mask = np.zeros((height, width), dtype=bool)
    boxes = []

    # 64x64 타일 안에서 BP 위치는 고정
    cluster_positions = [(12, 12), (12, 34), (34, 12), (34, 34)]
    single_positions = [(10, 52), (32, 8), (54, 25)]

    for y0 in range(0, height, tile_size):
        for x0 in range(0, width, tile_size):
            for dy, dx in cluster_positions:
                y1 = y0 + dy
                x1 = x0 + dx
                y2 = min(y1 + 2, height)
                x2 = min(x1 + 2, width)

                if y1 < height and x1 < width:
                    mask[y1:y2, x1:x2] = True
                    boxes.append((y1, x1, y2, x2))

            for dy, dx in single_positions:
                y = y0 + dy
                x = x0 + dx

                if y < height and x < width:
                    mask[y, x] = True
                    boxes.append((y, x, y + 1, x + 1))

    return mask, boxes


def corrupt_raw_with_bp(raw, mask, seed=0):
    # BP 위치는 고정이고, 해당 위치의 값만 0 또는 255로 랜덤 부여
    rng = np.random.default_rng(seed)
    corrupted = raw.copy()

    random_values = rng.integers(0, 2, size=raw.shape)
    corrupted[mask & (random_values == 0)] = 0
    corrupted[mask & (random_values == 1)] = 255

    return corrupted


# ============================================================
# 5. Detection
# ============================================================

def detect_bp_single_frame_threshold(raw, color_map,
                                     hot_thresh=250,
                                     dead_thresh=5,
                                     adaptive_thresh=100,
                                     window=5):
    raw_f = raw.astype(np.float32)
    detected = np.zeros_like(raw, dtype=bool)
    kernel = np.ones((window, window), dtype=np.float32)

    for ch in range(3):
        ch_mask = (color_map == ch)
        if not ch_mask.any():
            continue

        known = ch_mask.astype(np.float32)
        values = raw_f * known

        sum_vals = cv2.filter2D(values, -1, kernel, borderType=cv2.BORDER_REFLECT)
        count = cv2.filter2D(known, -1, kernel, borderType=cv2.BORDER_REFLECT)

        sum_excl = sum_vals - values
        count_excl = count - known

        valid = ch_mask & (count_excl > 0)

        local_mean = np.zeros_like(raw_f)
        local_mean[valid] = sum_excl[valid] / count_excl[valid]

        diff = np.abs(raw_f - local_mean)

        extreme_detect = valid & ((raw >= hot_thresh) | (raw <= dead_thresh)) & (diff > adaptive_thresh / 2)
        adaptive_detect = valid & (diff > adaptive_thresh)

        detected = detected | extreme_detect | adaptive_detect

    return detected


def threshold_accumulation_detection(corrupted_raw_list, color_map, ratio=0.5):
    """
    최종 적용 Detection
    각 이미지에서 Threshold Detection 수행 후, 같은 좌표가 반복 검출되면 최종 BP로 판단
    """
    h, w = corrupted_raw_list[0].shape
    acc_count = np.zeros((h, w), dtype=np.int32)

    for raw in corrupted_raw_list:
        detected_one = detect_bp_single_frame_threshold(
            raw,
            color_map,
            hot_thresh=HOT_THRESH,
            dead_thresh=DEAD_THRESH,
            adaptive_thresh=ADAPTIVE_THRESH,
            window=CORRECTION_WINDOW
        )
        acc_count += detected_one.astype(np.int32)

    threshold_count = int(np.ceil(len(corrupted_raw_list) * ratio))
    final_detected = acc_count >= threshold_count

    return final_detected, acc_count, threshold_count


def detection_metrics(true_mask, detected_mask):
    tp = np.logical_and(true_mask, detected_mask).sum()
    fp = np.logical_and(~true_mask, detected_mask).sum()
    fn = np.logical_and(true_mask, ~detected_mask).sum()

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return precision, recall, f1, int(tp), int(fp), int(fn)


# ============================================================
# 6. Correction
# ============================================================

def get_valid_same_color_values(raw, mask, color_map, y, x, window=5):
    h, w = raw.shape
    r = window // 2

    y1 = max(0, y - r)
    y2 = min(h, y + r + 1)
    x1 = max(0, x - r)
    x2 = min(w, x + r + 1)

    patch = raw[y1:y2, x1:x2]
    patch_color = color_map[y1:y2, x1:x2]
    current_color = color_map[y, x]

    valid = (patch_color == current_color)

    if mask is not None:
        patch_mask = mask[y1:y2, x1:x2]
        valid = valid & (~patch_mask)

    cy = y - y1
    cx = x - x1
    valid[cy, cx] = False

    return patch[valid]


def mean_correction_cfa(corrupted_raw, correction_mask, color_map, window=5):
    corrected = corrupted_raw.copy().astype(np.float32)

    for y, x in np.argwhere(correction_mask):
        values = get_valid_same_color_values(corrupted_raw, correction_mask, color_map, y, x, window)
        if len(values) > 0:
            corrected[y, x] = np.mean(values)

    return np.clip(corrected, 0, 255).astype(np.uint8)


def median_correction_cfa(corrupted_raw, correction_mask, color_map, window=5):
    corrected = corrupted_raw.copy().astype(np.float32)

    for y, x in np.argwhere(correction_mask):
        values = get_valid_same_color_values(corrupted_raw, correction_mask, color_map, y, x, window)
        if len(values) > 0:
            corrected[y, x] = np.median(values)

    return np.clip(corrected, 0, 255).astype(np.uint8)


def get_same_color_direction_pairs(color_map, y, x, pattern):
    color = color_map[y, x]
    h, w = color_map.shape

    if pattern == "bayer":
        if color == 0 or color == 2:
            candidates = [
                ((y, x - 2), (y, x + 2)),
                ((y - 2, x), (y + 2, x)),
                ((y - 2, x - 2), (y + 2, x + 2)),
                ((y - 2, x + 2), (y + 2, x - 2)),
            ]
        else:
            candidates = [
                ((y, x - 2), (y, x + 2)),
                ((y - 2, x), (y + 2, x)),
                ((y - 1, x - 1), (y + 1, x + 1)),
                ((y - 1, x + 1), (y + 1, x - 1)),
            ]

    elif pattern == "quad":
        candidates = [
            ((y, x - 1), (y, x + 1)),
            ((y - 1, x), (y + 1, x)),
            ((y, x - 4), (y, x + 4)),
            ((y - 4, x), (y + 4, x)),
            ((y - 1, x - 1), (y + 1, x + 1)),
            ((y - 1, x + 1), (y + 1, x - 1)),
        ]
    else:
        return []

    pairs = []

    for (y1, x1), (y2, x2) in candidates:
        if 0 <= y1 < h and 0 <= x1 < w and 0 <= y2 < h and 0 <= x2 < w:
            if color_map[y1, x1] == color and color_map[y2, x2] == color:
                pairs.append(((y1, x1), (y2, x2)))

    return pairs


def edge_aware_correction_cfa(corrupted_raw, correction_mask, color_map, pattern):
    corrected = corrupted_raw.copy().astype(np.float32)

    for y, x in np.argwhere(correction_mask):
        pairs = get_same_color_direction_pairs(color_map, y, x, pattern)
        candidates = []

        for (y1, x1), (y2, x2) in pairs:
            if correction_mask[y1, x1] or correction_mask[y2, x2]:
                continue

            p1 = float(corrupted_raw[y1, x1])
            p2 = float(corrupted_raw[y2, x2])

            gradient = abs(p1 - p2)
            value = (p1 + p2) / 2.0
            candidates.append((gradient, value))

        if len(candidates) > 0:
            candidates.sort(key=lambda item: item[0])
            corrected[y, x] = candidates[0][1]
        else:
            values = get_valid_same_color_values(corrupted_raw, correction_mask, color_map, y, x, CORRECTION_WINDOW)
            if len(values) > 0:
                corrected[y, x] = np.median(values)

    return np.clip(corrected, 0, 255).astype(np.uint8)


def count_neighbor_bad_pixels(correction_mask, y, x, window=5):
    h, w = correction_mask.shape
    r = window // 2

    y1 = max(0, y - r)
    y2 = min(h, y + r + 1)
    x1 = max(0, x - r)
    x2 = min(w, x + r + 1)

    patch = correction_mask[y1:y2, x1:x2].copy()
    patch[y - y1, x - x1] = False

    return int(np.sum(patch))


def find_nearest_valid_same_color(color_map, correction_mask, y, x, dy, dx, color, max_dist):
    h, w = color_map.shape

    for dist in range(1, max_dist + 1):
        ny = y + dy * dist
        nx = x + dx * dist

        if not (0 <= ny < h and 0 <= nx < w):
            continue

        if color_map[ny, nx] == color and not correction_mask[ny, nx]:
            return ny, nx

    return None


def get_wide_same_color_direction_pairs(color_map, correction_mask, y, x, window):
    color = color_map[y, x]
    max_dist = window // 2
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    pairs = []

    for dy, dx in directions:
        p1 = find_nearest_valid_same_color(color_map, correction_mask, y, x, -dy, -dx, color, max_dist)
        p2 = find_nearest_valid_same_color(color_map, correction_mask, y, x, dy, dx, color, max_dist)

        if p1 is not None and p2 is not None:
            pairs.append((p1, p2))

    return pairs


def wide_same_color_median_value(corrupted_raw, correction_mask, color_map, y, x, windows):
    for window in windows:
        values = get_valid_same_color_values(corrupted_raw, correction_mask, color_map, y, x, window)
        if len(values) >= 2:
            return float(np.median(values))
    return None


def proposed_cluster_handling_bpc(corrupted_raw, correction_mask, color_map, pattern,
                                  cluster_window=5, cluster_thresh=2,
                                  wide_windows=None):
    if wide_windows is None:
        wide_windows = WIDE_SEARCH_WINDOWS

    corrected = corrupted_raw.copy().astype(np.float32)

    mode_counter = {
        "isolated_edge": 0,
        "cluster_wide_edge": 0,
        "cluster_wide_median": 0,
        "fallback_median": 0,
        "no_candidate": 0,
    }

    for y, x in np.argwhere(correction_mask):
        neighbor_bp_count = count_neighbor_bad_pixels(correction_mask, y, x, window=cluster_window)
        cluster_flag = neighbor_bp_count >= cluster_thresh
        new_value = None

        if not cluster_flag:
            pairs = get_same_color_direction_pairs(color_map, y, x, pattern)
            candidates = []

            for (y1, x1), (y2, x2) in pairs:
                if correction_mask[y1, x1] or correction_mask[y2, x2]:
                    continue

                p1 = float(corrupted_raw[y1, x1])
                p2 = float(corrupted_raw[y2, x2])

                gradient = abs(p1 - p2)
                value = (p1 + p2) / 2.0
                candidates.append((gradient, value))

            if len(candidates) > 0:
                candidates.sort(key=lambda item: item[0])
                new_value = candidates[0][1]
                mode_counter["isolated_edge"] += 1

        else:
            for window in wide_windows:
                pairs = get_wide_same_color_direction_pairs(color_map, correction_mask, y, x, window)
                candidates = []

                for (y1, x1), (y2, x2) in pairs:
                    p1 = float(corrupted_raw[y1, x1])
                    p2 = float(corrupted_raw[y2, x2])

                    gradient = abs(p1 - p2)
                    value = (p1 + p2) / 2.0
                    candidates.append((gradient, value))

                if len(candidates) > 0:
                    candidates.sort(key=lambda item: item[0])
                    new_value = candidates[0][1]
                    mode_counter["cluster_wide_edge"] += 1
                    break

            if new_value is None:
                new_value = wide_same_color_median_value(corrupted_raw, correction_mask, color_map, y, x, wide_windows)
                if new_value is not None:
                    mode_counter["cluster_wide_median"] += 1

        if new_value is None:
            values = get_valid_same_color_values(corrupted_raw, correction_mask, color_map, y, x, CORRECTION_WINDOW)
            if len(values) > 0:
                new_value = float(np.median(values))
                mode_counter["fallback_median"] += 1
            else:
                mode_counter["no_candidate"] += 1

        if new_value is not None:
            corrected[y, x] = new_value

    return np.clip(corrected, 0, 255).astype(np.uint8), mode_counter


# ============================================================
# 7. 평가 및 저장
# ============================================================

def calculate_metrics(reference_rgb, result_rgb):
    psnr = peak_signal_noise_ratio(reference_rgb, result_rgb, data_range=255)
    ssim = structural_similarity(reference_rgb, result_rgb, channel_axis=2, data_range=255)
    return psnr, ssim


def save_rgb(path, img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)


def save_gray(path, img_gray):
    cv2.imwrite(str(path), img_gray)


def crop_around_box(img, box, pad=50):
    h, w = img.shape[:2]
    y1, x1, y2, x2 = box

    cy1 = max(0, y1 - pad)
    cy2 = min(h, y2 + pad)
    cx1 = max(0, x1 - pad)
    cx2 = min(w, x2 + pad)

    return img[cy1:cy2, cx1:cx2]


def show_comparison(title, images, save_path):
    n = len(images)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    plt.figure(figsize=(6 * cols, 5 * rows))

    for idx, (name, img) in enumerate(images.items(), start=1):
        plt.subplot(rows, cols, idx)
        if img.ndim == 2:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(img)
        plt.title(name, fontsize=10)
        plt.axis("off")

    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# ============================================================
# 8. Pattern별 실험 실행
# ============================================================

def run_pattern_experiment(images, pattern_name, results_folder):
    first_img = images[0][1]
    h, w = first_img.shape[:2]

    color_map = make_color_map(h, w, pattern=pattern_name)
    true_bp_mask, boxes = make_periodic_bp_mask(h, w, tile_size=TILE_SIZE)

    # 모든 이미지의 clean/corrupted RAW를 먼저 생성
    prepared = []
    corrupted_raw_list = []

    for image_index, (image_name, original_rgb) in enumerate(images):
        clean_raw = rgb_to_cfa_raw(original_rgb, color_map)
        corrupted_raw = corrupt_raw_with_bp(clean_raw, true_bp_mask, seed=image_index + 1)

        prepared.append((image_index, image_name, original_rgb, clean_raw, corrupted_raw))
        corrupted_raw_list.append(corrupted_raw)

    # 최종 Detection: Threshold Accumulation Detection
    detected_mask, acc_count, threshold_count = threshold_accumulation_detection(
        corrupted_raw_list,
        color_map,
        ratio=ACCUMULATION_RATIO
    )

    precision, recall, f1, tp, fp, fn = detection_metrics(true_bp_mask, detected_mask)

    print("\n" + "=" * 80)
    print(f"{pattern_name.upper()} Detection 결과")
    print("=" * 80)
    print(f"Threshold Accumulation 기준: {len(images)}장 중 {threshold_count}장 이상 반복 검출")
    print(f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, TP={tp}, FP={fp}, FN={fn}")

    all_records = []

    for image_index, image_name, original_rgb, clean_raw, corrupted_raw in prepared:
        out_folder = results_folder / image_name / pattern_name
        out_folder.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        mean_known_raw = mean_correction_cfa(corrupted_raw, true_bp_mask, color_map, CORRECTION_WINDOW)
        time_mean = time.time() - t0

        t0 = time.time()
        median_known_raw = median_correction_cfa(corrupted_raw, true_bp_mask, color_map, CORRECTION_WINDOW)
        time_median = time.time() - t0

        t0 = time.time()
        edge_known_raw = edge_aware_correction_cfa(corrupted_raw, true_bp_mask, color_map, pattern_name)
        time_edge_known = time.time() - t0

        t0 = time.time()
        wide_known_raw, wide_known_modes = proposed_cluster_handling_bpc(
            corrupted_raw,
            true_bp_mask,
            color_map,
            pattern_name,
            CLUSTER_WINDOW,
            CLUSTER_COUNT_THRESH,
            WIDE_SEARCH_WINDOWS
        )
        time_wide_known = time.time() - t0

        t0 = time.time()
        edge_detected_raw = edge_aware_correction_cfa(corrupted_raw, detected_mask, color_map, pattern_name)
        time_edge_detected = time.time() - t0

        t0 = time.time()
        wide_detected_raw, wide_detected_modes = proposed_cluster_handling_bpc(
            corrupted_raw,
            detected_mask,
            color_map,
            pattern_name,
            CLUSTER_WINDOW,
            CLUSTER_COUNT_THRESH,
            WIDE_SEARCH_WINDOWS
        )
        time_wide_detected = time.time() - t0

        # Demosaic
        if pattern_name == "bayer":
            clean_rgb, bayer_code, bayer_name = demosaic_raw(clean_raw, color_map, pattern_name, reference_rgb=original_rgb)
            corrupted_rgb, _, _ = demosaic_raw(corrupted_raw, color_map, pattern_name, bayer_code=bayer_code)
            mean_rgb, _, _ = demosaic_raw(mean_known_raw, color_map, pattern_name, bayer_code=bayer_code)
            median_rgb, _, _ = demosaic_raw(median_known_raw, color_map, pattern_name, bayer_code=bayer_code)
            edge_known_rgb, _, _ = demosaic_raw(edge_known_raw, color_map, pattern_name, bayer_code=bayer_code)
            wide_known_rgb, _, _ = demosaic_raw(wide_known_raw, color_map, pattern_name, bayer_code=bayer_code)
            edge_detected_rgb, _, _ = demosaic_raw(edge_detected_raw, color_map, pattern_name, bayer_code=bayer_code)
            wide_detected_rgb, _, _ = demosaic_raw(wide_detected_raw, color_map, pattern_name, bayer_code=bayer_code)
        else:
            clean_rgb, _, _ = demosaic_raw(clean_raw, color_map, pattern_name)
            corrupted_rgb, _, _ = demosaic_raw(corrupted_raw, color_map, pattern_name)
            mean_rgb, _, _ = demosaic_raw(mean_known_raw, color_map, pattern_name)
            median_rgb, _, _ = demosaic_raw(median_known_raw, color_map, pattern_name)
            edge_known_rgb, _, _ = demosaic_raw(edge_known_raw, color_map, pattern_name)
            wide_known_rgb, _, _ = demosaic_raw(wide_known_raw, color_map, pattern_name)
            edge_detected_rgb, _, _ = demosaic_raw(edge_detected_raw, color_map, pattern_name)
            wide_detected_rgb, _, _ = demosaic_raw(wide_detected_raw, color_map, pattern_name)

        methods = {
            "No Correction": (corrupted_rgb, 0.0),
            "Mean 5x5 (Known)": (mean_rgb, time_mean),
            "Median 5x5 (Known)": (median_rgb, time_median),
            "CFA-aware Edge-directed (Known)": (edge_known_rgb, time_edge_known),
            "Wide Search Cluster BPC (Known)": (wide_known_rgb, time_wide_known),
            "CFA-aware Edge-directed (Detected)": (edge_detected_rgb, time_edge_detected),
            "Wide Search Cluster BPC (Detected)": (wide_detected_rgb, time_wide_detected),
        }

        for method, (result_rgb, corr_time) in methods.items():
            psnr_clean, ssim_clean = calculate_metrics(clean_rgb, result_rgb)
            psnr_orig, ssim_orig = calculate_metrics(original_rgb, result_rgb)

            all_records.append({
                "Image": image_name,
                "Pattern": pattern_name,
                "Method": method,
                "PSNR_vs_CleanCFA": round(psnr_clean, 4),
                "SSIM_vs_CleanCFA": round(ssim_clean, 6),
                "PSNR_vs_OrigRGB": round(psnr_orig, 4),
                "SSIM_vs_OrigRGB": round(ssim_orig, 6),
                "Det_Precision": round(precision, 4),
                "Det_Recall": round(recall, 4),
                "Det_F1": round(f1, 4),
                "Corr_Time_s": round(corr_time, 4),
                "Wide_IsolatedEdge": wide_known_modes["isolated_edge"],
                "Wide_ClusterWideEdge": wide_known_modes["cluster_wide_edge"],
                "Wide_ClusterWideMedian": wide_known_modes["cluster_wide_median"],
                "Wide_FallbackMedian": wide_known_modes["fallback_median"],
            })

        # 대표 이미지 저장
        save_gray(out_folder / "01_clean_raw.png", clean_raw)
        save_gray(out_folder / "02_corrupted_raw.png", corrupted_raw)
        save_gray(out_folder / "03_true_bp_mask.png", true_bp_mask.astype(np.uint8) * 255)
        save_gray(out_folder / "04_detected_bp_mask.png", detected_mask.astype(np.uint8) * 255)
        save_gray(out_folder / "05_detection_accumulation_count.png", np.clip(acc_count * 10, 0, 255).astype(np.uint8))

        save_rgb(out_folder / "06_clean_demosaic.png", clean_rgb)
        save_rgb(out_folder / "07_corrupted_demosaic.png", corrupted_rgb)
        save_rgb(out_folder / "08_mean_5x5.png", mean_rgb)
        save_rgb(out_folder / "09_median_5x5.png", median_rgb)
        save_rgb(out_folder / "10_edge_directed_known.png", edge_known_rgb)
        save_rgb(out_folder / "11_wide_search_known.png", wide_known_rgb)
        save_rgb(out_folder / "12_edge_directed_detected.png", edge_detected_rgb)
        save_rgb(out_folder / "13_wide_search_detected.png", wide_detected_rgb)

        # 첫 이미지 위주로 비교 이미지 저장
        if image_index == 0:
            full_images = {
                "Clean": clean_rgb,
                "BP Inserted": corrupted_rgb,
                "Mean 5x5": mean_rgb,
                "Median 5x5": median_rgb,
                "Edge-directed": edge_known_rgb,
                "Wide Search": wide_known_rgb,
            }

            show_comparison(
                f"{image_name} / {pattern_name.upper()} - Full Comparison",
                full_images,
                out_folder / "14_full_comparison.png"
            )

            if len(boxes) > 0:
                main_box = boxes[0]
                crop_images = {
                    "Clean Crop": crop_around_box(clean_rgb, main_box),
                    "BP Crop": crop_around_box(corrupted_rgb, main_box),
                    "Mean Crop": crop_around_box(mean_rgb, main_box),
                    "Median Crop": crop_around_box(median_rgb, main_box),
                    "Edge Crop": crop_around_box(edge_known_rgb, main_box),
                    "Wide Crop": crop_around_box(wide_known_rgb, main_box),
                }

                show_comparison(
                    f"{image_name} / {pattern_name.upper()} - Crop Comparison",
                    crop_images,
                    out_folder / "15_crop_comparison.png"
                )

    return all_records


# ============================================================
# 9. 전체 실행
# ============================================================

def main():
    RESULTS_FOLDER.mkdir(exist_ok=True)

    images = load_images(max_images=MAX_IMAGES)
    print(f"\n총 {len(images)}장 이미지 사용")

    all_records = []

    for pattern_name in ["bayer", "quad"]:
        print("\n" + "=" * 80)
        print(f"{pattern_name.upper()} 실험 시작")
        print("=" * 80)

        records = run_pattern_experiment(images, pattern_name, RESULTS_FOLDER)
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    df.to_csv(RESULTS_FOLDER / "metrics_all.csv", index=False, encoding="utf-8-sig")

    avg_df = (
        df.groupby(["Pattern", "Method"], as_index=False)
        .agg({
            "PSNR_vs_CleanCFA": "mean",
            "SSIM_vs_CleanCFA": "mean",
            "PSNR_vs_OrigRGB": "mean",
            "SSIM_vs_OrigRGB": "mean",
            "Det_Precision": "mean",
            "Det_Recall": "mean",
            "Det_F1": "mean",
            "Corr_Time_s": "mean",
            "Wide_IsolatedEdge": "mean",
            "Wide_ClusterWideEdge": "mean",
            "Wide_ClusterWideMedian": "mean",
            "Wide_FallbackMedian": "mean",
        })
    )

    avg_df.to_csv(RESULTS_FOLDER / "metrics_average.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("평균 결과 요약")
    print("=" * 80)
    print(avg_df.to_string(index=False))

    print("\n결과 저장 완료")
    print(f"- 결과 폴더: {RESULTS_FOLDER}")
    print("- 전체 결과: metrics_all.csv")
    print("- 평균 요약: metrics_average.csv")


if __name__ == "__main__":
    main()

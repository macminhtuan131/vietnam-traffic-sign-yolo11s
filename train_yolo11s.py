#!/usr/bin/env python3
"""Leak-free dataset preparation, training, and test evaluation for Vietnam traffic signs (YOLO11s)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import albumentations as A
import cv2
import imagehash
import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO

SPEED_IDS: tuple[int, ...] = (38, 39, 40, 41)
EXTRA_SPEED_AND_STOP_IDS: tuple[int, ...] = (52, 53, 54, 55, 56, 57, 58, 59, 60)
SPEED_AND_STOP_IDS: tuple[int, ...] = SPEED_IDS + EXTRA_SPEED_AND_STOP_IDS
EXTRA_CAR_CLASS_NAMES: tuple[str, ...] = (
    "Giới hạn tốc độ (10km/h)",
    "Giới hạn tốc độ (20km/h)",
    "Giới hạn tốc độ (30km/h)",
    "Giới hạn tốc độ (70km/h)",
    "Giới hạn tốc độ (90km/h)",
    "Giới hạn tốc độ (100km/h)",
    "Giới hạn tốc độ (110km/h)",
    "Giới hạn tốc độ (120km/h)",
    "Dừng lại (STOP)",
)
EXPECTED_CAR_NAMES: tuple[str, ...] = (
    "Green Light",
    "Red Light",
    "Speed Limit 10",
    "Speed Limit 100",
    "Speed Limit 110",
    "Speed Limit 120",
    "Speed Limit 20",
    "Speed Limit 30",
    "Speed Limit 40",
    "Speed Limit 50",
    "Speed Limit 60",
    "Speed Limit 70",
    "Speed Limit 80",
    "Speed Limit 90",
    "Stop",
)
CAR_CLASS_MAP: dict[int, int | None] = {
    0: None,
    1: None,
    2: 52,
    3: 57,
    4: 58,
    5: 59,
    6: 53,
    7: 54,
    8: 41,
    9: 38,
    10: 39,
    11: 55,
    12: 40,
    13: 56,
    14: 60,
}
GTSRB_TRACK_RE = re.compile(r"^(\d{5}_\d{5})_\d{5}_png")
POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

SPLITS: tuple[str, ...] = ("train", "valid", "test")
SPLIT_RATIOS: dict[str, float] = {"train": 0.75, "valid": 0.125, "test": 0.125}

PHASH_DIST_THRESH = 5
RARE_CLASS_THRESH = 150
TARGET_PASTED_PER_SPEED = 350


@dataclass(frozen=True)
class BBox:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_yolo_tuple(self) -> tuple[float, float, float, float]:
        return (self.xc, self.yc, self.w, self.h)

    def to_xyxy(self) -> tuple[float, float, float, float]:
        hw = self.w * 0.5
        hh = self.h * 0.5
        return (self.xc - hw, self.yc - hh, self.xc + hw, self.yc + hh)


@dataclass(frozen=True)
class Sample:
    stem: str
    numeric_stem: int | None
    image_path: Path
    boxes: tuple[BBox, ...]
    phash: int
    source: str = "vn"
    track_key: str | None = None

    @property
    def classes(self) -> frozenset[int]:
        return frozenset(box.class_id for box in self.boxes)


def load_class_names(src: Path) -> list[str]:
    classes_path = src / "classes_vie.txt"
    if not classes_path.is_file():
        raise FileNotFoundError(f"Missing class list file: {classes_path}")
    names = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != 52:
        raise ValueError(f"Expected 52 classes in {classes_path}, found {len(names)}")
    return names


def parse_yolo_label(label_path: Path, num_classes: int) -> tuple[BBox, ...]:
    raw_lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        return ()

    boxes: list[BBox] = []
    for line_no, line in enumerate(raw_lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label (expected 5 fields) at {label_path}:{line_no}: {line!r}")

        cls_val = float(parts[0])
        if not math.isfinite(cls_val) or not cls_val.is_integer():
            raise ValueError(f"Non-integer class_id at {label_path}:{line_no}: {parts[0]!r}")
        class_id = int(cls_val)
        if not (0 <= class_id < num_classes):
            raise ValueError(f"Out-of-range class_id {class_id} at {label_path}:{line_no}")

        coords = [float(v) for v in parts[1:]]
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(f"Non-finite box coordinate at {label_path}:{line_no}")
        xc, yc, w, h = coords
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"Invalid normalized YOLO box {coords} at {label_path}:{line_no}")

        boxes.append(BBox(class_id=class_id, xc=xc, yc=yc, w=w, h=h))
    return tuple(boxes)


def _compute_phash(image_path: Path) -> int:
    with Image.open(image_path) as im:
        return int(str(imagehash.phash(im)), 16)


def load_samples(src: Path, num_classes: int) -> list[Sample]:
    img_dir = src / "images"
    lbl_dir = src / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ under {src}")

    samples: list[Sample] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        boxes = parse_yolo_label(lbl_path, num_classes)
        if not boxes:
            continue

        stem = img_path.stem
        numeric_stem = int(stem) if stem.isdigit() else None
        samples.append(
            Sample(
                stem=stem,
                numeric_stem=numeric_stem,
                image_path=img_path,
                boxes=boxes,
                phash=_compute_phash(img_path),
                source="vn",
                track_key=None,
            )
        )

    if not samples:
        raise RuntimeError(f"No valid .jpg + non-empty .txt pairs found in {src}")
    return samples


def load_car_samples(car_root: Path, num_classes: int) -> list[Sample]:
    car_yaml = car_root / "data.yaml"
    if not car_yaml.is_file():
        raise FileNotFoundError(f"Missing Roboflow data.yaml: {car_yaml}")

    car_cfg = yaml.safe_load(car_yaml.read_text(encoding="utf-8"))
    if not isinstance(car_cfg, dict) or car_cfg.get("names") != list(EXPECTED_CAR_NAMES):
        found = car_cfg.get("names") if isinstance(car_cfg, dict) else type(car_cfg).__name__
        raise ValueError(f"Unexpected class names in {car_yaml}: expected {list(EXPECTED_CAR_NAMES)}, got {found!r}")

    car_exts = {".jpg", ".png"}
    num_car_classes = len(EXPECTED_CAR_NAMES)
    samples: list[Sample] = []

    for sp in SPLITS:
        img_dir = car_root / sp / "images"
        lbl_dir = car_root / sp / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f"Expected images/ and labels/ under {car_root / sp}")

        idx = 0
        img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in car_exts)
        for img_path in img_paths:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            raw_boxes = parse_yolo_label(lbl_path, num_car_classes)
            remapped: list[BBox] = []
            for box in raw_boxes:
                mapped_cid = CAR_CLASS_MAP[box.class_id]
                if mapped_cid is None:
                    continue
                if not (0 <= mapped_cid < num_classes):
                    raise ValueError(
                        f"Remapped class_id {mapped_cid} out of range for num_classes={num_classes} at {lbl_path}"
                    )
                remapped.append(BBox(class_id=mapped_cid, xc=box.xc, yc=box.yc, w=box.w, h=box.h))
            if not remapped:
                continue

            track_match = GTSRB_TRACK_RE.match(img_path.stem)
            track_key = track_match.group(1) if track_match else None
            stem = f"car_{sp}_{idx:05d}"
            idx += 1

            samples.append(
                Sample(
                    stem=stem,
                    numeric_stem=None,
                    image_path=img_path,
                    boxes=tuple(remapped),
                    phash=_compute_phash(img_path),
                    source="car",
                    track_key=track_key,
                )
            )

    if not samples:
        raise RuntimeError(f"No valid car samples after filtering in {car_root}")
    return samples


def _group_same_source(samples: list[Sample]) -> list[list[Sample]]:
    n = len(samples)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    track_reps: dict[str, int] = {}
    for idx, sample in enumerate(samples):
        if sample.track_key is not None:
            rep = track_reps.setdefault(sample.track_key, idx)
            union(rep, idx)

    phashes = np.fromiter((s.phash for s in samples), dtype=np.uint64, count=n)
    for i in range(n - 1):
        xor_bytes = np.bitwise_xor(phashes[i], phashes[i + 1 :]).view(np.uint8).reshape(-1, 8)
        dists = POPCOUNT_LUT[xor_bytes].sum(axis=1)
        for offset in np.flatnonzero(dists <= PHASH_DIST_THRESH):
            union(i, i + 1 + int(offset))

    grouped: dict[int, list[Sample]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        grouped[find(idx)].append(sample)

    groups = list(grouped.values())
    for g in groups:
        g.sort(key=lambda s: s.stem)
    return groups


def build_groups(samples: list[Sample]) -> list[list[Sample]]:
    by_source: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_source[sample.source].append(sample)

    groups: list[list[Sample]] = []
    for source in sorted(by_source):
        groups.extend(_group_same_source(by_source[source]))

    groups.sort(key=lambda g: (g[0].source, g[0].stem))
    return groups


def assign_groups_to_splits(
    groups: list[list[Sample]],
    seed: int,
    priority_ids: tuple[int, ...] = SPEED_IDS,
) -> dict[str, list[tuple[int, list[Sample]]]]:
    rng = random.Random(seed)
    priority_set = frozenset(priority_ids)
    indexed_groups = list(enumerate(groups))
    rng.shuffle(indexed_groups)

    group_cls_counts: dict[int, Counter[int]] = {}
    cls_group_freq: Counter[int] = Counter()
    total_cls_counts: Counter[int] = Counter()

    for gid, grp in indexed_groups:
        cnt: Counter[int] = Counter(box.class_id for s in grp for box in s.boxes)
        group_cls_counts[gid] = cnt
        total_cls_counts.update(cnt)
        for cid in cnt:
            cls_group_freq[cid] += 1

    # Place groups carrying rarest classes first; prioritize groups with priority classes too
    def group_priority(item: tuple[int, list[Sample]]) -> tuple[int, int, int]:
        gid, grp = item
        cids = group_cls_counts[gid].keys()
        min_freq = min(cls_group_freq[c] for c in cids)
        has_speed = 0 if any(c in priority_set for c in cids) else 1
        return (min_freq, has_speed, -len(grp))

    indexed_groups.sort(key=group_priority)

    total_images = sum(len(g) for _, g in indexed_groups)
    split_groups: dict[str, list[tuple[int, list[Sample]]]] = {s: [] for s in SPLITS}
    split_img_counts: dict[str, int] = {s: 0 for s in SPLITS}
    split_cls_counts: dict[str, Counter[int]] = {s: Counter() for s in SPLITS}
    remaining_cls_groups: Counter[int] = Counter(cls_group_freq)

    for gid, grp in indexed_groups:
        g_cnt = group_cls_counts[gid]
        g_len = len(grp)
        cids = list(g_cnt.keys())

        # Hard constraint: any group containing a freq==1 class MUST go to train
        if any(cls_group_freq[cid] == 1 for cid in cids):
            best_split = "train"
        else:
            best_split = "train"
            best_score = -float("inf")

            for split in SPLITS:
                ratio = SPLIT_RATIOS[split]
                target_imgs = total_images * ratio
                cur_imgs = split_img_counts[split]

                # Allow exceeding the 1.12 eval image-budget cap if this group covers
                # a freq>=3 class (or second group of a freq==2 class) still at 0 in split
                needs_eval_coverage = split != "train" and any(
                    (cls_group_freq[cid] >= 3 and split_cls_counts[split][cid] == 0)
                    or (
                        cls_group_freq[cid] == 2
                        and split_cls_counts["train"][cid] > 0
                        and split_cls_counts["valid"][cid] == 0
                        and split_cls_counts["test"][cid] == 0
                    )
                    for cid in cids
                )
                if split != "train" and (cur_imgs + g_len) > target_imgs * 1.12 and not needs_eval_coverage:
                    continue

                score = 0.0

                for cid, count in g_cnt.items():
                    freq = cls_group_freq[cid]
                    cur = split_cls_counts[split][cid]
                    rem = remaining_cls_groups[cid]
                    uncovered_count = sum(1 for s in SPLITS if split_cls_counts[s][cid] == 0)
                    target = max(total_cls_counts[cid] * ratio, 1e-6)

                    if freq == 2:
                        if split == "train":
                            if cur == 0:
                                score += 500.0 if rem == 1 else 40.0
                        else:
                            if split_cls_counts["train"][cid] > 0 and (
                                split_cls_counts["valid"][cid] == 0 and split_cls_counts["test"][cid] == 0
                            ):
                                score += 120.0
                            elif split_cls_counts["train"][cid] == 0 and rem == 1:
                                score -= 500.0
                            elif cur == 0 and split_cls_counts["valid"][cid] == 0 and split_cls_counts["test"][cid] == 0:
                                score += 20.0
                    else:
                        if cur == 0:
                            score += 80.0 if cid in priority_set else 40.0
                            if rem <= uncovered_count:
                                score += 500.0 if (split == "train" and rem == 1) else 250.0

                    before_err = abs(cur - target) / target
                    after_err = abs((cur + count) - target) / target
                    weight = 3.0 if cid in priority_set else 1.0
                    score += weight * (before_err - after_err)

                # Image count balance term
                img_before = abs(cur_imgs - target_imgs) / max(total_images, 1)
                img_after = abs((cur_imgs + g_len) - target_imgs) / max(total_images, 1)
                score += 12.0 * (img_before - img_after)

                if score > best_score:
                    best_score = score
                    best_split = split

        split_groups[best_split].append((gid, grp))
        split_img_counts[best_split] += g_len
        split_cls_counts[best_split].update(g_cnt)
        for cid in cids:
            remaining_cls_groups[cid] -= 1

    return split_groups


def _write_yolo_labels(boxes: tuple[BBox, ...] | list[BBox], lbl_out: Path) -> None:
    lines = [f"{b.class_id} {b.xc:.6f} {b.yc:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
    lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_yolo_sample(
    image_bgr: np.ndarray, boxes: tuple[BBox, ...] | list[BBox], img_out: Path, lbl_out: Path
) -> None:
    cv2.imwrite(str(img_out), image_bgr)
    _write_yolo_labels(boxes, lbl_out)


def add_mild_haze(
    image: np.ndarray,
    alpha: float | None = None,
    rng: random.Random | None = None,
    **_: object,
) -> np.ndarray:
    a = alpha if alpha is not None else (rng or random).uniform(0.15, 0.40)
    haze = np.array((210.0, 215.0, 220.0), dtype=np.float32)
    blended = image.astype(np.float32) * (1.0 - a) + haze * a
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def build_safe_transforms(seed: int) -> tuple[A.Compose, A.Compose]:
    haze_rng = random.Random(seed + 2)
    haze_fn = partial(add_mild_haze, rng=haze_rng)

    # STRICTLY NO HorizontalFlip and NO VerticalFlip (traffic sign direction/text is asymmetric)
    light_tf = A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.6),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=12, p=0.5),
            A.OneOf(
                [
                    A.ImageCompression(quality_range=(70, 95), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.35,
            ),
            A.Lambda(image=haze_fn, p=0.18),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            clip=True,
            min_visibility=0.4,
        ),
        seed=seed,
    )

    strong_tf = A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=0.7),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.6),
            A.OneOf(
                [
                    A.ImageCompression(quality_range=(65, 95), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.4,
            ),
            A.Affine(
                rotate=(-8, 8),
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                p=0.75,
            ),
            A.Lambda(image=haze_fn, p=0.18),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            clip=True,
            min_visibility=0.4,
        ),
        seed=seed + 1,
    )
    return light_tf, strong_tf


def apply_transform(
    tf: A.Compose, image_bgr: np.ndarray, boxes: tuple[BBox, ...] | list[BBox]
) -> tuple[np.ndarray, list[BBox]]:
    if not boxes:
        return image_bgr, []
    raw_bboxes = [b.to_yolo_tuple() for b in boxes]
    raw_labels = [b.class_id for b in boxes]
    out = tf(image=image_bgr, bboxes=raw_bboxes, class_labels=raw_labels)

    result: list[BBox] = []
    for cid, (xc, yc, bw, bh) in zip(out["class_labels"], out["bboxes"]):
        xc_c = min(max(float(xc), 0.0), 1.0)
        yc_c = min(max(float(yc), 0.0), 1.0)
        bw_c = min(max(float(bw), 0.0), 1.0)
        bh_c = min(max(float(bh), 0.0), 1.0)
        if bw_c > 1e-4 and bh_c > 1e-4:
            result.append(BBox(class_id=int(cid), xc=xc_c, yc=yc_c, w=bw_c, h=bh_c))
    return out["image"], result


def collect_speed_crops(
    train_samples: list[Sample],
    target_ids: tuple[int, ...] = SPEED_IDS,
) -> dict[int, list[np.ndarray]]:
    target_set = frozenset(target_ids)
    primary_crops: dict[int, list[np.ndarray]] = {cid: [] for cid in target_ids}
    fallback_crops: dict[int, list[np.ndarray]] = {cid: [] for cid in target_ids}

    for sample in train_samples:
        if not any(b.class_id in target_set for b in sample.boxes):
            continue
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        for box in sample.boxes:
            if box.class_id not in target_set:
                continue
            x1 = max(0, int(round((box.xc - box.w * 0.5) * iw)))
            y1 = max(0, int(round((box.yc - box.h * 0.5) * ih)))
            x2 = min(iw, int(round((box.xc + box.w * 0.5) * iw)))
            y2 = min(ih, int(round((box.yc + box.h * 0.5) * ih)))
            cw, ch = x2 - x1, y2 - y1
            if cw < 14 or ch < 14:
                continue
            aspect = ch / cw
            if not (0.55 <= aspect <= 1.70):
                continue
            crop = img[y1:y2, x1:x2].copy()
            if cw >= 20 and ch >= 20 and 0.65 <= aspect <= 1.55:
                primary_crops[box.class_id].append(crop)
            else:
                fallback_crops[box.class_id].append(crop)

    crops: dict[int, list[np.ndarray]] = {}
    for cid in target_ids:
        pool = list(primary_crops[cid])
        if len(pool) < 25:
            pool.extend(fallback_crops[cid])
        crops[cid] = pool
    return crops


def boxes_non_overlapping(candidate: BBox, existing: list[BBox], margin: float = 0.01) -> bool:
    cx1, cy1, cx2, cy2 = candidate.to_xyxy()
    cx1 -= margin
    cy1 -= margin
    cx2 += margin
    cy2 += margin
    for b in existing:
        bx1, by1, bx2, by2 = b.to_xyxy()
        if not (cx2 <= bx1 or cx1 >= bx2 or cy2 <= by1 or cy1 >= by2):
            return False
    return True


def blend_crop_onto_host(host: np.ndarray, crop: np.ndarray, x1: int, y1: int, pw: int, ph: int) -> None:
    resized = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA if pw < crop.shape[1] else cv2.INTER_CUBIC)
    roi = host[y1 : y1 + ph, x1 : x1 + pw]

    # Mild brightness/color matching toward local host patch while preserving sign identity
    roi_f = roi.astype(np.float32)
    crop_f = resized.astype(np.float32)
    roi_mean = roi_f.mean(axis=(0, 1), keepdims=True)
    crop_mean = crop_f.mean(axis=(0, 1), keepdims=True)
    shifted = np.clip(crop_f + 0.30 * (roi_mean - crop_mean), 0.0, 255.0)

    # Soft elliptical feathered alpha mask avoids harsh square paste seams
    yy, xx = np.ogrid[:ph, :pw]
    cy, cx = (ph - 1) * 0.5, (pw - 1) * 0.5
    rx, ry = max(pw * 0.48, 1.0), max(ph * 0.48, 1.0)
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    alpha = np.clip((1.05 - dist) / 0.25, 0.0, 1.0).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(1.0, min(pw, ph) * 0.06))
    alpha_3 = alpha[:, :, None]

    blended = shifted * alpha_3 + roi_f * (1.0 - alpha_3)
    host[y1 : y1 + ph, x1 : x1 + pw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def copy_paste_speed_signs(
    train_samples: list[Sample],
    crops: dict[int, list[np.ndarray]],
    dst_train_dir: Path,
    seed: int,
    targets: dict[int, int] | None = None,
) -> Counter[int]:
    if targets is None:
        targets = {cid: TARGET_PASTED_PER_SPEED for cid in SPEED_IDS}

    host_samples = [s for s in train_samples if s.source == "vn"]
    if not host_samples:
        print("Warning: no VN host images in train split; skipping copy-paste.")
        return Counter()

    available_cids = [cid for cid, tgt in targets.items() if tgt > 0 and crops.get(cid)]
    if not available_cids:
        print("Warning: no speed-sign crops met minimum size in train split; skipping copy-paste.")
        return Counter()

    rng = random.Random(seed + 1000)
    pasted_counts: Counter[int] = Counter()
    synth_idx = 0

    while any(pasted_counts[cid] < targets[cid] for cid in available_cids):
        host_sample = rng.choice(host_samples)
        host_img = cv2.imread(str(host_sample.image_path))
        if host_img is None:
            continue
        ih, iw = host_img.shape[:2]
        host_boxes = list(host_sample.boxes)

        remaining = [cid for cid in available_cids if pasted_counts[cid] < targets[cid]]
        num_to_paste = min(rng.choice([1, 2]), len(remaining))
        remaining.sort(key=lambda c: pasted_counts[c] / targets[c])
        chosen_cids = rng.sample(remaining[: max(num_to_paste, min(len(remaining), 3))], k=num_to_paste)

        placed_any = False
        for cid in chosen_cids:
            crop = rng.choice(crops[cid])
            ch, cw = crop.shape[:2]
            aspect = ch / max(cw, 1)

            for _ in range(40):
                w_norm = rng.uniform(0.018, 0.105)
                pw_base = max(12, int(round(w_norm * iw)))
                ph = max(12, int(round(pw_base * aspect)))
                aspect_scale = rng.uniform(0.70, 1.10)
                pw = max(12, int(round(pw_base * aspect_scale)))
                w_actual = pw / iw
                h_actual = ph / ih
                if w_actual >= 0.45 or h_actual >= 0.45:
                    continue

                xc = rng.uniform(max(0.10, w_actual * 0.5 + 0.01), min(0.90, 1.0 - w_actual * 0.5 - 0.01))
                yc = rng.uniform(max(0.24, h_actual * 0.5 + 0.01), min(0.62, 1.0 - h_actual * 0.5 - 0.01))

                x1 = int(round((xc - w_actual * 0.5) * iw))
                y1 = int(round((yc - h_actual * 0.5) * ih))
                x1 = max(0, min(x1, iw - pw))
                y1 = max(0, min(y1, ih - ph))

                xc_final = (x1 + pw * 0.5) / iw
                yc_final = (y1 + ph * 0.5) / ih
                cand = BBox(class_id=cid, xc=xc_final, yc=yc_final, w=pw / iw, h=ph / ih)

                if boxes_non_overlapping(cand, host_boxes, margin=0.01):
                    blend_crop_onto_host(host_img, crop, x1, y1, pw, ph)
                    host_boxes.append(cand)
                    pasted_counts[cid] += 1
                    placed_any = True
                    break

        if placed_any:
            out_stem = f"{host_sample.stem}_cp{synth_idx}"
            write_yolo_sample(
                host_img,
                host_boxes,
                dst_train_dir / "images" / f"{out_stem}.jpg",
                dst_train_dir / "labels" / f"{out_stem}.txt",
            )
            synth_idx += 1

    return pasted_counts


def compute_split_stats(
    split_dir: Path,
    tracked_ids: tuple[int, ...] = SPEED_IDS,
) -> tuple[int, int, dict[int, dict[str, float]]]:
    lbl_files = sorted((split_dir / "labels").glob("*.txt"))
    img_count = len(list((split_dir / "images").glob("*.jpg")))
    box_count = 0
    speed_y: dict[int, list[float]] = {cid: [] for cid in tracked_ids}
    speed_w: dict[int, list[float]] = {cid: [] for cid in tracked_ids}

    for lbl in lbl_files:
        for line in lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cid = int(float(parts[0]))
            _xc, yc, w, _h = map(float, parts[1:])
            box_count += 1
            if cid in speed_y:
                speed_y[cid].append(yc)
                speed_w[cid].append(w)

    speed_stats: dict[int, dict[str, float]] = {}
    for cid in tracked_ids:
        ys = speed_y[cid]
        ws = speed_w[cid]
        speed_stats[cid] = {
            "count": float(len(ys)),
            "y_avg": sum(ys) / len(ys) if ys else 0.0,
            "w_max": max(ws) if ws else 0.0,
        }
    return img_count, box_count, speed_stats


def print_speed_stats(
    header: str,
    speed_stats: dict[int, dict[str, float]],
    class_names: list[str],
    tracked_ids: tuple[int, ...] = SPEED_IDS,
    valid_stats: dict[int, dict[str, float]] | None = None,
    test_stats: dict[int, dict[str, float]] | None = None,
) -> None:
    print(header)
    for cid in tracked_ids:
        st = speed_stats[cid]
        if valid_stats is not None and test_stats is not None:
            v_cnt = int(valid_stats[cid]["count"])
            t_cnt = int(test_stats[cid]["count"])
            print(
                f"  class {cid:2d} ({class_names[cid]}): "
                f"train/valid/test={int(st['count']):4d}/{v_cnt:4d}/{t_cnt:4d}, "
                f"train_y_avg={st['y_avg']:.3f}, train_w_max={st['w_max']:.3f}"
            )
        else:
            print(
                f"  class {cid:2d} ({class_names[cid]}): "
                f"boxes={int(st['count']):4d}, y_avg={st['y_avg']:.3f}, w_max={st['w_max']:.3f}"
            )


def verify_no_leakage(dst: Path, manifest_rows: list[tuple[str, str, int, str, str]]) -> None:
    split_base_stems: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_groups: dict[str, set[int]] = {s: set() for s in SPLITS}
    for img_name, _source, gid, split, _ in manifest_rows:
        split_base_stems[split].add(Path(img_name).stem)
        split_groups[split].add(gid)

    split_file_stems: dict[str, set[str]] = {
        s: {p.stem for p in (dst / s / "images").glob("*.jpg")} for s in SPLITS
    }

    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            assert not (split_base_stems[s1] & split_base_stems[s2]), f"Base stem overlap between {s1} and {s2}"
            assert not (split_groups[s1] & split_groups[s2]), f"group_id overlap between {s1} and {s2}"
            assert not (split_file_stems[s1] & split_file_stems[s2]), f"File stem overlap between {s1} and {s2}"

    split_disk_classes: dict[str, set[int]] = {}
    for split in SPLITS:
        cids: set[int] = set()
        for lbl in (dst / split / "labels").glob("*.txt"):
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cids.add(int(float(line.split()[0])))
        split_disk_classes[split] = cids

    eval_disk_classes = split_disk_classes["valid"] | split_disk_classes["test"]
    starved = sorted(eval_disk_classes - split_disk_classes["train"])
    assert not starved, f"Classes present in valid/test on disk have 0 labels in train on disk: {starved}"


def prepare_dataset(src: Path, dst: Path, seed: int = 42, extra_car: Path | None = None) -> Path:
    src = src.resolve()
    dst = dst.resolve()

    if dst.exists():
        shutil.rmtree(dst)
    for split in SPLITS:
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)

    vn_class_names = load_class_names(src)
    class_names = list(vn_class_names)
    samples = load_samples(src, len(vn_class_names))
    if extra_car is not None:
        extra_car = extra_car.resolve()
        class_names.extend(EXTRA_CAR_CLASS_NAMES)
        samples.extend(load_car_samples(extra_car, len(class_names)))

    active_priority_ids = SPEED_AND_STOP_IDS if extra_car is not None else SPEED_IDS
    groups = build_groups(samples)
    cls_group_freq = Counter(cid for grp in groups for cid in {box.class_id for s in grp for box in s.boxes})
    split_groups = assign_groups_to_splits(groups, seed=seed, priority_ids=active_priority_ids)

    # Write split_manifest.csv
    manifest_rows: list[tuple[str, str, int, str, str]] = []
    split_samples: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        for gid, grp in split_groups[split]:
            for sample in grp:
                split_samples[split].append(sample)
                cls_str = ";".join(str(c) for c in sorted(sample.classes))
                manifest_rows.append((f"{sample.stem}.jpg", sample.source, gid, split, cls_str))

    manifest_rows.sort(key=lambda r: (r[3], r[2], r[0]))
    manifest_path = dst / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "source", "group_id", "split", "classes"])
        writer.writerows(manifest_rows)

    # Count original train class instances to determine rare classes (< 150 boxes)
    train_samples = split_samples["train"]
    train_cls_counts = Counter(box.class_id for s in train_samples for box in s.boxes)
    valid_cls_counts = Counter(box.class_id for s in split_samples["valid"] for box in s.boxes)
    test_cls_counts = Counter(box.class_id for s in split_samples["test"] for box in s.boxes)

    eval_classes = set(valid_cls_counts) | set(test_cls_counts)
    missing_in_train = sorted(cid for cid in eval_classes if train_cls_counts[cid] == 0)
    assert not missing_in_train, f"Classes present in valid/test have 0 boxes in train: {missing_in_train}"

    for cid in active_priority_ids:
        assert train_cls_counts[cid] > 0, (
            f"Priority class {cid} has 0 boxes in train: "
            f"train={train_cls_counts[cid]}, valid={valid_cls_counts[cid]}, test={test_cls_counts[cid]}"
        )
        g_freq = cls_group_freq[cid]
        if g_freq >= 3:
            assert valid_cls_counts[cid] > 0 and test_cls_counts[cid] > 0, (
                f"Priority class {cid} (group_freq={g_freq}) missing valid/test coverage: "
                f"train={train_cls_counts[cid]}, valid={valid_cls_counts[cid]}, test={test_cls_counts[cid]}"
            )
        elif g_freq == 1:
            assert valid_cls_counts[cid] == 0 and test_cls_counts[cid] == 0, (
                f"Single-group class {cid} leaked into eval splits: "
                f"train={train_cls_counts[cid]}, valid={valid_cls_counts[cid]}, test={test_cls_counts[cid]}"
            )

    speed_cov = ", ".join(
        f"c{cid}={train_cls_counts[cid]}/{valid_cls_counts[cid]}/{test_cls_counts[cid]}"
        for cid in active_priority_ids
    )
    print(f"[Split Verification] All eval classes present in train; priority classes (train/valid/test): {speed_cov}")

    rare_classes = {cid for cid in range(len(class_names)) if train_cls_counts[cid] < RARE_CLASS_THRESH}

    light_tf, strong_tf = build_safe_transforms(seed=seed)

    # Populate train split: original + selective light aug (_a) + VN rare strong aug (_r0, _r1, ...)
    for sample in train_samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {sample.image_path}")
        orig_boxes = list(sample.boxes)

        write_yolo_sample(
            img,
            orig_boxes,
            dst / "train" / "images" / f"{sample.stem}.jpg",
            dst / "train" / "labels" / f"{sample.stem}.txt",
        )

        do_light = sample.source == "vn" or (
            sample.source == "car"
            and (
                (sample.track_key is None and max(b.w for b in orig_boxes) <= 0.5)
                or any(train_cls_counts[c] < 200 for c in sample.classes)
            )
        )
        if do_light:
            light_img, light_boxes = apply_transform(light_tf, img, orig_boxes)
            if light_boxes:
                write_yolo_sample(
                    light_img,
                    light_boxes,
                    dst / "train" / "images" / f"{sample.stem}_a.jpg",
                    dst / "train" / "labels" / f"{sample.stem}_a.txt",
                )

        if sample.source == "vn" and (sample.classes & rare_classes):
            # 3 copies for very rare (< 60 boxes), 2 copies for 60..149
            min_cls_cnt = min(train_cls_counts[c] for c in (sample.classes & rare_classes))
            n_copies = 3 if min_cls_cnt < 60 else 2
            for k in range(n_copies):
                strong_img, strong_boxes = apply_transform(strong_tf, img, orig_boxes)
                if strong_boxes:
                    write_yolo_sample(
                        strong_img,
                        strong_boxes,
                        dst / "train" / "images" / f"{sample.stem}_r{k}.jpg",
                        dst / "train" / "labels" / f"{sample.stem}_r{k}.txt",
                    )

    # Copy valid and test cleanly without augmentation
    for split in ("valid", "test"):
        for sample in split_samples[split]:
            out_img = dst / split / "images" / f"{sample.stem}.jpg"
            if sample.image_path.suffix.lower() in {".jpg", ".jpeg"}:
                shutil.copy2(sample.image_path, out_img)
            else:
                img = cv2.imread(str(sample.image_path))
                if img is None:
                    raise RuntimeError(f"Failed to read image: {sample.image_path}")
                cv2.imwrite(str(out_img), img)
            _write_yolo_labels(sample.boxes, dst / split / "labels" / f"{sample.stem}.txt")

    # Pre-copy-paste train stats
    train_imgs_before, train_boxes_before, speed_before = compute_split_stats(
        dst / "train", tracked_ids=active_priority_ids
    )
    print_speed_stats(
        "\n[Train speed classes BEFORE copy-paste]",
        speed_before,
        class_names,
        tracked_ids=active_priority_ids,
    )

    # Speed-sign copy-paste context debiasing (strictly train split only)
    cp_targets = (
        {cid: 250 for cid in SPEED_IDS} | {cid: 150 for cid in EXTRA_SPEED_AND_STOP_IDS}
        if extra_car is not None
        else {cid: TARGET_PASTED_PER_SPEED for cid in SPEED_IDS}
    )
    speed_crops = collect_speed_crops(train_samples, target_ids=active_priority_ids)
    pasted = copy_paste_speed_signs(train_samples, speed_crops, dst / "train", seed=seed, targets=cp_targets)
    print(f"\nCopy-paste added instances per speed class: {dict(sorted(pasted.items()))}")

    # Write dataset.yaml
    dataset_yaml = dst / "dataset.yaml"
    yaml_payload = {
        "path": str(dst),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with dataset_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_payload, f, allow_unicode=True, sort_keys=False)

    # Verify zero leakage and print summary
    verify_no_leakage(dst, manifest_rows)
    print("\n[Dataset Summary]")
    print(f"Total valid source samples: {len(samples)} across {len(groups)} leak-free groups")
    all_split_stats: dict[str, dict[int, dict[str, float]]] = {}
    for split in SPLITS:
        n_imgs, n_boxes, sp_stats = compute_split_stats(dst / split, tracked_ids=active_priority_ids)
        all_split_stats[split] = sp_stats
        orig_n = len(split_samples[split])
        vn_n = sum(1 for s in split_samples[split] if s.source == "vn")
        car_n = sum(1 for s in split_samples[split] if s.source == "car")
        print(
            f"  {split:5s}: orig_images={orig_n:4d} (vn={vn_n:4d}, car={car_n:4d}), "
            f"final_images={n_imgs:4d}, boxes={n_boxes:5d}"
        )
    print_speed_stats(
        f"\n[Train speed classes AFTER copy-paste] (was {train_imgs_before} imgs / {train_boxes_before} boxes)",
        all_split_stats["train"],
        class_names,
        tracked_ids=active_priority_ids,
        valid_stats=all_split_stats["valid"],
        test_stats=all_split_stats["test"],
    )

    print(f"\nDataset ready at {dst} (manifest: {manifest_path}, yaml: {dataset_yaml})")
    return dataset_yaml


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    raise SystemExit(
        "ERROR: CUDA is unavailable (torch.cuda.is_available() == False). "
        "If NVIDIA NVML Error 804 occurred after a driver update, reboot Ubuntu to reload the NVIDIA kernel module, "
        "or pass --device cpu explicitly."
    )


def train_and_eval(args: argparse.Namespace) -> None:
    dst = Path(args.dst).resolve()
    dataset_yaml = dst / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise SystemExit(f"ERROR: Missing {dataset_yaml}. Run without --skip-prepare first to build the dataset.")

    resolved_device = resolve_device(args.device)
    print(f"Using device: {resolved_device}")

    model = YOLO(args.weights)
    model.train(
        data=str(dataset_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=20,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        erasing=0.0,
        mosaic=1.0,
        close_mosaic=15,
        scale=0.6,
        translate=0.15,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        seed=args.seed,
        workers=4,
        device=resolved_device,
        project=str(Path("runs/detect").resolve()),
        name=args.name,
    )

    run_dir = Path(model.trainer.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained checkpoint not found: {best_pt}")

    eval_model = YOLO(str(best_pt))
    metrics = eval_model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=args.imgsz,
        device=resolved_device,
        plots=True,
        project=str(run_dir),
        name="test",
    )

    names = eval_model.names
    ap_classes = [int(c) for c in metrics.box.ap_class_index]
    class_idx_to_pos = {cid: pos for pos, cid in enumerate(ap_classes)}

    csv_path = run_dir / "test_by_class.csv"
    per_class_rows: list[dict[str, object]] = []
    for pos, cid in enumerate(ap_classes):
        p, r, ap50, ap = metrics.box.class_result(pos)
        row = {
            "class_id": cid,
            "class_name": names.get(cid, str(cid)),
            "images": int(metrics.nt_per_image[cid]) if hasattr(metrics, "nt_per_image") else 0,
            "instances": int(metrics.nt_per_class[cid]) if hasattr(metrics, "nt_per_class") else 0,
            "precision": float(p),
            "recall": float(r),
            "map50": float(ap50),
            "map50_95": float(ap),
        }
        per_class_rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "images", "instances", "precision", "recall", "map50", "map50_95"],
        )
        writer.writeheader()
        writer.writerows(per_class_rows)

    active_speed_ids = tuple(cid for cid in SPEED_AND_STOP_IDS if cid in names)
    speed_summary: dict[int, dict[str, object]] = {}
    for cid in active_speed_ids:
        if cid in class_idx_to_pos:
            pos = class_idx_to_pos[cid]
            p, r, ap50, ap = metrics.box.class_result(pos)
            speed_summary[cid] = {
                "name": names.get(cid, str(cid)),
                "precision": float(p),
                "recall": float(r),
                "map50": float(ap50),
                "map50_95": float(ap),
            }
        else:
            speed_summary[cid] = {
                "name": names.get(cid, str(cid)),
                "precision": None,
                "recall": None,
                "map50": None,
                "map50_95": None,
            }

    overall_summary = {
        "weights": str(best_pt),
        "imgsz": args.imgsz,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "speed_classes": speed_summary,
    }
    metrics_json_path = run_dir / "metrics.json"
    metrics_json_path.write_text(json.dumps(overall_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Test Evaluation Summary ===")
    print(
        f"Overall: P={overall_summary['precision']:.4f}, R={overall_summary['recall']:.4f}, "
        f"mAP50={overall_summary['map50']:.4f}, mAP50-95={overall_summary['map50_95']:.4f}"
    )
    print(f"Speed & STOP classes {active_speed_ids}:")
    for cid in active_speed_ids:
        st = speed_summary[cid]
        if st["precision"] is None:
            print(f"  class {cid} ({st['name']}): no test instances evaluated")
        else:
            print(
                f"  class {cid} ({st['name']}): "
                f"P={st['precision']:.4f}, R={st['recall']:.4f}, "
                f"mAP50={st['map50']:.4f}, mAP50-95={st['map50_95']:.4f}"
            )
    print(f"Saved: {csv_path} and {metrics_json_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare leak-free Vietnam traffic sign dataset and train YOLO11s.")
    parser.add_argument("--src", type=Path, default=Path("vietnamese-traffic-signs/archive"))
    parser.add_argument(
        "--extra-car",
        type=Path,
        default=None,
        help="Optional Roboflow Self-Driving Cars dataset root to merge into 61 classes (drops traffic lights).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Output dataset directory (default: dataset_yolo_v2, or dataset_yolo_v3 with --extra-car).",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Only build dataset and exit.")
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip dataset build if <dst>/dataset.yaml exists; error clearly if missing.",
    )
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--name",
        default=None,
        help="Training run name (default: yolo11s_fixed_v2, or yolo11s_v3 with --extra-car).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.dst is None:
        args.dst = Path("dataset_yolo_v3" if args.extra_car is not None else "dataset_yolo_v2")
    if args.name is None:
        args.name = "yolo11s_v3" if args.extra_car is not None else "yolo11s_fixed_v2"

    if args.prepare_only and args.skip_prepare:
        raise SystemExit("ERROR: --prepare-only and --skip-prepare cannot be used together.")

    if not args.skip_prepare:
        prepare_dataset(args.src, args.dst, seed=args.seed, extra_car=args.extra_car)
    else:
        dataset_yaml = args.dst.resolve() / "dataset.yaml"
        if not dataset_yaml.is_file():
            raise SystemExit(
                f"ERROR: --skip-prepare was set, but {dataset_yaml} does not exist. "
                "Run without --skip-prepare first."
            )

    if args.prepare_only:
        return

    train_and_eval(args)


if __name__ == "__main__":
    main()

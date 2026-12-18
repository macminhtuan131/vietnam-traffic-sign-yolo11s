#!/usr/bin/env python3
"""Evaluate a trained YOLO model on a folder of images with optional UI-chrome cropping."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    print(
        "WARNING: CUDA is unavailable (falling back to CPU). "
        "If NVIDIA NVML Error 804 occurred, reboot Ubuntu to reload the driver.",
        file=sys.stderr,
    )
    return "cpu"


def crop_ui_margins(image_bgr):
    """Crop browser/Street View chrome margins: top 10%, bottom 8%, left 22%."""
    h, w = image_bgr.shape[:2]
    top = int(round(h * 0.10))
    bottom = int(round(h * 0.92))
    left = int(round(w * 0.22))
    return image_bgr[top:bottom, left:w].copy()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run YOLO evaluation on an image folder.")
    parser.add_argument("--weights", default="weights/yolo11s_v3_best.pt")
    parser.add_argument("--source", default="/home/tuanmac/Bộ ảnh nhận diện")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--borderline-conf", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--crop-ui",
        action="store_true",
        help="Crop browser/Street View chrome margins (top 10%%, bottom 8%%, left 22%%) before inference.",
    )
    parser.add_argument(
        "--no-agnostic-nms",
        action="store_true",
        help="Disable class-agnostic NMS (enabled by default to suppress multi-label duplicates).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="Filter out predicted boxes with min(width, height) < min-size pixels (0 disables).",
    )
    parser.add_argument("--name", default="eval_folder")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    source_dir = Path(args.source)
    if not source_dir.is_dir():
        raise SystemExit(f"ERROR: Source directory not found: {source_dir}")

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise SystemExit(f"ERROR: Weights file not found: {weights_path}")

    images = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"ERROR: No image files found in {source_dir}")

    device = resolve_device(args.device)
    model = YOLO(str(weights_path))
    names = model.names

    out_dir = Path("runs/detect") / args.name
    labels_dir = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    predict_conf = min(args.conf, args.borderline_conf)

    header = (
        f"Evaluating {len(images)} image(s) from {source_dir} | weights={weights_path} | "
        f"imgsz={args.imgsz} | conf={args.conf:.2f} | borderline>={args.borderline_conf:.2f} | "
        f"device={device} | crop_ui={args.crop_ui} | agnostic_nms={not args.no_agnostic_nms}"
    )
    if args.min_size > 0:
        header += f" | min_size={args.min_size}"
    print(header)

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"\n[{img_path.name}] FAILED to read image")
            continue

        orig_h, orig_w = img.shape[:2]
        infer_img = crop_ui_margins(img) if args.crop_ui else img
        inf_h, inf_w = infer_img.shape[:2]

        result = model.predict(
            source=infer_img,
            imgsz=args.imgsz,
            conf=predict_conf,
            agnostic_nms=not args.no_agnostic_nms,
            device=device,
            save=False,
            verbose=False,
        )[0]

        infer_ms = float(result.speed.get("inference", 0.0))
        res_desc = (
            f"{orig_w}x{orig_h} -> cropped {inf_w}x{inf_h}"
            if args.crop_ui
            else f"{inf_w}x{inf_h}"
        )

        strong_dets: list[str] = []
        borderline_dets: list[str] = []
        label_lines: list[str] = []

        boxes = result.boxes
        keep_strong: list[bool] = []
        if boxes is not None and len(boxes) > 0:
            confs = boxes.conf.tolist()
            clss = [int(c) for c in boxes.cls.tolist()]
            xyxys = boxes.xyxy.tolist()
            xywhns = boxes.xywhn.tolist()

            for cid, score, (x1, y1, x2, y2), (xc, yc, bw, bh) in zip(clss, confs, xyxys, xywhns):
                pw, ph = int(round(x2 - x1)), int(round(y2 - y1))
                if args.min_size > 0 and min(pw, ph) < args.min_size:
                    keep_strong.append(False)
                    continue

                cname = names.get(cid, str(cid))
                entry = f"c{cid} ({cname}) conf={score:.3f} size={pw}x{ph}px"
                if score >= args.conf:
                    strong_dets.append(entry)
                    keep_strong.append(True)
                    label_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {score:.4f}")
                else:
                    keep_strong.append(False)
                    if score >= args.borderline_conf:
                        borderline_dets.append(entry)

            strong_mask = torch.tensor(keep_strong, dtype=torch.bool, device=boxes.conf.device)
            annotated = result[strong_mask].plot()
        else:
            annotated = infer_img

        out_img_path = out_dir / img_path.name
        cv2.imwrite(str(out_img_path), annotated)
        (labels_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )

        print(f"\n[{img_path.name}] {res_desc} | inference={infer_ms:.1f}ms")
        print(f"  Detections (>= {args.conf:.2f}): {len(strong_dets)}")
        for line in strong_dets:
            print(f"    - {line}")
        if borderline_dets:
            print(f"  Borderline ([{args.borderline_conf:.2f}, {args.conf:.2f})): {len(borderline_dets)}")
            for line in borderline_dets:
                print(f"    ~ {line}")

    print(f"\nSaved annotated images and labels to {out_dir}")


if __name__ == "__main__":
    main()

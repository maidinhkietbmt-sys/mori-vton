#!/usr/bin/env python3
"""Kiểm tra ảnh áo trước khi thử áo (hạng mục 1.9).

- Ảnh `flat-lay` (áo trải phẳng): không được có người, nền phải đồng màu, chỉ một món đồ.
- Ảnh `model` (áo đang mặc): phải có người mặc. Kiểu ảnh này cần bộ tách người của FASHN
  (phi thương mại), nên đường chạy thương mại chỉ nhận `flat-lay`.

Tách món đồ khỏi nền bằng màu viền ảnh (OpenCV), tìm người bằng YOLOX đi kèm FASHN
(Apache-2.0). Không nạp torch hay bộ tách người. Các ngưỡng trong `GarmentLimits`
**chưa hiệu chỉnh trên ảnh MORI** (hạng mục 1.3).

Ví dụ:
    python scripts/check_garment.py --weights-dir %USERPROFILE%/mori-weights --pairs data/pairs.example.csv
    python scripts/check_garment.py --image ao.jpg --photo-type flat-lay

Mã thoát 1 nếu có ảnh bị từ chối.
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:  # nạp như scripts.check_garment (test) hoặc chạy trực tiếp trong scripts/
    from . import check_person
except ImportError:
    import check_person

CheckResult = check_person.CheckResult
PHOTO_TYPES = ("model", "flat-lay")


@dataclass(frozen=True)
class GarmentLimits:
    min_short_side: int = 512        # cạnh ngắn nhỏ hơn: cảnh báo
    analysis_side: int = 512         # phân tích nền ở ảnh thu nhỏ, cạnh dài này
    border_frac: float = 0.03        # bề rộng dải viền dùng để đoán màu nền
    bg_tolerance: float = 32.0       # khoảng cách màu RGB tới màu nền vẫn coi là nền
    border_bg_error: float = 0.60    # dưới mức này phần viền cùng màu nền: nền rối, từ chối
    border_bg_warn: float = 0.90     # dưới mức này: cảnh báo áo chạm mép hoặc nền không đều
    min_item_area: float = 0.01      # mảng nhỏ hơn (so với ảnh) bỏ qua: nhãn, vết bẩn
    second_item_ratio: float = 0.15  # mảng thứ hai lớn từ tỉ lệ này so với mảng lớn nhất: nhiều món
    min_fill: float = 0.08           # món đồ chiếm ít hơn: cảnh báo ảnh nên cắt sát hơn
    person_area: float = 0.10        # khung người lớn từ tỉ lệ này trong ảnh flat-lay: từ chối


def analyze_flat_lay(rgb: np.ndarray, limits: GarmentLimits = GarmentLimits()) -> CheckResult:
    """Phân tích ảnh áo trải phẳng: màu nền, số món đồ, độ lớn món đồ. Không cần mô hình."""
    import cv2

    result = CheckResult(ok=True)
    height, width = rgb.shape[:2]
    scale = min(1.0, limits.analysis_side / max(height, width))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    image = rgb.astype(np.float32)
    h, w = image.shape[:2]

    band = max(2, round(min(h, w) * limits.border_frac))
    border = np.concatenate([
        image[:band].reshape(-1, 3), image[-band:].reshape(-1, 3),
        image[band:-band, :band].reshape(-1, 3), image[band:-band, -band:].reshape(-1, 3),
    ])
    background = np.median(border, axis=0)
    border_bg = float(np.mean(np.linalg.norm(border - background, axis=1) <= limits.bg_tolerance))

    mask = (np.linalg.norm(image - background, axis=2) > limits.bg_tolerance).astype(np.uint8)
    size = max(3, round(min(h, w) * 0.01)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size * 3, size * 3)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total = float(h * w)
    items = sorted((stats[i] for i in range(1, count) if stats[i][cv2.CC_STAT_AREA] >= limits.min_item_area * total),
                   key=lambda s: -s[cv2.CC_STAT_AREA])

    result.metrics.update({
        "background_rgb": [round(float(c)) for c in background],
        "border_background_ratio": round(border_bg, 3),
        "items": len(items),
    })

    if border_bg < limits.border_bg_error:
        result.errors.append(
            f"Nền ảnh áo không đồng màu: chỉ {border_bg:.0%} viền ảnh cùng màu nền. "
            "Chụp áo trên nền trơn một màu."
        )
    elif border_bg < limits.border_bg_warn:
        result.warnings.append(
            f"Áo chạm mép ảnh hoặc nền không đều ({border_bg:.0%} viền ảnh cùng màu nền). "
            "Để chừa khoảng trống quanh áo."
        )

    if not items:
        result.errors.append("Không tách được món đồ khỏi nền. Áo có thể trùng màu nền; chụp trên nền tương phản.")
        return _finish(result)

    main = items[0]
    fill = main[cv2.CC_STAT_AREA] / total
    result.metrics["item_fill"] = round(float(fill), 3)
    if len(items) > 1 and items[1][cv2.CC_STAT_AREA] >= limits.second_item_ratio * main[cv2.CC_STAT_AREA]:
        result.errors.append(f"Ảnh có {len(items)} món đồ tách rời. Mỗi ảnh chỉ chụp một món.")
    if fill < limits.min_fill:
        result.warnings.append(f"Món đồ chỉ chiếm {fill:.0%} ảnh. Cắt ảnh sát hơn để giữ chi tiết.")
    x, y, bw, bh = (int(main[k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    touching = [name for name, hit in (("trái", x <= 0), ("trên", y <= 0), ("phải", x + bw >= w), ("dưới", y + bh >= h)) if hit]
    if len(touching) >= 2:
        result.warnings.append(f"Món đồ chạm mép {', '.join(touching)}: có thể bị cắt mất một phần.")
    return _finish(result)


def evaluate_people(width: int, height: int, boxes: list, photo_type: str, limits: GarmentLimits = GarmentLimits()) -> CheckResult:
    """Đối chiếu số người tìm thấy với loại ảnh áo đã khai."""
    if photo_type not in PHOTO_TYPES:
        raise ValueError(f"garment_photo_type không hợp lệ: {photo_type!r}")
    result = CheckResult(ok=True)
    areas = sorted(((x2 - x1) * (y2 - y1) / float(width * height) for x1, y1, x2, y2 in boxes), reverse=True)
    result.metrics["people"] = len(areas)
    if photo_type == "flat-lay" and areas and areas[0] >= limits.person_area:
        result.errors.append("Ảnh khai là flat-lay nhưng có người mặc áo. Dùng ảnh áo trải phẳng, hoặc khai garment_photo_type=model.")
    if photo_type == "model":
        if not areas:
            result.errors.append("Ảnh khai là model nhưng không thấy người mặc áo.")
        elif len(areas) > 1 and areas[1] >= 0.25 * areas[0]:
            result.warnings.append(f"Ảnh áo có {len(areas)} người; FASHN tự chọn một người và có thể lấy nhầm áo.")
    return _finish(result)


def _finish(result: CheckResult) -> CheckResult:
    result.ok = not result.errors
    return result


def _merge(*parts: CheckResult) -> CheckResult:
    merged = CheckResult(ok=True)
    for part in parts:
        merged.errors += part.errors
        merged.warnings += part.warnings
        merged.metrics.update(part.metrics)
    return _finish(merged)


def check_garment(path: Path, photo_type: str, detector=None, limits: GarmentLimits = GarmentLimits()) -> CheckResult:
    """Kiểm tra một ảnh áo. `detector` là check_person.PersonDetector; None thì bỏ bước tìm người."""
    from PIL import Image

    with Image.open(path) as image:
        rotated = image.getexif().get(0x0112, 1) not in (1, None)
        rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    parts = []
    if detector is not None:
        parts.append(evaluate_people(width, height, detector.boxes(rgb), photo_type, limits))
    elif photo_type not in PHOTO_TYPES:
        raise ValueError(f"garment_photo_type không hợp lệ: {photo_type!r}")
    if photo_type == "flat-lay":
        parts.append(analyze_flat_lay(rgb, limits))
    result = _merge(*parts)
    result.metrics["size"] = [width, height]
    if min(width, height) < limits.min_short_side:
        result.warnings.append(f"Ảnh áo nhỏ ({width}×{height}); nên có cạnh ngắn từ {limits.min_short_side} px.")
    if rotated:
        result.warnings.append("Ảnh áo có cờ xoay EXIF; FASHN đọc ảnh không xoay, hãy lưu lại ảnh đã xoay đúng.")
    if detector is None:
        result.warnings.append("Chưa kiểm tra có người trong ảnh (thiếu --weights-dir).")
    return result


def check_rows(rows: list, weights_dir=None, limits: GarmentLimits = GarmentLimits()) -> dict:
    """Kiểm tra ảnh áo của từng dòng CSV đã đọc (khóa id, garment, garment_photo_type). Trả về {id: CheckResult}."""
    detector = check_person.PersonDetector(weights_dir) if weights_dir else None
    return {
        row["id"]: check_garment(Path(row["garment"]), row.get("garment_photo_type") or "model", detector, limits)
        for row in rows
    }


def print_result(pair_id: str, result: CheckResult) -> None:
    status = "ĐẠT" if result.ok else "TỪ CHỐI"
    m = result.metrics
    detail = ", ".join(f"{k} {m[k]}" for k in ("people", "items", "item_fill") if k in m)
    print(f"{pair_id} (ảnh áo): {status}{f' ({detail})' if detail else ''}")
    for message in result.errors:
        print(f"  ✗ {message}")
    for message in result.warnings:
        print(f"  ! {message}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", help="thư mục trọng số FASHN; thiếu thì không tìm người trong ảnh")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path, help="CSV có cột id, garment, garment_photo_type")
    source.add_argument("--image", type=Path, help="một ảnh áo")
    ap.add_argument("--photo-type", choices=PHOTO_TYPES, help="bắt buộc khi dùng --image")
    ap.add_argument("--json", type=Path, help="ghi báo cáo JSON")
    args = ap.parse_args(argv)

    if args.image:
        if not args.photo_type:
            ap.error("--image cần --photo-type")
        rows = [{"id": args.image.stem, "garment": args.image, "garment_photo_type": args.photo_type}]
    else:
        with args.pairs.open(newline="", encoding="utf-8-sig") as f:
            rows = [{"id": r["id"], "garment": (args.pairs.parent / r["garment"]).resolve(),
                     "garment_photo_type": r.get("garment_photo_type") or "model"} for r in csv.DictReader(f)]

    results = check_rows(rows, args.weights_dir)
    for pair_id, result in results.items():
        print_result(pair_id, result)
    if args.json:
        args.json.write_text(json.dumps({k: asdict(v) for k, v in results.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    rejected = sum(not r.ok for r in results.values())
    print(f"{len(results) - rejected}/{len(results)} ảnh áo đạt.")
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())

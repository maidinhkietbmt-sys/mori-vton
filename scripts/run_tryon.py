#!/usr/bin/env python3
"""Chạy FASHN VTON 1.5 hàng loạt từ file CSV.

CSV cần id, person, garment, category. garment_photo_type mặc định là model.
Đường dẫn ảnh tính từ thư mục chứa file CSV.

Ví dụ:
    python scripts/run_tryon.py --weights-dir ../weights --pairs data/pairs.csv --out outputs/baseline
"""

import argparse
import csv
import inspect
import json
import platform
import sys
import time
from pathlib import Path

if __package__:
    from .pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id
else:
    from pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id


def read_pairs(path: Path) -> list[dict]:
    rows = []
    seen_ids = set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        headers = reader.fieldnames or []
        if missing := PAIR_COLUMNS - set(headers):
            raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("CSV có tên cột trùng")
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"CSV dòng {line}: có nhiều giá trị hơn số cột")
            record_pair_id(row["id"], seen_ids, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = row.get("garment_photo_type") or "model"
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            row["garment_photo_type"] = photo_type
            for key in ("person", "garment"):
                if not row[key] or not row[key].strip():
                    raise ValueError(f"CSV dòng {line}: thiếu đường dẫn {key}")
                image_path = (path.parent / row[key]).resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(f"CSV dòng {line}: không thấy ảnh {image_path}")
                row[key] = image_path
            rows.append(row)
    if not rows:
        raise ValueError("CSV không có cặp ảnh")
    return rows


def check_input_images(rows: list[dict]) -> dict[str, list[str]]:
    from PIL import Image

    dimensions = {}
    warnings = {}
    for row in rows:
        for key in ("person", "garment"):
            path = row[key]
            if path not in dimensions:
                try:
                    with Image.open(path) as image:
                        image.load()
                        dimensions[path] = image.size
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"{row['id']}: không đọc được ảnh {key}: {path} ({exc})") from exc
        if min(dimensions[row["garment"]]) < 512:
            warnings[row["id"]] = ["Cạnh ngắn ảnh áo dưới 512 px."]
    return warnings


def _load_check_garment():
    if __package__:
        from . import check_garment
    else:
        import check_garment
    return check_garment


def write_run_log(out: Path, run: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "run.json"
    logfile.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return logfile


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir")
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--num-timesteps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-segmentation-free", action="store_false", dest="segmentation_free")
    ap.add_argument("--device", default=None, help="cuda hoặc cpu; mặc định để FASHN tự chọn")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N cặp đầu, để thử nhanh trên CPU")
    ap.add_argument("--no-check", action="store_false", dest="check",
                    help="bỏ bước kiểm tra ảnh người và ảnh áo (scripts/check_person.py, scripts/check_garment.py)")
    ap.add_argument("--validate-only", action="store_true", help="kiểm tra CSV và đọc ảnh, không nạp mô hình")
    ap.add_argument("--parser-free", action="store_true", help="chỉ nhận ảnh áo flat-lay, không dùng human parser")
    args = ap.parse_args(argv)
    if not args.validate_only and (not args.weights_dir or args.out is None):
        ap.error("cần --weights-dir và --out khi chạy suy luận")
    if args.validate_only and args.limit is not None:
        ap.error("--validate-only kiểm tra toàn bộ CSV, chỉ dùng --limit khi chạy suy luận")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit phải từ 1 trở lên")
    if args.num_timesteps < 1:
        ap.error("--num-timesteps phải từ 1 trở lên")
    if args.parser_free and not args.segmentation_free:
        ap.error("--parser-free không dùng cùng --no-segmentation-free")

    try:
        rows = read_pairs(args.pairs)[:args.limit]
        if args.parser_free:
            incompatible = [row["id"] for row in rows if row["garment_photo_type"] != "flat-lay"]
            if incompatible:
                raise ValueError("--parser-free yêu cầu garment_photo_type=flat-lay: " + ", ".join(incompatible))
        garment_warnings = check_input_images(rows)
    except (OSError, ValueError, csv.Error) as exc:
        ap.error(str(exc))

    for pair_id, warnings in garment_warnings.items():
        print(f"{pair_id}: {' '.join(warnings)}")
    if args.validate_only:
        print(f"Đã kiểm tra CSV và đọc ảnh cho {len(rows)} cặp.")
        return

    run = {
        "params": {
            "num_timesteps": args.num_timesteps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "segmentation_free": args.segmentation_free,
            "parser_free": args.parser_free,
            "device": args.device,
            "dtype": None,
        },
        "machine": platform.platform(),
        "fashn_version": None,
        "model_load_seconds": None,
        "person_check": args.check,
        "person_check_requires_single": args.check and args.parser_free,
        "results": [],
        "skipped": [],
    }

    # Kiểm tra ảnh người trong vài giây, trước khi nạp mô hình thử áo và chạy hàng chục phút trên CPU.
    checks, garment_checks = {}, {}
    if args.check:
        import check_person

        limits = check_person.Limits(require_single_person=args.parser_free)
        checks = check_person.check_rows(rows, args.weights_dir, limits)
        for row in rows:
            check_person.print_result(row["id"], checks[row["id"]])
        skipped = [{"id": r["id"], "errors": checks[r["id"]].errors} for r in rows if not checks[r["id"]].ok]
        run["skipped"] = skipped
        rows = [r for r in rows if checks[r["id"]].ok]
        if skipped:
            print(f"Bỏ qua {len(skipped)} cặp vì ảnh người không đạt. Dùng --no-check để chạy bất chấp.")
        if not rows:
            write_run_log(args.out, run)
            sys.exit("Không còn cặp nào để chạy.")

        # Kiểm tra ảnh áo (loại ảnh, người trong ảnh, nền, số món đồ) cho các cặp còn lại.
        # Cảnh báo ảnh áo nhỏ đã có ở check_input_images, nên tắt cảnh báo trùng.
        check_garment = _load_check_garment()
        garment_checks = check_garment.check_rows(
            rows, args.weights_dir, check_garment.GarmentLimits(min_short_side=0)
        )
        for row in rows:
            check_garment.print_result(row["id"], garment_checks[row["id"]])
        rejected = [{"id": r["id"], "errors": garment_checks[r["id"]].errors} for r in rows
                    if not garment_checks[r["id"]].ok]
        run["skipped"].extend(rejected)
        rows = [r for r in rows if garment_checks[r["id"]].ok]
        if rejected:
            print(f"Bỏ qua {len(rejected)} cặp vì ảnh áo không đạt. Dùng --no-check để chạy bất chấp.")
        if not rows:
            write_run_log(args.out, run)
            sys.exit("Không còn cặp nào để chạy.")

    # Nhập muộn để kiểm tra ảnh xong trước khi nạp mô hình (vài GB).
    from PIL import Image
    import fashn_vton

    pipeline_options = {}
    if args.parser_free:
        if "allow_human_parser" not in inspect.signature(fashn_vton.TryOnPipeline).parameters:
            ap.error("--parser-free cần bản FASHN từ scripts/setup_env.ps1 -ParserFree")
        pipeline_options["allow_human_parser"] = False
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = fashn_vton.TryOnPipeline(weights_dir=args.weights_dir, device=args.device, **pipeline_options)
    run["model_load_seconds"] = round(time.perf_counter() - t0, 2)
    run["params"].update(device=str(pipeline.device), dtype=str(pipeline.inference_dtype))
    run["fashn_version"] = fashn_vton.__version__

    for row in rows:
        start = time.perf_counter()
        with Image.open(row["person"]) as person, Image.open(row["garment"]) as garment:
            person_rgb = person.convert("RGB")
            garment_rgb = garment.convert("RGB")
        result = pipeline(
            person_image=person_rgb,
            garment_image=garment_rgb,
            category=row["category"],
            garment_photo_type=row["garment_photo_type"],
            num_samples=1,
            num_timesteps=args.num_timesteps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            segmentation_free=args.segmentation_free,
        )
        seconds = time.perf_counter() - start
        out_path = args.out / f"{row['id']}.png"
        result.images[0].save(out_path)
        entry = {"id": row["id"], "category": row["category"], "output": out_path.name, "seconds": round(seconds, 2)}
        entry["garment_photo_type"] = row["garment_photo_type"]
        warnings = garment_warnings.get(row["id"], [])
        if row["id"] in garment_checks:
            warnings = warnings + garment_checks[row["id"]].warnings
        if warnings:
            entry["garment_check_warnings"] = warnings
        if row["id"] in checks:
            entry["person_check_warnings"] = checks[row["id"]].warnings
        run["results"].append(entry)
        print(f"{row['id']}: {seconds:.1f}s -> {out_path}")

    logfile = write_run_log(args.out, run)
    print(f"Xong {len(run['results'])} ảnh. Nhật ký: {logfile}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()

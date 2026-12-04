#!/usr/bin/env python3
"""Chạy FASHN VTON 1.5 hàng loạt từ file CSV.

CSV cần các cột: id, person, garment, category, garment_photo_type.
Đường dẫn ảnh tính từ thư mục chứa file CSV.

Ví dụ:
    python scripts/run_tryon.py --weights-dir ../weights --pairs data/pairs.csv --out outputs/baseline
"""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

CATEGORIES = {"tops", "bottoms", "one-pieces"}
PHOTO_TYPES = {"model", "flat-lay"}


def read_pairs(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    base = path.parent
    for i, row in enumerate(rows, start=2):
        if row["category"] not in CATEGORIES:
            raise ValueError(f"dòng {i}: category không hợp lệ: {row['category']!r}")
        photo_type = row.get("garment_photo_type") or "model"
        if photo_type not in PHOTO_TYPES:
            raise ValueError(f"dòng {i}: garment_photo_type không hợp lệ: {photo_type!r}")
        row["garment_photo_type"] = photo_type
        for key in ("person", "garment"):
            p = (base / row[key]).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"dòng {i}: không thấy ảnh {p}")
            row[key] = p
    return rows


def main() -> None:
    # Console Windows mặc định cp1252, không in được tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--num-timesteps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-segmentation-free", action="store_false", dest="segmentation_free")
    ap.add_argument("--device", default=None, help="cuda hoặc cpu; mặc định để FASHN tự chọn")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N cặp đầu, để thử nhanh trên CPU")
    ap.add_argument("--no-check", action="store_false", dest="check",
                    help="bỏ bước kiểm tra ảnh người (scripts/check_person.py)")
    args = ap.parse_args()

    rows = read_pairs(args.pairs)
    if args.limit is not None:
        rows = rows[: args.limit]

    # Kiểm tra ảnh người trong vài giây, trước khi nạp mô hình thử áo và chạy hàng chục phút trên CPU.
    checks, skipped = {}, []
    if args.check:
        import check_person

        checks = check_person.check_rows(rows, args.weights_dir)
        for row in rows:
            check_person.print_result(row["id"], checks[row["id"]])
        skipped = [{"id": r["id"], "errors": checks[r["id"]].errors} for r in rows if not checks[r["id"]].ok]
        rows = [r for r in rows if checks[r["id"]].ok]
        if skipped:
            print(f"Bỏ qua {len(skipped)} cặp vì ảnh người không đạt. Dùng --no-check để chạy bất chấp.")
        if not rows:
            sys.exit("Không còn cặp nào để chạy.")

    # Nhập muộn để kiểm tra CSV xong trước khi nạp mô hình (vài GB).
    from PIL import Image
    from fashn_vton import TryOnPipeline

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = TryOnPipeline(weights_dir=args.weights_dir, device=args.device)
    load_s = time.perf_counter() - t0

    results = []
    for row in rows:
        start = time.perf_counter()
        result = pipeline(
            person_image=Image.open(row["person"]).convert("RGB"),
            garment_image=Image.open(row["garment"]).convert("RGB"),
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
        if row["id"] in checks:
            entry["person_check_warnings"] = checks[row["id"]].warnings
        results.append(entry)
        print(f"{row['id']}: {seconds:.1f}s -> {out_path}")

    run = {
        "params": {
            "num_timesteps": args.num_timesteps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "segmentation_free": args.segmentation_free,
            "device": str(pipeline.device),
        },
        "machine": platform.platform(),
        "model_load_seconds": round(load_s, 2),
        "person_check": args.check,
        "results": results,
        "skipped": skipped,
    }
    (args.out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong {len(results)} ảnh. Nhật ký: {args.out / 'run.json'}")


if __name__ == "__main__":
    main()

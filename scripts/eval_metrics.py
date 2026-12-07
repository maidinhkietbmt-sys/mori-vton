#!/usr/bin/env python3
"""Đo chỉ số ảnh từ run_tryon.py trên CPU và ghi metrics.json.

Ví dụ:
    python scripts/eval_metrics.py --run-dir outputs/baseline --pairs data/eval/pairs.csv --real-dir data/eval/real --real-by-category

Mọi ảnh được chuyển sang RGB rồi resize bicubic trực tiếp về 576×864
(rộng × cao), không cắt, không đệm, không giữ tỷ lệ gốc. Dùng
--real-by-category để đọc ảnh tham chiếu từ --real-dir/<category>.
TorchMetrics có thể cần tải trọng số Inception và AlexNet ở lần đo đầu.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id
else:
    from pair_manifest import CATEGORIES, PAIR_COLUMNS, PHOTO_TYPES, record_pair_id

WIDTH, HEIGHT = 576, 864
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
KID_SUBSETS = 100
KID_SEED = 42


def read_pairs(path: Path) -> dict:
    pairs = {}
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = PAIR_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            pair_id = record_pair_id(row["id"], seen_ids, line)
            if row["category"] not in CATEGORIES:
                raise ValueError(f"CSV dòng {line}: category không hợp lệ: {row['category']!r}")
            photo_type = row.get("garment_photo_type") or "model"
            if photo_type not in PHOTO_TYPES:
                raise ValueError(f"CSV dòng {line}: garment_photo_type không hợp lệ: {photo_type!r}")
            row["garment_photo_type"] = photo_type
            target = (row.get("target") or "").strip()
            row["target"] = (path.parent / target).resolve() if target else None
            pairs[pair_id] = row
    if not pairs:
        raise ValueError("CSV không có cặp ảnh")
    return pairs


def read_run_outputs(run_dir: Path, pairs: dict) -> dict[str, Path]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if not isinstance(run, dict) or not isinstance(run.get("results"), list):
        raise ValueError(f"{run_dir / 'run.json'} phải có danh sách results")

    outputs = {}
    for result in run["results"]:
        pair_id = result.get("id") if isinstance(result, dict) else None
        if not isinstance(pair_id, str) or pair_id not in pairs:
            raise ValueError(f"id trong run.json không có trong CSV: {pair_id!r}")
        if pair_id in outputs:
            raise ValueError(f"id trùng trong run.json: {pair_id!r}")

        row = pairs[pair_id]
        for key in ("category", "garment_photo_type"):
            if result.get(key, row[key]) != row[key]:
                raise ValueError(f"{key} của {pair_id!r} khác nhau giữa CSV và {run_dir / 'run.json'}")
        generated = run_dir / f"{pair_id}.png"
        if not generated.is_file():
            raise FileNotFoundError(f"Không thấy ảnh sinh: {generated}")
        outputs[pair_id] = generated
    return outputs


def group_key(row: dict) -> tuple[str, str]:
    return row["category"], "paired" if row["target"] is not None else "unpaired"


def group_results(outputs: dict[str, Path], pairs: dict) -> dict:
    groups = {}
    for pair_id, generated in sorted(outputs.items()):
        row = pairs[pair_id]
        target = row["target"]
        if target is not None and not target.is_file():
            raise FileNotFoundError(f"Không thấy ảnh target: {target}")
        groups.setdefault(group_key(row), []).append((generated, target))
    return groups


def read_real_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục ảnh thật: {directory}")
    paths = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"Không thấy ảnh thật trong {directory}")
    return paths


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
        return np.array(resized, dtype=np.uint8)


def kid_subset_size(requested: int, generated_count: int, real_count: int) -> int | None:
    size = min(requested, generated_count, real_count)
    return size if size >= 2 else None


def measure_groups(groups: dict, real_by_category: dict[str, list[Path]], requested_subset_size: int) -> list[dict]:
    try:
        import torch
        from torchmetrics.functional.image import structural_similarity_index_measure
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        if any(len(samples) >= 2 and len(real_by_category[category]) >= 2
               for (category, _), samples in groups.items()):
            import torch_fidelity  # noqa: F401 – kiểm tra phụ thuộc của FID/KID
    except ImportError as exc:
        raise RuntimeError(
            f"Thiếu hoặc không nạp được gói đo chỉ số ({exc}). "
            "Xem requirements-eval.txt để biết các gói cần có."
        ) from exc

    def tensor(path: Path):
        return torch.from_numpy(load_image(path)).permute(2, 0, 1).unsqueeze(0).contiguous()

    results = []
    lpips_model = None
    with torch.inference_mode():
        for (category, mode), samples in sorted(groups.items()):
            real_paths = real_by_category[category]
            subset = kid_subset_size(requested_subset_size, len(samples), len(real_paths))
            fid = kid = None
            result = {
                "category": category,
                "mode": mode,
                "generated_count": len(samples),
                "real_count": len(real_paths),
                "ssim": None,
                "lpips": None,
                "fid": None,
                "kid_mean": None,
                "kid_std": None,
                "kid_subset_size": subset,
                "distribution_note": None,
            }
            if subset is None:
                result["distribution_note"] = "FID/KID cần ít nhất 2 ảnh sinh và 2 ảnh thật."
            else:
                fid = FrechetInceptionDistance(feature=2048).eval().set_dtype(torch.float64)
                kid = KernelInceptionDistance(subsets=KID_SUBSETS, subset_size=subset).eval()
                for real_path in real_paths:
                    real = tensor(real_path)
                    fid.update(real, real=True)
                    kid.update(real, real=True)

            ssim_sum = lpips_sum = 0.0
            for generated_path, target_path in samples:
                generated = tensor(generated_path)
                if fid is not None:
                    fid.update(generated, real=False)
                    kid.update(generated, real=False)
                if target_path is not None:
                    if lpips_model is None:
                        lpips_model = LearnedPerceptualImagePatchSimilarity(
                            net_type="alex", normalize=True,
                        ).eval()
                    target = tensor(target_path)
                    # SSIM trừ các giá trị gần nhau khi tính phương sai. Float32 làm sai điểm trên vùng màu phẳng.
                    ssim_sum += structural_similarity_index_measure(
                        generated.double() / 255, target.double() / 255, data_range=1.0,
                    ).item()
                    lpips_sum += lpips_model(generated.float() / 255, target.float() / 255).item()
                    lpips_model.reset()

            if mode == "paired":
                result["ssim"] = ssim_sum / len(samples)
                result["lpips"] = lpips_sum / len(samples)
            if fid is not None:
                result["fid"] = fid.compute().item()
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(KID_SEED)
                    kid_mean, kid_std = kid.compute()
                result["kid_mean"] = kid_mean.item()
                result["kid_std"] = kid_std.item()
            results.append(result)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run-dir", required=True, type=Path, help="Thư mục chứa run.json")
    parser.add_argument("--pairs", required=True, type=Path, help="CSV cặp ảnh")
    parser.add_argument("--real-dir", required=True, type=Path, help="Thư mục ảnh thật cho FID/KID")
    parser.add_argument("--real-by-category", action="store_true", help="đọc ảnh thật từ thư mục con theo category")
    parser.add_argument("--compare-run-dir", type=Path, help="chỉ đo nếu lượt đối chiếu có cùng tập ID đã sinh ảnh")
    parser.add_argument("--kid-subset-size", type=int, default=100, help="Kích thước tập con tối đa")
    args = parser.parse_args(argv)
    if args.kid_subset_size < 2:
        parser.error("--kid-subset-size phải từ 2 trở lên")

    try:
        pairs = read_pairs(args.pairs)
        outputs = read_run_outputs(args.run_dir, pairs)
        if args.compare_run_dir is not None:
            other = read_run_outputs(args.compare_run_dir, pairs)
            if outputs.keys() != other.keys():
                left = sorted(outputs.keys() - other.keys())
                right = sorted(other.keys() - outputs.keys())
                raise ValueError(
                    "Hai lượt chạy có tập ID khác nhau. "
                    f"Chỉ có ở lượt đang đo: {', '.join(left[:5]) or '—'} ({len(left)} ID). "
                    f"Chỉ có ở lượt đối chiếu: {', '.join(right[:5]) or '—'} ({len(right)} ID)."
                )
        groups = group_results(outputs, pairs)
        categories = sorted({category for category, _ in groups})
        if not categories:
            real_by_category, real_count = {}, 0
        elif args.real_by_category:
            real_by_category = {category: read_real_images(args.real_dir / category) for category in categories}
            real_count = sum(len(paths) for paths in real_by_category.values())
        else:
            shared_paths = read_real_images(args.real_dir)
            real_by_category = dict.fromkeys(categories, shared_paths)
            real_count = len(shared_paths)
            if len(categories) > 1:
                print("FID/KID đang dùng chung ảnh thật cho nhiều category. Dùng --real-by-category để đo riêng.",
                      file=sys.stderr)

        results = measure_groups(groups, real_by_category, args.kid_subset_size) if groups else []
        expected_groups = Counter(group_key(row) for row in pairs.values())
        report = {
            "resize": {
                "width": WIDTH, "height": HEIGHT, "color": "RGB",
                "resample": "bicubic", "preserve_aspect_ratio": False,
                "crop": False, "pad": False,
            },
            "real_dir": str(args.real_dir.resolve()),
            "real_count": real_count,
            "real_layout": "by-category" if args.real_by_category else "shared",
            "real_count_by_category": {category: len(paths) for category, paths in real_by_category.items()},
            "compare_run_dir": str(args.compare_run_dir.resolve()) if args.compare_run_dir else None,
            "coverage": {"expected": len(pairs), "generated": len(outputs), "missing": len(pairs) - len(outputs)},
            "coverage_by_group": [
                {"category": category, "mode": mode, "expected": count,
                 "generated": len(groups.get((category, mode), []))}
                for (category, mode), count in sorted(expected_groups.items())
            ],
            "kid": {"subsets": KID_SUBSETS, "seed": KID_SEED},
            "groups": results,
        }
        output = args.run_dir / "metrics.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Lỗi đánh giá: {exc}\n")

    print(f"{'Category':<14} {'Chế độ':<10} {'Số ảnh':>6} "
          f"{'SSIM':>12} {'LPIPS':>12} {'FID':>12} {'KID mean':>12} {'KID std':>12}")
    for result in results:
        scores = (result.get(key) for key in ("ssim", "lpips", "fid", "kid_mean", "kid_std"))
        cells = [f"{score:12.6g}" if score is not None else f"{'—':>12}" for score in scores]
        print(f"{result['category']:<14} {result['mode']:<10} {result['generated_count']:>6} "
              + " ".join(cells))
    if any(result.get("distribution_note") for result in results):
        print("FID/KID cần ít nhất 2 ảnh sinh trong nhóm và 2 ảnh thật.")
    print(f"Đã ghi {output} ({len(outputs)}/{len(pairs)} cặp có ảnh sinh).")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()

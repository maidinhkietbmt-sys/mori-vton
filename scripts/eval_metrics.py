#!/usr/bin/env python3
"""Đo chỉ số ảnh từ run_tryon.py trên CPU và ghi metrics.json.

Ví dụ:
    python scripts/eval_metrics.py --run-dir outputs/baseline --pairs data/eval/pairs.csv --real-dir data/eval/real

Mọi ảnh được chuyển sang RGB rồi resize bicubic trực tiếp về 576×864
(rộng × cao), không cắt, không đệm, không giữ tỷ lệ gốc. FID và KID
dùng chung tập ảnh tham chiếu (các ảnh ở ngay trong --real-dir).
TorchMetrics có thể cần tải trọng số Inception và AlexNet ở lần đo đầu.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 576, 864
CSV_COLUMNS = {"id", "person", "garment", "category", "garment_photo_type"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
KID_SUBSETS = 100
KID_SEED = 42


def read_pairs(path: Path) -> dict:
    pairs = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = CSV_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV thiếu cột: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            pair_id = row["id"]
            if not pair_id or not pair_id.strip() or pair_id in pairs:
                raise ValueError(f"CSV dòng {line}: id trống hoặc trùng: {pair_id!r}")
            if not row["category"] or not row["category"].strip():
                raise ValueError(f"CSV dòng {line}: category trống")
            target = (row.get("target") or "").strip()
            row["target"] = (path.parent / target).resolve() if target else None
            pairs[pair_id] = row
    return pairs


def group_results(run_dir: Path, pairs: dict) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if not isinstance(run, dict) or not isinstance(run.get("results"), list) or not run["results"]:
        raise ValueError("run.json phải có danh sách results không rỗng")

    groups = {}
    seen = set()
    for result in run["results"]:
        pair_id = result.get("id") if isinstance(result, dict) else None
        if not isinstance(pair_id, str) or pair_id not in pairs:
            raise ValueError(f"id trong run.json không có trong CSV: {pair_id!r}")
        if pair_id in seen:
            raise ValueError(f"id trùng trong run.json: {pair_id!r}")
        seen.add(pair_id)

        row = pairs[pair_id]
        if result.get("category", row["category"]) != row["category"]:
            raise ValueError(f"category của {pair_id!r} khác nhau giữa CSV và run.json")
        generated = run_dir / f"{pair_id}.png"
        target = row["target"]
        if not generated.is_file():
            raise FileNotFoundError(f"Không thấy ảnh sinh: {generated}")
        if target is not None and not target.is_file():
            raise FileNotFoundError(f"Không thấy ảnh target: {target}")

        mode = "paired" if target is not None else "unpaired"
        groups.setdefault((row["category"], mode), []).append((generated, target))
    return groups


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
        return np.array(resized, dtype=np.uint8)


def kid_subset_size(requested: int, generated_count: int, real_count: int) -> int | None:
    size = min(requested, generated_count, real_count)
    return size if size >= 2 else None


def measure_groups(groups: dict, real_paths: list[Path], requested_subset_size: int) -> list[dict]:
    try:
        import torch
        from torchmetrics.functional.image import structural_similarity_index_measure
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        if any(len(samples) >= 2 for samples in groups.values()) and len(real_paths) >= 2:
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
            subset = kid_subset_size(requested_subset_size, len(samples), len(real_paths))
            fid = kid = None
            result = {
                "category": category,
                "mode": mode,
                "generated_count": len(samples),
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
                    pred = generated.float() / 255
                    target = tensor(target_path).float() / 255
                    ssim_sum += structural_similarity_index_measure(
                        pred, target, data_range=1.0,
                    ).item()
                    lpips_sum += lpips_model(pred, target).item()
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
    parser.add_argument("--kid-subset-size", type=int, default=100, help="Kích thước tập con tối đa")
    args = parser.parse_args(argv)
    if args.kid_subset_size < 2:
        parser.error("--kid-subset-size phải từ 2 trở lên")

    try:
        groups = group_results(args.run_dir, read_pairs(args.pairs))
        real_paths = sorted(
            path for path in args.real_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not real_paths:
            raise ValueError(f"Không thấy ảnh thật trong {args.real_dir}")
        results = measure_groups(groups, real_paths, args.kid_subset_size)
        report = {
            "resize": {
                "width": WIDTH, "height": HEIGHT, "color": "RGB",
                "resample": "bicubic", "preserve_aspect_ratio": False,
                "crop": False, "pad": False,
            },
            "real_dir": str(args.real_dir.resolve()),
            "real_count": len(real_paths),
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
    print(f"Đã ghi {output}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()

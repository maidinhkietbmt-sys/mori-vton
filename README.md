# MORI – thử áo ảo với FASHN VTON 1.5

Repo nghiên cứu và prototype cho tính năng thử áo ảo của MORI. Việc phát triển được chia cho nhiều agent chạy song song qua **Parallel AI Console** (https://github.com/maidinhkietbmt-sys/parallelconsole).

## Mục tiêu giai đoạn 1
1. Chạy được FASHN VTON 1.5 trên ảnh mẫu và ảnh của MORI.
2. Có bộ đánh giá baseline lặp lại được (paired và unpaired).
3. Làm rõ rủi ro giấy phép trước khi đưa vào sản phẩm, nhất là bộ tách người (human parser).
4. Chuẩn bị nền cho fine-tune. FASHN chưa phát hành mã huấn luyện.

## Cấu trúc
| Đường dẫn | Nội dung |
| --- | --- |
| `docs/ke-hoach-phat-trien.md` | **Kế hoạch phát triển**: việc đã xong, cần làm, sẽ phát sinh |
| `docs/nghien-cuu.md` | Tóm tắt nghiên cứu: nguồn, đầu vào, giấy phép, dữ liệu |
| `docs/danh-gia.md` | Quy trình đánh giá baseline và fine-tune |
| `docs/giao-viec.md` | Prompt giao việc cho từng agent trong Parallel AI Console |
| `docs/ket-qua-cpu.md` | Kết quả cài đặt và chạy thử 1 ảnh trên CPU |
| `docs/thay-human-parser.md` | Ứng viên thay bộ tách người có giấy phép thương mại |
| `scripts/setup_env.ps1` | Cài môi trường, PyTorch CPU, FASHN và trọng số |
| `scripts/check_person.py` | Kiểm tra ảnh người trước khi thử áo (vài giây trên CPU) |
| `scripts/run_tryon.py` | Chạy thử áo hàng loạt từ file CSV, ghi thời gian chạy. Tự chạy bước kiểm tra ảnh người trước |
| `scripts/eval_metrics.py` | Đo SSIM, LPIPS, FID, KID |
| `data/pairs.example.csv` | Mẫu file cặp ảnh người – áo |
| `data/` | Ảnh của MORI (không commit, xem `.gitignore`) |

## Cài đặt nhanh
Yêu cầu Python 3.12. Script đặt môi trường ảo **ngoài** repo (đường dẫn Windows của repo đã dài) và trọng số ở `%USERPROFILE%\mori-weights`. Tải khoảng 3 GB.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1
$python = Join-Path $env:USERPROFILE '.venvs\mori-vton\Scripts\python.exe'
& $python -m unittest discover -s tests
```

## Kiểm tra ảnh người
`run_tryon.py` kiểm tra mọi ảnh người trước khi nạp mô hình thử áo, và bỏ qua cặp không đạt (ghi vào `skipped` trong `run.json`). Dùng `--no-check` để tắt. Chạy riêng:

```powershell
& $python scripts/check_person.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs.example.csv
```

Dùng YOLOX và DWPose đi kèm FASHN (Apache-2.0), không nạp torch hay bộ tách người.

| Trường hợp | Xử lý |
| --- | --- |
| Không có người | Từ chối. FASHN gốc lặng lẽ lấy cả ảnh làm khung người và vẫn chạy |
| Nhiều người, người thứ hai lớn từ 25% người chính | Từ chối, vì FASHN tự chọn một người và có thể chọn nhầm |
| Người nhỏ trong khung 576×864 (dưới 45%), kể cả do ảnh nằm ngang | Từ chối. Từ 45% đến 65%: cảnh báo |
| Thiếu khớp bắt buộc: vai + hông (`tops`), hông + gối (`bottoms`), vai + hông + gối (`one-pieces`) | Từ chối |
| Thiếu khuỷu tay (`tops`) hoặc cổ chân (`bottoms`, `one-pieces`) | Cảnh báo |
| Không thấy mặt, ảnh cắt mất đầu, nghi chụp sau lưng, người đứng nghiêng, cắt mất chân | Cảnh báo |
| Ảnh nhỏ (cạnh ngắn dưới 512 px), ảnh có cờ xoay EXIF | Cảnh báo |

Chưa xử lý: ảnh mờ, người bị che khuất một phần, chọn người cụ thể trong ảnh nhiều người. Các ngưỡng mới thử trên ảnh mẫu FASHN và ảnh cắt ghép từ nó, **chưa hiệu chỉnh trên ảnh MORI**. Ngưỡng nằm trong `Limits` ở đầu `check_person.py`.

## Phần cứng
Máy phát triển hiện tại **không có GPU NVIDIA** (chỉ Intel UHD, 16 GB RAM). FASHN cần khoảng 8 GB VRAM và mất khoảng 5 giây/ảnh trên H100. Trên CPU, pipeline chạy ở float32 và sẽ chậm hơn rất nhiều. Dùng CPU để thử vài ảnh. Đánh giá baseline đầy đủ nên chạy trên GPU thuê theo giờ.

## Cảnh báo giấy phép (đọc trước khi thương mại hóa)
- FASHN VTON 1.5 (mã và trọng số): Apache-2.0, dùng thương mại được.
- **FASHN Human Parser** dùng giấy phép NVIDIA SegFormer, chỉ cho nghiên cứu và đánh giá. Pipeline **luôn gọi** bộ tách người này, kể cả ở chế độ không mặt nạ (`src/fashn_vton/pipeline.py`, hàm `__call__`: `self.hp_model.predict(...)` cho cả ảnh người và ảnh áo).
- Dress Code và VITON-HD: cấm dùng thương mại.

Chi tiết và nguồn: `docs/nghien-cuu.md`. Đây không phải tư vấn pháp lý.

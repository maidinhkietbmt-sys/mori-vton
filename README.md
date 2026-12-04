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
| `docs/nghien-cuu.md` | Tóm tắt nghiên cứu: nguồn, đầu vào, giấy phép, dữ liệu |
| `docs/danh-gia.md` | Quy trình đánh giá baseline và fine-tune |
| `docs/giao-viec.md` | Prompt giao việc cho từng agent trong Parallel AI Console |
| `scripts/run_tryon.py` | Chạy thử áo hàng loạt từ file CSV, ghi thời gian chạy |
| `data/pairs.example.csv` | Mẫu file cặp ảnh người – áo |
| `data/` | Ảnh của MORI (không commit, xem `.gitignore`) |

## Cài đặt nhanh
Yêu cầu Python 3.10–3.12. Đặt môi trường ảo **ngoài** repo, vì đường dẫn Windows của repo đã dài (giới hạn 260 ký tự).

```powershell
py -3.12 -m venv $env:USERPROFILE\.venvs\mori-vton
& $env:USERPROFILE\.venvs\mori-vton\Scripts\Activate.ps1
pip install "fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5"
python -c "from fashn_vton import TryOnPipeline; print('ok')"
```

Tải trọng số (khoảng 2 GB) bằng `scripts/download_weights.py` trong repo FASHN, vào thư mục `weights/` ngoài repo này.

## Phần cứng
Máy phát triển hiện tại **không có GPU NVIDIA** (chỉ Intel UHD, 16 GB RAM). FASHN cần khoảng 8 GB VRAM và mất khoảng 5 giây/ảnh trên H100. Trên CPU, pipeline chạy ở float32 và sẽ chậm hơn rất nhiều. Dùng CPU để thử vài ảnh. Đánh giá baseline đầy đủ nên chạy trên GPU thuê theo giờ.

## Cảnh báo giấy phép (đọc trước khi thương mại hóa)
- FASHN VTON 1.5 (mã và trọng số): Apache-2.0, dùng thương mại được.
- **FASHN Human Parser** dùng giấy phép NVIDIA SegFormer, chỉ cho nghiên cứu và đánh giá. Pipeline **luôn gọi** bộ tách người này, kể cả ở chế độ không mặt nạ (`src/fashn_vton/pipeline.py`, hàm `__call__`: `self.hp_model.predict(...)` cho cả ảnh người và ảnh áo).
- Dress Code và VITON-HD: cấm dùng thương mại.

Chi tiết và nguồn: `docs/nghien-cuu.md`. Đây không phải tư vấn pháp lý.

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
| `docs/dinh-huong.md` | **Định hướng kỹ thuật** 12/2026 – 01/2027: hướng đi, quyết định cần chốt, lộ trình 3 đợt |
| `docs/ke-hoach-phat-trien.md` | **Kế hoạch phát triển**: việc đã xong, cần làm, sẽ phát sinh |
| `docs/phoi-hop.md`, `AGENTS.md` | Cách Claude và Codex làm việc chung qua Parallel AI Console; quy tắc cho agent |
| `docs/nghien-cuu.md` | Tóm tắt nghiên cứu: nguồn, đầu vào, giấy phép, dữ liệu |
| `docs/danh-gia.md` | Quy trình đánh giá baseline và fine-tune |
| `docs/giao-viec.md` | Prompt giao việc cho từng agent trong Parallel AI Console |
| `docs/ket-qua-cpu.md` | Kết quả cài đặt và chạy thử 1 ảnh trên CPU |
| `docs/thay-human-parser.md` | Ứng viên thay bộ tách người có giấy phép thương mại |
| `scripts/setup_env.ps1` | Cài môi trường, PyTorch CPU, FASHN và trọng số |
| `scripts/check_person.py` | Kiểm tra ảnh người trước khi thử áo (vài giây trên CPU) |
| `scripts/check_garment.py` | Kiểm tra ảnh áo: đúng loại ảnh, có người hay không, nền, số món đồ |
| `scripts/run_tryon.py` | Chạy thử áo hàng loạt từ file CSV, ghi thời gian chạy. Tự kiểm tra ảnh người rồi ảnh áo trước |
| `scripts/eval_metrics.py` | Đo SSIM, LPIPS, FID, KID |
| `data/pairs.example.csv` | Mẫu file cặp ảnh người – áo |
| `data/` | Ảnh của MORI (không commit, xem `.gitignore`) |

## Cài đặt nhanh
Yêu cầu Python 3.12. Mặc định, môi trường ảo nằm ngoài repo và trọng số ở `%USERPROFILE%\mori-weights`. Có thể đổi đường dẫn bằng `-VenvDir` và `-WeightsDir`.

### Chạy `flat-lay` không dùng human parser

Tạo `data/pairs-flat-lay.csv` theo mẫu `data/pairs.example.csv`, dùng ảnh sản phẩm trải phẳng thật và đặt `garment_photo_type` là `flat-lay` cho từng dòng. Đường dẫn ảnh tính từ thư mục chứa CSV.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1 -ParserFree
$python = Join-Path $env:USERPROFILE '.venvs\mori-vton-flat-lay\Scripts\python.exe'
& $python scripts/run_tryon.py --pairs data/pairs-flat-lay.csv --parser-free --validate-only
& $python scripts/run_tryon.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs-flat-lay.csv --parser-free --out outputs/flat-lay --device cpu --limit 1
$env:MORI_TEST_FASHN_PATCH = '1'
& $python -m unittest discover -s tests -p 'test_fashn_patch.py' -v
```

Bản vá dùng commit FASHN `7c0f10af3f91ad4048fe9729c470a13ef905d25a`. Môi trường này chỉ cần trọng số VTON và DWPose. `--parser-free` yêu cầu `flat-lay` và từ chối `--no-segmentation-free`. Khi bật bước kiểm tra ảnh người, chế độ này từ chối ảnh có từ hai người được phát hiện. Dành `--no-check` cho chẩn đoán nội bộ.

### Cài môi trường nghiên cứu

Môi trường sau hỗ trợ ảnh áo đang mặc và thử nghiệm có mặt nạ. Tải khoảng 3 GB.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1
$python = Join-Path $env:USERPROFILE '.venvs\mori-vton\Scripts\python.exe'
& $python -m pip install -r requirements-eval.txt
& $python -m unittest discover -s tests
```

### Kiểm tra đầu vào cho batch

`--validate-only` đọc CSV UTF-8 (có hoặc không có BOM), kiểm tra ID hợp lệ và duy nhất, danh mục, loại ảnh khai báo và khả năng giải mã ảnh. Bước này chạy trước mọi lượt thử áo và cảnh báo ảnh áo có cạnh ngắn dưới 512 px. Việc nhận biết nhiều món, nền rối và phân biệt ảnh trải phẳng với ảnh đang mặc vẫn cần duyệt catalogue. `run.json` ghi phiên bản FASHN, chế độ parser, kiểu dữ liệu suy luận, loại ảnh áo và cảnh báo của từng cặp đã chạy. Khi bước kiểm tra ảnh người từ chối toàn bộ batch, nhật ký vẫn ghi lý do cho từng cặp.

## Kiểm tra ảnh người
`run_tryon.py` kiểm tra mọi ảnh người trước khi nạp mô hình thử áo, và bỏ qua cặp không đạt (ghi vào `skipped` trong `run.json`). Dùng `--no-check` để tắt. Chạy riêng:

```powershell
& $python scripts/check_person.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs.example.csv
```

Dùng YOLOX và DWPose đi kèm FASHN (Apache-2.0), không nạp torch hay bộ tách người.

| Trường hợp | Xử lý |
| --- | --- |
| Không có người | Từ chối. FASHN gốc lặng lẽ lấy cả ảnh làm khung người và vẫn chạy |
| Nhiều người | Với `--parser-free`, từ chối nếu phát hiện từ hai người. Trong môi trường nghiên cứu, từ chối khi người thứ hai có diện tích từ 25% người chính, cảnh báo nếu nhỏ hơn |
| Người nhỏ trong khung 576×864 (dưới 45%), kể cả do ảnh nằm ngang | Từ chối. Từ 45% đến 65%: cảnh báo |
| Thiếu khớp bắt buộc: vai + hông (`tops`), hông + gối (`bottoms`), vai + hông + gối (`one-pieces`) | Từ chối |
| Thiếu khuỷu tay (`tops`) hoặc cổ chân (`bottoms`, `one-pieces`) | Cảnh báo |
| Không thấy mặt, ảnh cắt mất đầu, nghi chụp sau lưng, người đứng nghiêng, cắt mất chân | Cảnh báo |
| Ảnh nhỏ (cạnh ngắn dưới 512 px), ảnh có cờ xoay EXIF | Cảnh báo |

Chưa xử lý: ảnh mờ, người bị che khuất một phần, chọn người cụ thể trong ảnh nhiều người. Các ngưỡng mới thử trên ảnh mẫu FASHN và ảnh cắt ghép từ nó, **chưa hiệu chỉnh trên ảnh MORI**. Ngưỡng nằm trong `Limits` ở đầu `check_person.py`.

YOLOX có thể bỏ sót người. Bước kiểm tra chọn khung lớn nhất trên ảnh nguồn, còn FASHN chọn theo khớp và điểm tin cậy sau khi co ảnh. Yêu cầu ảnh chỉ có một người khi thu ảnh để thử MVP.

## Kiểm tra ảnh áo
`run_tryon.py` chạy bước này sau bước kiểm tra ảnh người, cho các cặp còn lại, và bỏ qua cặp không đạt (ghi vào `skipped`). Chạy riêng:

```powershell
& $python scripts/check_garment.py --weights-dir "$env:USERPROFILE\mori-weights" --pairs data/pairs.example.csv
```

Tách món đồ khỏi nền theo màu viền ảnh (OpenCV) và tìm người bằng YOLOX đi kèm FASHN. Không nạp torch hay bộ tách người.

| Trường hợp | Xử lý |
| --- | --- |
| Ảnh khai `flat-lay` nhưng có người mặc (khung người từ 10% ảnh) | Từ chối |
| Ảnh khai `model` nhưng không thấy người | Từ chối. Hai người trở lên: cảnh báo |
| `flat-lay`: nền không đồng màu (dưới 60% viền ảnh cùng màu nền) | Từ chối. 60–90%: cảnh báo áo chạm mép hoặc nền không đều |
| `flat-lay`: nhiều món đồ tách rời, hoặc không tách được món đồ khỏi nền | Từ chối |
| `flat-lay`: món đồ chiếm dưới 8% ảnh, hoặc chạm từ hai mép | Cảnh báo |

Áo nhiều mảnh rời (bikini, bộ hai món) sẽ bị coi là nhiều món. Ngưỡng nằm trong `GarmentLimits`, **chưa hiệu chỉnh trên ảnh MORI**.

## Phần cứng
Máy phát triển hiện tại **không có GPU NVIDIA** (chỉ Intel UHD, 16 GB RAM). FASHN cần khoảng 8 GB VRAM và mất khoảng 5 giây/ảnh trên H100. Trên CPU, pipeline chạy ở float32 và sẽ chậm hơn rất nhiều. Dùng CPU để thử vài ảnh. Đánh giá baseline đầy đủ nên chạy trên GPU thuê theo giờ.

## Cảnh báo giấy phép (đọc trước khi thương mại hóa)
- FASHN VTON 1.5 (mã và trọng số): Apache-2.0, dùng thương mại được.
- **FASHN Human Parser** kế thừa giấy phép NVIDIA SegFormer dành cho nghiên cứu và đánh giá phi thương mại. Bản FASHN gốc luôn gọi parser cho cả hai ảnh. Bản vá MORI cho phép tách riêng chế độ `flat-lay` không dùng parser. Cần hoàn tất rà soát giấy phép thành phần, quyền sử dụng ảnh và chất lượng trên bộ MORI trước khi triển khai cho khách.
- Dress Code và VITON-HD: cấm dùng thương mại.

Chi tiết và nguồn: `docs/nghien-cuu.md`. Đây không phải tư vấn pháp lý.

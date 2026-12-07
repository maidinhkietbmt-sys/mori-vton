# Định hướng kỹ thuật, 12/2026 – 01/2027

Soạn ngày 07/12/2026, cập nhật 08/12/2026 theo `main`: Claude tổng hợp với bản rà soát độc lập của Codex (ghi chú `review` của task "Rà soát repo và đề xuất định hướng" trong Parallel AI Console). Danh sách hạng mục nằm ở `docs/ke-hoach-phat-trien.md`. Tài liệu này nói **làm theo hướng nào và theo thứ tự nào**.

## Năm định hướng

1. **MVP thương mại chỉ nhận ảnh áo trải phẳng (`flat-lay`) và chạy `segmentation_free=True`.** Đây là cấu hình duy nhất bỏ được bộ tách người phi thương mại mà không phải huấn luyện mô hình mới. Ảnh áo đang mặc (`model`) để sau, khi có bộ tách người hợp lệ (3.2).
2. **Một cấu hình mốc duy nhất:** `flat-lay` + `--parser-free` (`segmentation_free=True`) + 30 bước + seed 42. Các biến thể (bật masking, 50 bước) đo trên cùng cặp ảnh, như mục 1.5 của kế hoạch.
3. **Đo nhỏ và sớm, rồi mới đo lớn.** Chạy GPU ngắn trên ảnh mẫu, rồi 30–50 cặp MORI kèm chấm A/B. Khi đó đã có câu trả lời "có đủ tốt không" trước khi gom đủ 100–300 cặp. FID/KID cần nhiều ảnh, không được chặn quyết định chất lượng.
4. **Chính sách ảnh đi trước GPU thuê.** Ảnh người mẫu, sau này ảnh khách, có khuôn mặt. Phần thu thập, lưu, xóa của 2.6 phải chốt trước lần đầu đưa ảnh MORI lên máy thuê.
5. **Mọi lần chạy phải tái lập được.** `run.json` đã ghi phiên bản FASHN, dtype, thiết bị, chế độ parser; còn thiếu mã băm trọng số, ngưỡng kiểm tra, danh tính bộ ảnh. Đầu vào được kiểm tra trước khi tốn tiền GPU: CSV và id (`--validate-only`), ảnh người, ảnh áo, tất cả đã có.

## Ba quyết định MORI cần chốt

| # | Quyết định | Lựa chọn | Đề xuất |
| --- | --- | --- | --- |
| Q1 | Nguồn ảnh áo cho MVP | (a) Chỉ `flat-lay`: bỏ được bộ tách người, nhưng phải chụp lại hoặc chuẩn hóa catalogue. (b) Thêm ảnh đang mặc: tận dụng ảnh có sẵn, nhưng cần bộ tách người có giấy phép thương mại (3.2) | **(a)**, xét lại sau 1.8 |
| Q2 | Tiêu chí đạt chất lượng | Ngưỡng chấp nhận cho lỗi mặt, tay, logo, áo cũ còn sót; tỉ lệ từ chối nhầm của bước kiểm tra | Chốt checklist lỗi trước 1.6 |
| Q3 | GPU và nơi xử lý ảnh | (a) GPU thuê theo giờ: nhanh, rẻ khi thử, cần điều khoản lưu và xóa ảnh. (b) GPU MORI tự quản: giữ ảnh tại chỗ, tốn phần cứng và công vận hành | **(a)** cho giai đoạn 1, chỉ dùng ảnh có giấy đồng ý |

## Lộ trình ba đợt, mỗi đợt khoảng 2 tuần

### Đợt 1: an toàn đầu vào, bỏ bộ tách người (đang làm)
| Việc | Hạng mục | Ai | Trạng thái |
| --- | --- | --- | --- |
| Đường chạy không cần bộ tách người: bản vá FASHN, `setup_env.ps1 -ParserFree`, `run_tryon.py --parser-free` | 1.7 | Dev | Xong (trên `main`) |
| Kiểm tra CSV và id, đọc thử ảnh: `run_tryon.py --validate-only` | 1.9 phần cơ bản | Dev | Xong (trên `main`) |
| `eval_metrics.py` tách theo `garment_photo_type`, báo độ bao phủ | 0.4 sửa | Dev | Xong (trên `main`) |
| Kiểm tra ảnh áo tự động: loại ảnh, có người, nền, nhiều món; gắn vào `run_tryon.py` | 1.9 | Claude | Xong, chờ ngưỡng thật |
| Manifest đủ: mã băm trọng số, ngưỡng kiểm tra, danh tính bộ ảnh; ghi `run.json` sau mỗi cặp | mới | Codex | Chờ giao |
| Chốt Q1–Q3; bắt đầu 1.1 với 30–50 cặp đầu có giấy đồng ý; gửi luật sư 1.12 | 1.1, 1.12 | MORI | Chờ MORI |

### Đợt 2: số đo đầu tiên
- 1.2 chạy GPU ngắn: ảnh mẫu, kiểm tra bf16, VRAM đỉnh, thời gian và chi phí cho mỗi ảnh.
- 1.5 và 1.6 bản nhỏ: cấu hình mốc trên 30–50 cặp, chấm A/B mù theo checklist Q2.
- 1.3 hiệu chỉnh ngưỡng: chia **bộ hiệu chỉnh** và **bộ đánh giá** theo người mẫu và mã sản phẩm, để không hiệu chỉnh trên chính ảnh dùng để chấm.
- Gom mã vào package `mori_vton` (xem dưới). Ngưỡng chuyển sang file TOML có phiên bản, ghi vào manifest.

### Đợt 3: quyết định đi tiếp
- 1.5 đầy đủ trên 100–300 cặp, có FID/KID khi đủ ảnh.
- 1.8: chốt chỉ hỗ trợ `flat-lay`, hay đầu tư 3.2.
- 2.1 bản đầu: một worker GPU, đo chi phí thật trước khi làm hàng đợi tự co giãn (2.2). Thử giảm số bước (3.7) ngay trên worker này.

### Chưa làm lúc này
Fine-tune (3.1), bộ tách người riêng (3.2), tăng độ phân giải (3.3), tự co giãn GPU (2.2). Tất cả cần số đo của đợt 2–3 trước.

## Cấu trúc mã đích

```
mori_vton/
  io.py          đọc CSV cặp ảnh, kiểm id, ghi manifest
  checks/        person.py, garment.py (chuyển từ scripts/check_*.py)
  pipeline.py    bọc FASHN đã vá, luôn allow_human_parser=False (1.7)
  eval.py        chỉ số (chuyển từ scripts/eval_metrics.py)
scripts/         lệnh mỏng gọi vào mori_vton, giữ nguyên tham số dòng lệnh
tests/           test ngoại tuyến bằng ảnh tổng hợp và mô hình giả;
                 test có trọng số thật tự bỏ qua khi thiếu
```

Chuyển dần từng module khi đụng tới, không làm một lần. Mã sản phẩm chạy FASHN đã vá (`setup_env.ps1 -ParserFree`, `allow_human_parser=False`) và không cài `fashn_human_parser` (`AGENTS.md`).

## Rủi ro giấy phép bổ sung (từ rà soát của Codex)
- Bảng nhãn trong gói `fashn_human_parser` (`labels.py`) đi kèm giấy phép của gói, dẫn về điều khoản NVIDIA. Không chép nguyên module. Nếu cần tương thích nhãn, tự viết lại từ đặc tả công khai và ghi nguồn.
- Trọng số ONNX của YOLOX và DWPose được tải từ `fashn-ai/DWPose`: cần rà điều khoản của đúng bản (revision, SHA-256), tách khỏi giấy phép mã.
- Trọng số Inception (FID/KID) và LPIPS chỉ dùng nội bộ để đo. Không đóng gói vào sản phẩm.

## Cách Claude và Codex làm việc
Xem `docs/phoi-hop.md`. Tóm tắt: MORI chọn việc. Claude viết brief, giao Codex qua `pacctl`, tự làm phần việc không trùng file, duyệt diff, chạy test, commit vào nhánh tính năng. Codex làm theo `AGENTS.md` và kết thúc bằng khối `BÁO CÁO`. MORI merge và push.

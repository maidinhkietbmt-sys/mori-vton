# Quy trình đánh giá baseline và fine-tune

FASHN không công bố chỉ số, nên MORI tự đo. Không có script chuẩn chính thức. Phần dưới đây theo quy ước chung của các bài báo, ví dụ LaDI-VTON (https://arxiv.org/pdf/2305.13501).

## Bộ ảnh kiểm tra MORI (`data/eval/`)
- Ảnh của MORI, có giấy đồng ý của người mẫu. Không trộn Dress Code hay VITON-HD vào bộ dùng cho quyết định sản phẩm.
- Chia theo `category` (`tops`, `bottoms`, `one-pieces`) và theo `garment_photo_type` (`model`, `flat-lay`).
- Ghi trong `data/eval/pairs.csv`, cùng định dạng với `data/pairs.example.csv`, thêm cột `target` cho phần paired.
- Cố định bộ này. Mọi lần so sánh dùng đúng bộ này.

## Hai chế độ
| Chế độ | Cách lập cặp | Chỉ số |
| --- | --- | --- |
| Paired | Người mặc lại đúng chiếc áo đang mặc trong ảnh `target` (ảnh áo chụp riêng) | SSIM, LPIPS, cộng FID/KID |
| Unpaired | Người mặc áo khác, không có ảnh thật | FID, KID |

Đưa mọi ảnh (ảnh sinh và ảnh thật) về cùng 576×864 trước khi đo. Ghi rõ cách resize và cắt ảnh trong báo cáo.

## Đánh giá bằng người
FID/KID không phải lúc nào cũng khớp với mắt người (https://arxiv.org/pdf/2603.13057). Thêm:
- So sánh A/B: người chấm chọn ảnh tốt hơn giữa hai phiên bản, không biết ảnh nào của phiên bản nào.
- Checklist lỗi cho từng ảnh: mặt hoặc tay biến dạng, áo cũ còn sót, sai hoa văn hoặc logo, sai độ dài áo, nền bị đổi.

## Baseline
Chạy FASHN VTON 1.5 với tham số mặc định (`num_timesteps=30`, `guidance_scale=1.5`, `seed=42`, `segmentation_free=True`). Ghi lại:
- Các chỉ số trên, chia theo category.
- Thời gian mỗi ảnh và phần cứng dùng.
- Phiên bản commit của `fashn-vton-1.5` và mã băm của trọng số.

Thêm một lần chạy với `segmentation_free=False` và một lần với `num_timesteps=50` để biết độ nhạy.

## Fine-tune
FASHN chưa phát hành mã huấn luyện. Trước khi fine-tune cần:
1. Viết vòng lặp huấn luyện dựa trên `tryon_mmdit.py` và `utils/sampling.py` của repo FASHN.
2. Dùng dữ liệu MORI có quyền sử dụng. Tách hẳn khỏi bộ đánh giá: cùng một người mẫu hoặc cùng một áo không được nằm ở cả hai bên.
3. So sánh với baseline trên cùng bộ đánh giá, cùng seed, cùng phần cứng.

Chỉ chấp nhận bản fine-tune khi nó tốt hơn baseline ở cả chỉ số và đánh giá bằng người, và không làm hỏng một category nào.

# Quy tắc cho agent (Codex, Claude) làm việc trong repo này

Repo thử áo ảo của MORI, dựa trên FASHN VTON 1.5. Đọc `README.md` và `docs/dinh-huong.md` trước khi làm.

## Phân vai
- **Claude** điều phối: chia việc, viết brief, duyệt diff, chạy test, commit. Giao việc qua Parallel AI Console bằng `pacctl` (xem `docs/phoi-hop.md`).
- **Codex** nhận một task mỗi phiên, theo brief trong console. Brief ghi rõ được sửa file nào.
- **MORI** (người dùng) quyết định hướng đi, duyệt chi phí, push lên GitHub.

## Bắt buộc
1. Chỉ sửa các file brief cho phép. Nhiều agent làm chung một thư mục: file ngoài danh sách có thể đang được agent khác sửa.
2. Không `git commit`, `git push`, đổi nhánh hay `git stash`. Claude commit sau khi duyệt.
3. Không tải gì từ mạng, không cài gói. Cần gói mới thì ghi vào báo cáo.
4. Không dùng hoặc tải Dress Code, VITON-HD. Không đưa mật khẩu, token, khóa API vào mã.
5. Không `import fashn_human_parser` hay dùng `FashnHumanParser` trong mã mới: giấy phép phi thương mại. Đường chạy sản phẩm là FASHN đã vá (`patches/fashn-vton-parser-free.patch`, `setup_env.ps1 -ParserFree`, `run_tryon.py --parser-free`). Mã chỉ cần thành phần nhỏ của FASHN (YOLOX, DWPose) thì nạp theo đường dẫn file như `scripts/check_person.py`, vì `import fashn_vton` bản gốc kéo theo bộ tách người.
6. Test chạy bằng Python của venv, từ gốc repo:
   `& "$env:USERPROFILE\.venvs\mori-vton\Scripts\python.exe" -m unittest discover -s tests`
   Test cần mô hình thật phải tự bỏ qua khi thiếu trọng số (`MORI_WEIGHTS`, mặc định `%USERPROFILE%\mori-weights`).
7. Thông báo, tài liệu, chú thích hướng tới người dùng viết bằng tiếng Việt. Tên hàm, biến bằng tiếng Anh.

## Báo cáo khi xong
Kết thúc phiên bằng đúng khối sau, để Claude đọc được bằng `pacctl wait --until "KẾT THÚC BÁO CÁO"`:

```
BÁO CÁO
- Đã làm: ...
- File đã sửa: ...
- Đã kiểm tra: lệnh đã chạy và kết quả (số test đạt/bỏ qua/lỗi)
- Chưa xong / rủi ro: ...
- Cần MORI quyết định: ...
KẾT THÚC BÁO CÁO
```

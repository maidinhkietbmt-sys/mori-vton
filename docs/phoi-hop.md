# Claude và Codex làm việc chung qua Parallel AI Console

Claude (trong ứng dụng Claude) điều phối. Codex chạy trong Parallel AI Console, đăng nhập bằng tài khoản ChatGPT, không dùng khóa API trả phí. Hai bên trao đổi qua console, nên bạn xem được mọi phiên, mọi tin nhắn và ghi chú trên giao diện web.

## Vòng làm việc

```
MORI chọn hạng mục ─► Claude viết brief ─► pacctl start ─► Codex làm trong console
        ▲                                                        │
        │                                     pacctl wait ◄──────┘ (đọc BÁO CÁO)
        │                                          │
   MORI push ◄── Claude commit ◄── test đạt ◄── Claude duyệt diff ─► pacctl send (yêu cầu sửa)
```

1. **Chọn việc**: lấy hạng mục từ `docs/ke-hoach-phat-trien.md`. Việc cần quyết định (chi phí, pháp lý, hướng sản phẩm) do MORI chốt.
2. **Brief**: Claude viết brief gồm mục tiêu, file được sửa, tiêu chí xong, cách kiểm tra. Quy tắc chung nằm trong `AGENTS.md`, Codex tự đọc.
3. **Giao**: `pacctl start` tạo task và phiên Codex. Brief được lưu thành ghi chú `brief` của task.
4. **Theo dõi**: `pacctl wait` chờ đến khi Codex in khối `BÁO CÁO` hoặc im lặng. Bạn cũng xem trực tiếp trên console.
5. **Duyệt**: Claude đọc diff, chạy test. Cần sửa thì `pacctl send`; tin nhắn được lưu thành ghi chú `handoff`. Nhận xét lưu bằng `pacctl note --kind review`.
6. **Chốt**: Claude commit vào nhánh tính năng. MORI quyết định merge và push.

Hai agent làm chung một thư mục nên **không bao giờ cùng sửa một file**. Brief luôn ghi danh sách file. Worktree riêng cho mỗi phiên chưa dùng được vì đường dẫn repo hiện quá dài (hạng mục 1.11).

## Lệnh `pacctl`

Chạy trong thư mục `parallelconsole`, khi máy chủ console đang chạy (`npm start`):

```powershell
node bin/pacctl.js state
node bin/pacctl.js start --title "Bỏ bộ tách người" --brief brief.md --workspace <repo> --connection "Codex agent"
node bin/pacctl.js wait <phiên> --until "KẾT THÚC BÁO CÁO" --quiet 600 --timeout 3600
node bin/pacctl.js screen <phiên> --lines 80
node bin/pacctl.js send <phiên> --text "Test X còn lỗi, sửa giúp"
node bin/pacctl.js note <phiên> --kind review --title "Duyệt lần 1" --file review.md
node bin/pacctl.js notes <task>
node bin/pacctl.js stop <phiên>
```

`<phiên>` và `<task>` nhận vài ký tự đầu của id. `pacctl` đọc mã truy cập của console từ `~/.parallel-ai-console/access-token`, giống lệnh `pac`.

## Chế độ chạy Codex
| Chế độ | Dùng khi |
| --- | --- |
| `read-only` | Rà soát, nghiên cứu: Codex chỉ đọc |
| `workspace-write` | Lập trình không cần người duyệt: chỉ ghi trong thư mục repo, không có mạng, không hỏi |
| `on-request` | Việc cần mạng hoặc cài gói: Codex hỏi trước mỗi lệnh ngoài sandbox, bạn duyệt trên console |

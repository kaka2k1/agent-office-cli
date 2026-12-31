# Có gì mới trong Agent Office

Bản mới nhất ở trên. Viết trong `orchestrator/cli_whatsnew.py`, tệp này được tạo tự động.

# CLI

## 0.2.8 (trên máy chủ phân phối: 1.3.3)

**Có gì mới**
- Tạo ảnh bằng AI, miễn phí, ngay trong CLI. Ảnh 512x512, lưu thành tệp JPG trong thư mục đang làm việc.
- Lệnh `/whatsnew` cho biết phiên bản đang chạy có gì mới và cách dùng.

**Cách dùng**
- Vẽ ảnh trong phiên CLI: `/image con mèo ngồi bên cửa sổ, trời mưa, tranh màu nước`
- Sửa ảnh vừa vẽ: `/image sửa đổi mèo thành chó`. Ảnh được vẽ lại từ đầu theo mô tả mới, nên các chi tiết khác cũng có thể đổi.
- Vẽ ảnh từ terminal, tự đặt tên tệp: `agent_office_cli image "bãi biển lúc hoàng hôn" --out bien.jpg`
- Cần đăng nhập trước bằng `agent_office_cli login`. Mỗi tài khoản 200 ảnh mỗi ngày.
- Chưa viết được chữ trong ảnh. Khi máy chủ đang dựng video, phần tạo ảnh tạm nghỉ rồi tự mở lại.
- Xem ghi chú: `/whatsnew`, xem mọi phiên bản: `/whatsnew all`

## 0.2.7 (trên máy chủ phân phối: 1.3.2)

**Có gì mới**
- Điều khiển trình duyệt: model nhìn được ảnh chụp trang, đợi trang tải xong và làm nhiều thao tác trong một lượt.
- Bản cài bằng npm cập nhật đúng khi chạy `update`.
- Windows: không còn dừng đột ngột khi in tiếng Việt ra tệp; tệp được ghi giữ nguyên kiểu xuống dòng.

**Cách dùng**
- Bật điều khiển trình duyệt: `/computer on`, rồi giao việc như bình thường.
- Cập nhật: `agent_office_cli update`
- Đã cài bản 0.2.5 trở về trước bằng npm: gỡ bằng `npm uninstall -g @kaka2k1/agent-office-cli`, rồi cài lại theo README.

# Trang chat

## 31/12/2026

**Có gì mới**
- Tạo ảnh bằng AI ngay trong trang chat, miễn phí, 200 ảnh mỗi người mỗi ngày.

**Cách dùng**
- Nhắn thẳng, ví dụ "vẽ con mèo ngồi trên mái ngói", hoặc bấm nút "Tạo ảnh" rồi tả ảnh.
- Sửa ảnh vừa vẽ: nhắn tiếp, ví dụ "đổi mèo thành chó corgi". Ảnh được vẽ lại từ đầu theo mô tả mới, nên các chi tiết khác cũng có thể đổi.
- Bấm "Tải về" dưới ảnh để lưu.

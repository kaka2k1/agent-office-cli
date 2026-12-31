# Có gì mới trong Agent Office

Bản mới nhất ở trên. Viết trong `orchestrator/cli_whatsnew.py`, tệp này được tạo tự động.

# CLI

## 0.2.10 (trên máy chủ phân phối: 1.3.5)

**Có gì mới**
- Vẽ sơ đồ kiến trúc mô hình học máy ra PNG và SVG, chạy trên máy bạn, không cần mạng.
- Có sẵn hơn 40 kiến trúc: YOLO v1 tới v12, ResNet, VGG, U-Net, Transformer, BERT, GPT-2, LLaMA, Qwen3, ViT, Whisper, Mamba, Stable Diffusion…
- Vẽ được từ mô hình của bạn: ONNX, `config.json` của Hugging Face, YAML của YOLO, JSON của Keras, kết quả `print(model)` của PyTorch.
- Agent hoặc IDE khác dùng được qua MCP: công cụ `draw_architecture`.

**Cách dùng**
- Từ terminal: `agent_office_cli draw yolo11m`, xem danh sách: `agent_office_cli draw --list`
- Từ tệp của bạn: `agent_office_cli draw --file model.onnx --out so-do.png`. Tệp chỉ được đọc, không chạy; tệp trọng số `.pt`, `.pth`, `.pkl` bị từ chối vì có thể chứa mã.
- Trong phiên CLI: `/draw resnet50`, hoặc nhờ trợ lý, ví dụ "vẽ kiến trúc mô hình trong model.py". Trường hợp này trợ lý đọc mã rồi tự dựng sơ đồ, nên hãy đối chiếu lại.
- Cho agent khác: thêm máy chủ MCP `agent_office_cli mcp-serve --tools draw_architecture`.

## 0.2.9 (trên máy chủ phân phối: 1.3.4)

**Có gì mới**
- Windows thuần (không cần WSL2) chạy được lệnh và test bằng PowerShell. Mỗi lệnh đều hỏi bạn trước khi chạy.
- Lệnh cần xác nhận (cài gói, `git commit`…) giờ hỏi ngay trong terminal, trước đây bị từ chối luôn. Áp dụng cho cả Linux.
- Kết nối tới máy chủ dùng được khóa hậu lượng tử (X25519MLKEM768); lệnh `doctor` đo và cho biết máy bạn có đang dùng không.
- `/image sửa …` khi phiên chưa có ảnh nào thì báo rõ, không còn hiểu nhầm.

**Cách dùng**
- Khi trợ lý muốn chạy lệnh, CLI hiện nguyên văn lệnh đó: đọc kỹ, gõ `c` rồi Enter để cho phép; chỉ bấm Enter là từ chối.
- Cùng một lệnh được duyệt rồi thì không hỏi lại trong lượt đó. Các lệnh chỉ xem như `dir`, `type a.txt` trong dự án không hỏi.
- Windows thuần không có hộp cát: lệnh bạn duyệt chạy với toàn bộ quyền của bạn. Dự án lạ thì hãy dùng WSL2.
- Kiểm tra khóa hậu lượng tử: `agent_office_cli doctor`, dòng `Post-quantum key exchange`. Nếu là `NO`, cài lại bằng `uv tool install --managed-python --python 3.12 --force …` theo README.
- Chạy tự động (`--json`, không có terminal) trên Windows thuần: lệnh vẫn bị từ chối, vì không có người duyệt.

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

## 31/12/2026 (vẽ kiến trúc mô hình)

**Có gì mới**
- Vẽ sơ đồ kiến trúc mô hình học máy ngay trong đoạn chat, có tên khối, kích thước và mũi tên nối.
- Có sẵn hơn 40 kiến trúc: YOLO, ResNet, U-Net, Transformer, BERT, GPT-2, LLaMA, Qwen3, ViT, Whisper, Stable Diffusion…
- Vẽ được từ mô hình của bạn: tệp ONNX, `config.json`, YAML của YOLO, JSON của Keras, kết quả `print(model)`.

**Cách dùng**
- Nhắn, ví dụ "vẽ kiến trúc YOLO11m" hoặc "vẽ kiến trúc transformer".
- Mô hình của bạn: đính kèm tệp rồi nhắn "vẽ kiến trúc mô hình này", hoặc dán thẳng kết quả `print(model)`.
- Sửa sơ đồ vừa vẽ: nhắn tiếp, ví dụ "thêm một lớp dropout trước head".
- Bấm vào hình để phóng to, bấm "Tải về" để lưu PNG. Sơ đồ nào do AI tự dựng thì dưới hình có ghi rõ, hãy đối chiếu trước khi dùng.

## 31/12/2026 (tải về và ghi nhớ)

**Có gì mới**
- Tải một câu trả lời về máy: Word, Excel hoặc PDF.
- Trợ lý nhớ tên, công việc, cách bạn muốn được trả lời và những điều bạn nhờ nhớ, dùng cho mọi đoạn chat của riêng bạn.

**Cách dùng**
- Bấm mũi tên xuống dưới câu trả lời, chọn loại tệp. Excel chỉ có khi câu trả lời có bảng. Với PDF, trình duyệt mở cửa sổ in: chọn "Lưu dưới dạng PDF".
- Bấm tên bạn ở góc trang, chọn "Ghi nhớ về bạn" để ghi, xem hoặc xóa.
- Hoặc nhắn thẳng, ví dụ "hãy nhớ tôi bị dị ứng tôm". Mật khẩu, mã PIN và số thẻ không được lưu.

## 31/12/2026 (nút dưới tin nhắn)

**Có gì mới**
- Sửa lại câu đã hỏi mà không phải mở đoạn chat mới.
- Tạo lại câu trả lời cuối khi chưa vừa ý.
- Đánh giá câu trả lời tốt hay chưa tốt.

**Cách dùng**
- Rê chuột vào câu bạn đã hỏi, bấm hình bút chì, sửa rồi bấm "Gửi lại". Câu mới thay câu cũ, các tin nhắn phía sau bị xóa; tệp đã đính kèm vẫn giữ.
- Bấm mũi tên xoay tròn dưới câu trả lời cuối để máy trả lời lại câu đó.
- Bấm ngón tay lên hoặc xuống dưới câu trả lời; nếu chưa tốt, chọn thêm lý do như "Sai thông tin".

## 31/12/2026

**Có gì mới**
- Tạo ảnh bằng AI ngay trong trang chat, miễn phí, 200 ảnh mỗi người mỗi ngày.

**Cách dùng**
- Nhắn thẳng, ví dụ "vẽ con mèo ngồi trên mái ngói", hoặc bấm nút "Tạo ảnh" rồi tả ảnh.
- Sửa ảnh vừa vẽ: nhắn tiếp, ví dụ "đổi mèo thành chó corgi". Ảnh được vẽ lại từ đầu theo mô tả mới, nên các chi tiết khác cũng có thể đổi.
- Bấm "Tải về" dưới ảnh để lưu.

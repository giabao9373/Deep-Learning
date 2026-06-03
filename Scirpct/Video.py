import cv2
import os
import torch
from ultralytics import YOLO

# --- 1. CẤU HÌNH ĐƯỜNG DẪN (Sửa cho đúng thực tế trên Mac của bạn) ---
BASE_DIR = "/Users/diepbao/Deep Learning"
# Đường dẫn đến file model bạn vừa nén hoặc nằm trong thư mục runs
model_path = os.path.join(BASE_DIR, "my_model/my_model.pt") 
# Nếu file trên chưa có, dùng tạm bản gốc để test: model_path = "yolo11s.pt"

video_input_path = os.path.join(BASE_DIR, "Medical PPE/test.mp4")
video_output_path = os.path.join(BASE_DIR, "output_detected.mp4")

# --- 2. KIỂM TRA THIẾT BỊ (MPS cho Mac M2 Pro) ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Đang sử dụng thiết bị: {device.upper()}")

# --- 3. KHỞI TẠO ---
# Load model
if os.path.exists(model_path):
    model = YOLO(model_path)
else:
    print(f"Không tìm thấy model tại {model_path}, đang tải yolo11s.pt mặc định...")
    model = YOLO("yolo11s.pt")

# Mở video
cap = cv2.VideoCapture(video_input_path)
if not cap.isOpened():
    print(f"Không thể mở video tại: {video_input_path}")
    exit()

# Lấy thông số video
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Khởi tạo đối tượng ghi video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_output_path, fourcc, fps, (frame_width, frame_height))

print("Đang xử lý video... Nhấn 'q' tại cửa sổ hiển thị để dừng.")

# --- 4. VÒNG LẶP XỬ LÝ ---
while cap.isOpened():
    success, frame = cap.read()
    if success:
        # Chạy AI inference (sử dụng device="mps")
        results = model(frame, conf=0.5, device=device)

        # Vẽ kết quả lên frame
        annotated_frame = results[0].plot()

        # Ghi vào file output
        out.write(annotated_frame)

        # HIỂN THỊ TRỰC TIẾP (Vì bạn đang chạy trên Mac, có màn hình)
        cv2.imshow("YOLOv11 PPE Detection - MacBook M2 Pro", annotated_frame)
        
        # Nhấn 'q' để thoát giữa chừng
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

# --- 5. GIẢI PHÓNG TÀI NGUYÊN ---
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✨ Hoàn thành! Video kết quả lưu tại: {video_output_path}")
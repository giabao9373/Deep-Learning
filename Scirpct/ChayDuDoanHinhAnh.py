from ultralytics import YOLO
import os

# 1. Khởi tạo mô hình từ đường dẫn weights
# Bạn nên dùng đường dẫn tuyệt đối để tránh lỗi FileNotFoundError
model_path = '/Users/diepbao/Deep Learning/runs/detect/train/weights/best.pt'
model = YOLO(model_path)

# 2. Đường dẫn thư mục ảnh trên máy Mac của bạn
# Thay đổi đường dẫn này cho khớp với vị trí thực tế trên MacBook của bạn
source_path = '/Users/diepbao/Deep Learning/Main_ver2/valid/images'

# 3. Chạy dự đoán
results = model.predict(
    source=source_path,
    save=True,        # Lưu kết quả ảnh đã vẽ box
    device='mps',     # Sử dụng GPU Apple Silicon (M2 Pro) 
    conf=0.25         # Ngưỡng tin cậy (Confidence threshold)
)

print(f"Kết quả đã được lưu tại thư mục: {results[0].save_dir}")
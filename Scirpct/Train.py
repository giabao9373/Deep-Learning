from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11s.pt")

    model.train(
        data="/Users/diepbao/Deep Learning/Main_ver2/data.yaml",
        epochs=60, 
        imgsz=640,
        device="mps",       
        batch=16,           
        workers=4,          
        cache=True,       
        exist_ok=True,      
        amp=True,       # Đổi thành True để kích hoạt Mixed Precision
        half=True       # Bật Half Precision (Float16) giúp chip M2 Pro xử lý NMS cực nhanh
    )
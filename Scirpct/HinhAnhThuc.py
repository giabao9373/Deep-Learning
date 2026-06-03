import cv2
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Tải mô hình đã train của bạn
    model = YOLO("runs/detect/train/weights/best.pt") 

    # 2. Khởi động Webcam
    cap = cv2.VideoCapture(0)
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Khởi tạo vị trí ban đầu của tâm ngắm Camera (ở giữa màn hình)
    cam_x = frame_width // 2
    cam_y = frame_height // 2
    
    # Hệ số mượt LERP cho camera (Alpha): Càng nhỏ càng mượt, càng lớn càng bám sát nhanh
    alpha_cam = 0.15 

    print("Hệ thống bắt đầu... Bấm 'q' để THOÁT.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Dự đoán vật thể (Đặt conf=0.4 để lọc bớt các hộp nhiễu có độ chính xác thấp)
        results = model(frame, stream=True, conf=0.4)
        
        target_x = cam_x
        target_y = cam_y
        
        display_text = ""
        box_coords = None

        for r in results:
            boxes = r.boxes
            class_names = r.names
            
            if len(boxes) > 0:
                # Lấy vật thể có độ tự tin cao nhất (YOLO tự động sắp xếp boxes[0] là cao nhất)
                box = boxes[0]
                
                # Trích xuất tọa độ hộp
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                box_coords = (int(x1), int(y1), int(x2), int(y2))
                
                # Xác định TÂM của vật thể để Camera đuổi theo
                target_x = int((x1 + x2) / 2)
                target_y = int((y1 + y2) / 2)
                
                # Trích xuất Tên và số % chính xác
                conf_score = float(box.conf[0]) * 100
                class_id = int(box.cls[0])
                class_name = class_names[class_id]
                
                # Định dạng chuỗi hiển thị
                display_text = f"{class_name}: {conf_score:.1f}%"

        # 3. THUẬT TOÁN LERP: Lia tâm ngắm camera mượt mà về phía vật thể mục tiêu
        cam_x = int(cam_x + alpha_cam * (target_x - cam_x))
        cam_y = int(cam_y + alpha_cam * (target_y - cam_y))

        # 4. HIỂN THỊ ĐỒ HỌA
        # Nếu phát hiện thấy vật thể, vẽ hộp vuông và điền Tên + % chính xác của nó
        if box_coords is not None:
            bx1, by1, bx2, by2 = box_coords
            # Vẽ hộp bám theo vật thể (Màu đỏ)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            # Viết Tên + % độ chính xác lên đầu hộp
            cv2.putText(frame, display_text, (bx1, by1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Mô phỏng Khung ngắm Tròn của Ống kính camera (Màu xanh lá - di chuyển mượt mà)
        cv2.circle(frame, (cam_x, cam_y), 40, (0, 255, 0), 2)
        cv2.line(frame, (cam_x - 50, cam_y), (cam_x + 50, cam_y), (0, 255, 0), 1)
        cv2.line(frame, (cam_x, cam_y - 50), (cam_x, cam_y + 50), (0, 255, 0), 1)
        
        # Hiện tọa độ hiện tại của camera lên góc màn hình
        cv2.putText(frame, f"Cam Center: ({cam_x}, {cam_y})", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Xuất màn hình Live
        cv2.imshow("Mượt mà & Chính xác cao kết hợp", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
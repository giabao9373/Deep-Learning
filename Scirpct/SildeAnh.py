import cv2
import glob
import os

predict_dir = r"/Users/diepbao/Deep Learning/runs/detect/predict"
image_list = glob.glob(os.path.join(predict_dir, "*.jpg"))[:10]

for image_path in image_list:
    img = cv2.imread(image_path)
    if img is not None:
        cv2.imshow("Ket qua YOLO", img)
        # Nhấn phím bất kỳ để xem ảnh tiếp theo, nhấn 'q' để thoát
        if cv2.waitKey(0) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
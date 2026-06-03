import os
import shutil
import zipfile

# --- 1. Cấu hình đường dẫn ---
# Sử dụng đường dẫn thực tế trên máy Mac của bạn
base_dir = "/Users/diepbao/Deep Learning"
# Tìm thư mục train mới nhất (ví dụ 'train', 'train2', 'train-3'...)
# Ở đây mình để mặc định là 'train', bạn hãy sửa lại cho đúng thư mục bạn vừa chạy xong
train_dir = os.path.join(base_dir, "runs/detect/train") 
best_pt = os.path.join(train_dir, "weights/best.pt")

my_model_dir = os.path.join(base_dir, "my_model")
zip_file_path = os.path.join(base_dir, "my_model.zip")

# --- 2. Tạo thư mục "my_model" (Thay cho !rm và !mkdir) ---
if os.path.exists(my_model_dir):
    shutil.rmtree(my_model_dir)  # Xóa nếu đã tồn tại
os.makedirs(my_model_dir)
print(f"Đã tạo thư mục: {my_model_dir}")

# --- 3. Copy file trọng số và kết quả (Thay cho !cp) ---
if os.path.exists(best_pt):
    # Copy file best.pt và đổi tên thành my_model.pt
    shutil.copy(best_pt, os.path.join(my_model_dir, "my_model.pt"))
    # Copy toàn bộ thư mục train vào trong my_model
    shutil.copytree(train_dir, os.path.join(my_model_dir, "train_results"), dirs_exist_ok=True)
    print("Đã copy file trọng số và thư mục kết quả.")
else:
    print(f"Không tìm thấy file: {best_pt}. Vui lòng kiểm tra lại đường dẫn!")

# --- 4. Nén thành file .zip (Thay cho !zip) ---
def zip_folder(folder_path, output_path):
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_full_path = os.path.join(root, file)
                # Tạo đường dẫn tương đối để file zip không bị lồng quá nhiều thư mục con
                arcname = os.path.relpath(file_full_path, folder_path)
                zipf.write(file_full_path, arcname)

if os.path.exists(my_model_dir):
    zip_folder(my_model_dir, zip_file_path)
    print(f"Đã nén thành công: {zip_file_path}")
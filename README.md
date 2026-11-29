# Phân loại bệnh lá cây bằng CNN

Dự án Python triển khai quy trình trong báo cáo: chuẩn hóa ảnh 224×224 RGB, chia train/validation/test theo tỷ lệ 70/15/15 với seed 42, tăng cường dữ liệu, cân bằng lớp, huấn luyện CNN/VGG16/ResNet50/MobileNetV2, đánh giá, dự đoán và trực quan hóa Grad-CAM.

> Kết quả accuracy/F1 được nhắc trong báo cáo là số liệu của báo cáo, không phải kết quả đã chạy bởi mã nguồn này. Cần tải đúng bộ dữ liệu, huấn luyện và đánh giá độc lập để xác nhận.

## 1. Yêu cầu

- Python 3.12
- TensorFlow 2.21 (đã kiểm tra wheel tương thích Python 3.12)
- Bộ ảnh PlantVillage (không kèm theo repository)

## 2. Cài đặt

```bash
python3.12 -m venv .venv312
# Linux/macOS:
source .venv312/bin/activate
# Windows PowerShell:
# .venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Chuẩn bị dữ liệu

Đặt ảnh vào thư mục theo lớp, mỗi lớp là một thư mục con trực tiếp. Phạm vi đúng theo báo cáo gồm 10 lớp:

```text
data/PlantVillage/
├── Pepper_bell___Bacterial_spot/
├── Pepper_bell___healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Potato___healthy/
├── Tomato___Bacterial_spot/
├── Tomato___Early_blight/
├── Tomato___Late_blight/
├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/
└── Tomato___healthy/
```

Dataset không được commit vào repository. Dự án yêu cầu 10 thư mục lớp như báo cáo; dùng `--expected-classes 0` để bỏ qua kiểm tra số lớp. Mỗi lớp cần ít nhất 3 ảnh. Ảnh JPG/JPEG/PNG/BMP/GIF được nhận diện.

Có thể tải đúng 10 lớp từ [PlantVillage trên Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage) (bản màu, khoảng 2 GB cho cả bộ đầy đủ). Nguồn gắn giấy phép CC BY-SA 3.0; cần giữ attribution và tuân theo điều khoản giấy phép khi chia sẻ dữ liệu/phái sinh. Bản GitHub gốc có cấu trúc `raw/color/<class>`:

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/spMohanty/PlantVillage-Dataset.git data/plantvillage-source
git -C data/plantvillage-source sparse-checkout set \
  raw/color/Pepper,_bell___Bacterial_spot \
  raw/color/Pepper,_bell___healthy \
  raw/color/Potato___Early_blight \
  raw/color/Potato___Late_blight \
  raw/color/Potato___healthy \
  raw/color/Tomato___Bacterial_spot \
  raw/color/Tomato___Early_blight \
  raw/color/Tomato___Late_blight \
  raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus \
  raw/color/Tomato___healthy
```

Sparse checkout chỉ tạo đúng 10 thư mục cần thiết dưới `data/plantvillage-source/raw/color/`. Có thể train trực tiếp từ đó; không dùng toàn bộ `raw/color` của bản clone đầy đủ vì nó có 38 lớp.

Với checkout sparse ở trên, có thể huấn luyện trực tiếp từ thư mục chỉ chứa 10 lớp đã chọn:

```bash
python -m leaf_disease train \
  --data data/plantvillage-source/raw/color \
  --model mobilenetv2 \
  --output artifacts/demo \
  --epochs 3 \
  --fine-tune-epochs 0 \
  --batch-size 16
```

Ba epoch head-only là cấu hình khởi động để kiểm tra luồng dự đoán, không nhằm tái lập các chỉ số trong báo cáo. Cấu hình đầy đủ theo báo cáo là 15 epoch warm-up và tối đa 15 epoch fine-tuning; trên CPU sẽ mất nhiều thời gian hơn.

Trích dẫn: Mohanty, Hughes & Salathé (2016), “Using deep learning for image-based plant disease detection”, *Frontiers in Plant Science*, 7, DOI: [10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).

Lưu ý tái lập: snapshot nguồn được tải trong môi trường này có 16.611 ảnh thuộc 10 lớp trên, trong khi báo cáo ghi 14.520 ảnh. Split hiện tại phân tầng theo ảnh như quy trình báo cáo; các ảnh cùng một lá có thể xuất hiện ở nhiều split, nên kết quả có thể lạc quan hơn đánh giá tách theo `leaf_id`. Hãy xem `split/*.csv` và `evaluation.json` được tạo từ dữ liệu thực tế; không coi các chỉ số trong báo cáo là kết quả của lần huấn luyện này.

## 4. Chạy

Các lệnh sau chạy từ thư mục gốc repo.

### Tạo split CSV

```bash
python -m leaf_disease split --data data/PlantVillage --output artifacts/split
```

Tạo `train.csv`, `val.csv`, `test.csv` và `labels.json`. Mỗi CSV chứa đường dẫn ảnh, tên lớp và chỉ số lớp; đường dẫn được lưu tuyệt đối để lệnh sau chạy ổn định. Split phân tầng độc lập theo từng lớp và được cố định bởi seed.

### Huấn luyện

```bash
python -m leaf_disease train \
  --data data/PlantVillage \
  --model resnet50 \
  --output artifacts/resnet50 \
  --epochs 15 \
  --fine-tune-epochs 15 \
  --batch-size 32
```

Các lựa chọn `--model`: `custom_cnn`, `vgg16`, `resnet50`, `mobilenetv2`. Lệnh tự tạo split nếu chưa có CSV, tải trọng số ImageNet lần đầu cho mô hình transfer learning, huấn luyện head 15 epoch rồi mở 30% lớp cuối của backbone và fine-tune tối đa 15 epoch. Early stopping/checkpoint có thể khiến số epoch thực tế ít hơn. Có thể đặt `--fine-tune-epochs 0` để chỉ huấn luyện head. Trọng số lớp được tính từ tập train.

Kết quả nằm trong thư mục output: `best.keras`, `labels.json`, `metadata.json`, `history.json`, `training_history.png`, `evaluation.json`, `classification_report.json`, `confusion_matrix.png`. Đánh giá trên tập test chỉ chạy sau khi đã chọn checkpoint tốt nhất theo validation.

### Giao diện web tải ảnh và chẩn đoán

Sau khi đã huấn luyện mô hình, chạy:

```bash
streamlit run app.py
```

Mở địa chỉ local mà Streamlit in ra trong terminal (thường là `http://localhost:8501`). Mặc định giao diện tìm `artifacts/demo/best.keras` và `artifacts/demo/metadata.json`; nếu lưu mô hình ở thư mục khác, sửa hai đường dẫn trong thanh bên. Chọn ảnh JPG/PNG/BMP để xem nhãn dự đoán, độ tin cậy và ba lớp có điểm cao nhất. Giao diện không tạo kết quả giả khi thiếu checkpoint.

### Đánh giá lại checkpoint

```bash
python -m leaf_disease evaluate \
  --model artifacts/resnet50/best.keras \
  --metadata artifacts/resnet50/metadata.json \
  --output artifacts/resnet50/evaluation
```

### Dự đoán ảnh

```bash
python -m leaf_disease predict \
  --model artifacts/resnet50/best.keras \
  --metadata artifacts/resnet50/metadata.json \
  --image path/to/leaf.jpg \
  --top-k 3
```

### Grad-CAM

```bash
python -m leaf_disease gradcam \
  --model artifacts/resnet50/best.keras \
  --metadata artifacts/resnet50/metadata.json \
  --image path/to/leaf.jpg \
  --output artifacts/resnet50/gradcam.jpg
```

Grad-CAM dùng lớp tích chập cuối của backbone; `custom_cnn` cũng được hỗ trợ.

## 5. Đánh giá và cấu hình

Báo cáo đánh giá gồm accuracy, precision/recall/F1 macro và weighted, classification report, confusion matrix và thời gian suy luận trung bình mỗi ảnh. Các lần chạy nên giữ nguyên split CSV để so sánh công bằng.

```bash
python -m leaf_disease train --help
python -m leaf_disease split --help
```

Thiết lập số epoch, kích thước batch và learning rate qua tham số CLI. Mặc định theo báo cáo: 224×224, batch 32, seed 42, learning rate 1e-3 cho head và 1e-4 khi fine-tune. Huấn luyện GPU được TensorFlow tự nhận diện nếu có. Mô hình pretrained cần kết nối mạng ở lần tải đầu.

## 6. Kiểm tra nhanh

```bash
python -m unittest discover -s tests -v
```

Kiểm tra này không cần cài TensorFlow; để train/infer cần cài đầy đủ `requirements.txt`. Dữ liệu ảnh và mô hình đã huấn luyện không được commit vào repository.

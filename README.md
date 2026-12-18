# Nhận diện Biển báo Giao thông Việt Nam với YOLO11s (61 lớp)

Dự án phát hiện biển báo giao thông Việt Nam phục vụ bài toán **TSR (Traffic Sign Recognition)** và hướng tới hệ thống hỗ trợ kiểm soát tốc độ thông minh **ISA (Intelligent Speed Assistance)**.

Repo đã bao gồm sẵn bộ trọng số **`weights/yolo11s_v3_best.pt`** (`18,4 MB`, **61 lớp**: 52 biển báo Việt Nam + 8 mức tốc độ mở rộng `10/20/30/70/90/100/110/120 km/h` + biển `STOP`), giúp bạn **clone về là chạy nhận diện được ngay** trên ảnh, thư mục ảnh hoặc webcam laptop mà không cần tải thêm dataset nặng.

---

## Mục lục
1. [Bắt đầu nhanh (Clone & Nhận diện ngay)](#1-bắt-đầu-nhanh-clone--nhận-diện-ngay)
2. [Tải Dataset (chỉ cần khi muốn train lại)](#2-tải-dataset-chỉ-cần-khi-muốn-train-lại)
3. [Huấn luyện & Đánh giá với `train_yolo11s.py`](#3-huấn-luyện--đánh-giá-với-train_yolo11spy)
4. [Kết quả đánh giá (`yolo11s_v3` — 61 lớp)](#4-kết-quả-đánh-giá-yolo11s_v3--61-lớp)
5. [Các quy trình bổ sung (YOLOv8n Colab & Notebook gốc)](#5-các-quy-trình-bổ-sung-yolov8n-colab--notebook-gốc)
6. [Cấu trúc thư mục dự án](#6-cấu-trúc-thư-mục-dự-án)

---

## 1. Bắt đầu nhanh (Clone & Nhận diện ngay)

### Bước 1: Clone repository
```bash
git clone https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s.git
cd vietnam-traffic-sign-yolo11s
```

### Bước 2: Tạo môi trường ảo Python (khuyên dùng Python 3.10–3.12)

**Ubuntu / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Bước 3: Cài đặt thư viện theo phần cứng của bạn

- **Trường hợp A — Laptop chỉ có CPU (chạy detect ảnh / webcam, gọn nhẹ ~200 MB):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install ultralytics==8.4.175 opencv-python pyyaml pillow
  ```
- **Trường hợp B — Máy có GPU NVIDIA (train & suy luận tốc độ cao):**
  File [requirements.txt](requirements.txt) dùng PyTorch CUDA 13.0 (đã chạy trên RTX 4080). Nếu máy dùng phiên bản CUDA khác, hãy lấy lệnh cài PyTorch phù hợp từ [PyTorch Get Started](https://pytorch.org/get-started/locally/), sau đó cài các gói còn lại:
  ```bash
  pip install -r requirements.txt
  ```

### Bước 4: Chạy nhận diện ngay

#### A. Nhận diện cả một thư mục ảnh bằng `eval_folder.py`
Script [eval_folder.py](eval_folder.py) mặc định nạp `weights/yolo11s_v3_best.pt`, tự chọn GPU/CPU, bật `agnostic_nms=True` (tránh trùng box đa nhãn), in kết quả cả ngưỡng chính (`>= 0.25`) lẫn ngưỡng thấp (`0.10–0.25`), và lưu ảnh đã vẽ box vào `runs/detect/<--name>/`:

```bash
# Chạy cơ bản trên một thư mục ảnh
python eval_folder.py --source "/duong/dan/thu_muc_anh" --name ket_qua_test

# Lọc bỏ các biển quá nhỏ (< 25px) để giảm nhiễu xa khi mô phỏng ISA
python eval_folder.py --source "/duong/dan/thu_muc_anh" --min-size 25 --name ket_qua_isa

# Nếu test ảnh chụp màn hình Google Maps / Street View có thanh UI xung quanh
python eval_folder.py --source "/duong/dan/anh_street_view" --crop-ui --name ket_qua_crop_ui
```

#### B. Nhận diện 1 ảnh hoặc video `.mp4` bằng CLI Ultralytics
```bash
yolo predict model=weights/yolo11s_v3_best.pt source="duong/dan/anh_hoac_video.mp4" imgsz=1280 conf=0.25 agnostic_nms=True save=True
```

#### C. Chạy realtime trên webcam laptop (`source=0`)
```bash
yolo predict model=weights/yolo11s_v3_best.pt source=0 imgsz=640 conf=0.45 agnostic_nms=True show=True
```

> [!IMPORTANT]
> **3 lưu ý khi chạy trên webcam laptop:**
> 1. **Tăng FPS trên CPU laptop:** Nếu chạy trực tiếp `.pt` bằng CPU bị chậm (~4–7 FPS), hãy export sang **ONNX** hoặc **OpenVINO** (rất hợp với CPU Intel) ở `imgsz=640` để tăng tốc gấp 2–4 lần:
>    ```bash
>    yolo export model=weights/yolo11s_v3_best.pt format=onnx imgsz=640
>    # Sau đó chạy webcam bằng file ONNX vừa tạo:
>    yolo predict model=weights/yolo11s_v3_best.onnx source=0 imgsz=640 conf=0.45 agnostic_nms=True show=True
>    ```
> 2. **Tuyệt đối KHÔNG lật gương ảnh (`cv2.flip`) trước khi đưa vào model:** `yolo11s_v3` được train với `fliplr=0.0` để phân biệt đúng chữ số tốc độ (`40/50/60/80`) và biển rẽ trái/phải.
> 3. **Khi nối điều khiển xe thật/mô hình:** Nên kết hợp lọc kích thước (`>= 30 px`) và xác nhận ổn định qua 3–5 frame liên tiếp trước khi phát lệnh tốc độ.

---

## 2. Tải Dataset (chỉ cần khi muốn train lại)

Repo Git chỉ lưu metadata ([dataset_yolo_v3/dataset.yaml](dataset_yolo_v3/dataset.yaml), [split_manifest.csv](dataset_yolo_v3/split_manifest.csv)) để giữ dung lượng nhẹ. Toàn bộ ảnh được lưu trên **GitHub Releases**.

### Phương án A — Dataset v3 (Khuyến nghị: 61 lớp, 15.000 ảnh)
Bộ dữ liệu đã gộp nguồn biển báo Việt Nam + nguồn mở rộng biển tốc độ/STOP, chia nhóm chống rò rỉ frame liên tiếp (`4.059` nhóm độc lập), không lật ngang ảnh, có mô phỏng mờ sương nhẹ và copy-paste cân bằng bối cảnh ven đường (`13.410` train / `807` valid / `783` test):

```bash
curl -fL --retry 3 -O https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v3/dataset-yolo-v3-train.zip
curl -fL --retry 3 -O https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v3/dataset-yolo-v3-val-test-meta.zip
curl -fL --retry 3 -O https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v3/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
unzip -oq dataset-yolo-v3-train.zip
unzip -oq dataset-yolo-v3-val-test-meta.zip
```
*(Sau khi giải nén, các file nằm sẵn trong `dataset_yolo_v3/`.)*

### Phương án B — Dataset v1 (Archive gốc 52 lớp Việt Nam, 3.216 ảnh)
Chỉ cần tải nếu bạn muốn tự chạy lại bước tiền xử lý từ ảnh thô ban đầu:

```bash
curl -fL --retry 3 'https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v1/traffic-signs-dataset.zip' -o traffic-signs-dataset.zip
unzip -oq traffic-signs-dataset.zip -d vietnamese-traffic-signs/
```
Cấu trúc thư mục nguồn sau khi giải nén:
```text
vietnamese-traffic-signs/archive/
├── images/
├── labels/
├── split_dataset/
└── classes_vie.txt
```

---

## 3. Huấn luyện & Đánh giá với `train_yolo11s.py`

Script [train_yolo11s.py](train_yolo11s.py) đảm nhiệm toàn bộ quy trình chuẩn bị dữ liệu sạch, huấn luyện và đánh giá trên tập `test`.

### Train trực tiếp từ `dataset_yolo_v3` đã tải về
```bash
python train_yolo11s.py --dst dataset_yolo_v3 --skip-prepare --device 0 --epochs 80 --batch 12 --imgsz 960 --name yolo11s_v3
```
*(Đổi `--device cpu` nếu chạy CPU; giảm `--batch 8` nếu GPU có VRAM nhỏ hơn 12 GB.)*

### Dựng lại dataset từ ảnh thô (`--prepare-only`)
- **Chỉ dùng archive Việt Nam (52 lớp → `dataset_yolo_v2`):**
  ```bash
  python train_yolo11s.py --src vietnamese-traffic-signs/archive --dst dataset_yolo_v2 --prepare-only
  ```
- **Gộp thêm bộ tốc độ/STOP ngoài (`61 lớp → dataset_yolo_v3`):**
  ```bash
  python train_yolo11s.py --src vietnamese-traffic-signs/archive --extra-car /duong/dan/car --dst dataset_yolo_v3 --prepare-only
  ```

### Các cải tiến chính trong pipeline `v3`
- **Loại bỏ hoàn toàn lật ngang/dọc:** Tắt `A.HorizontalFlip` và đặt `fliplr=0.0`, `flipud=0.0`, `erasing=0.0` để không làm ngược chữ số tốc độ và hướng rẽ.
- **Chia tách chống rò rỉ dữ liệu:** Gom nhóm bằng `pHash <= 5` và mã track GTSRB trước khi chia `train / valid / test`, đảm bảo không rò rỉ khung hình liên tiếp giữa các tập.
- **Giảm thiên lệch vị trí (Copy-Paste Context Debiasing):** Cắt các biển tốc độ & `STOP` từ tập `train` và ghép hòa trộn mềm lên các vị trí ven đường Việt Nam ở nhiều kích thước và góc nén ngang (`0.70–1.10`) kết hợp mô phỏng sương mù nhẹ (`p=0.18`).

---

## 4. Kết quả đánh giá (`yolo11s_v3` — 61 lớp)

Mô hình [weights/yolo11s_v3_best.pt](weights/yolo11s_v3_best.pt) được train **56 epochs** trên NVIDIA RTX 4080 (`imgsz=960`, `batch=12`, `AdamW`, early stopping `patience=20`). Kết quả đo trên **783 ảnh `test` độc lập** (`1.572` boxes, không augment):

| Chỉ số tổng thể (61 lớp) | Giá trị |
| :--- | ---: |
| **mAP50** | **0.9745** |
| **mAP50-95** | **0.7836** |
| **Mean Precision** | **0.9583** |
| **Mean Recall** | **0.9366** |

### Kết quả chi tiết nhóm biển tốc độ & `STOP` trên tập `test`

| ID | Lớp biển báo | Instances | Precision | Recall | mAP50 | mAP50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `38` | Giới hạn tốc độ (`50km/h`) | 57 | 0.9761 | 0.9649 | **0.9836** | 0.8918 |
| `39` | Giới hạn tốc độ (`60km/h`) | 138 | 0.9728 | 0.7766 | **0.9585** | 0.7773 |
| `40` | Giới hạn tốc độ (`80km/h`) | 80 | 0.9507 | 0.6750 | **0.8389** | 0.7458 |
| `41` | Giới hạn tốc độ (`40km/h`) | 77 | 1.0000 | 0.9562 | **0.9850** | 0.8299 |
| `53` | Giới hạn tốc độ (`20km/h`) | 53 | 0.9886 | 0.9434 | **0.9891** | 0.8283 |
| `54` | Giới hạn tốc độ (`30km/h`) | 60 | 0.9328 | 0.9255 | **0.9822** | 0.8812 |
| `55` | Giới hạn tốc độ (`70km/h`) | 60 | 0.9836 | 1.0000 | **0.9948** | 0.9021 |
| `56` | Giới hạn tốc độ (`90km/h`) | 30 | 1.0000 | 0.9823 | **0.9950** | 0.8873 |
| `57` | Giới hạn tốc độ (`100km/h`) | 46 | 1.0000 | 0.7663 | **0.9634** | 0.8735 |
| `58` | Giới hạn tốc độ (`110km/h`) | 18 | 0.9883 | 1.0000 | **0.9950** | 0.9426 |
| `59` | Giới hạn tốc độ (`120km/h`) | 46 | 0.8630 | 0.7174 | **0.7362** | 0.6709 |
| `60` | Dừng lại (`STOP`) | 52 | 0.9952 | 1.0000 | **0.9950** | 0.9381 |

*(Lớp `52 — 10km/h` chỉ có 1 nhóm ảnh nguồn giống nhau nên được giữ toàn bộ trong `train` với 194 box để tránh rò rỉ `test`.)*

- Báo cáo đầy đủ: [metrics.json](runs/detect/yolo11s_v3/metrics.json) | [test_by_class.csv](runs/detect/yolo11s_v3/test_by_class.csv) | [results.png](runs/detect/yolo11s_v3/results.png) | [confusion_matrix_normalized.png](runs/detect/yolo11s_v3/test/confusion_matrix_normalized.png)

> [!NOTE]
> **Giới hạn thực tế cần lưu ý khi làm bài toán điều khiển tốc độ xe (ISA):**
> - Model đạt độ tin cậy cao khi biển có kích thước **`>= 35–40 px`** trên khung hình; ở khoảng cách quá xa (`< 20 px`) hoặc góc xiên cực gắt (`> 70°`), chữ số không đủ nét để phân loại ổn định giữa `40/60/80`.
> - Bộ 61 lớp hiện chưa bao gồm các biển hủy giới hạn / khu dân cư (`DP.134`, `DP.135`, `R.420`, `R.421`) và biển phụ khung giờ (`S.508`); cần bổ sung hoặc kết hợp bản đồ/GPS nếu triển khai điều khiển tốc độ vòng kín.

---

## 5. Các quy trình bổ sung (YOLOv8n Colab & Notebook gốc)

### Demo YOLOv8n 4 lớp tốc độ trên Google Colab → Laptop
1. Đặt [prepare_speed_dataset.py](prepare_speed_dataset.py) và `vietnamese-traffic-signs/archive/` vào thư mục dự án trên Google Drive, mở [train-yolov8n-speed-colab.ipynb](train-yolov8n-speed-colab.ipynb) trên Colab (bật GPU) để fine-tune 4 lớp `40 / 50 / 60 / 80 km/h` ở `imgsz=640` và export `yolov8n-speed.onnx`.
2. Tải file `.onnx` về laptop và chạy trực tiếp qua camera theo thiết kế trong [0001-suy-luan-tren-laptop.md](docs/adr/0001-suy-luan-tren-laptop.md):
   ```bash
   yolo predict model=yolov8n-speed.onnx source=0 imgsz=640 show=True
   ```

### Notebook YOLO11s gốc (bản lưu trữ lịch sử)
- [vietnam-traffic-sign-with-yolo11s-map-50-0-98.ipynb](vietnam-traffic-sign-with-yolo11s-map-50-0-98.ipynb) (cùng bản xuất `.py`, `.html`, `.pdf`) lưu lại kết quả chạy ban đầu trên split cũ (`mAP50 = 0.9738`, xem [runs/detect/val/metrics.json](runs/detect/val/metrics.json)).

---

## 6. Cấu trúc thư mục dự án

| Thành phần | Mô tả |
| :--- | :--- |
| [weights/yolo11s_v3_best.pt](weights/yolo11s_v3_best.pt) | Trọng số YOLO11s v3 (61 lớp) sẵn sàng chạy detect ngay |
| [eval_folder.py](eval_folder.py) | Script chạy detect & đánh giá nhanh trên cả thư mục ảnh |
| [train_yolo11s.py](train_yolo11s.py) | Pipeline dựng dataset chống rò rỉ, copy-paste, train và đánh giá |
| [dataset_yolo_v3/](dataset_yolo_v3/dataset.yaml) | Metadata 61 lớp (`dataset.yaml`, `split_manifest.csv`); ảnh tải từ Release `dataset-v3` |
| [runs/detect/yolo11s_v3/](runs/detect/yolo11s_v3/metrics.json) | Chỉ số, lịch sử train, đường cong PR/F1 và confusion matrix của bản `v3` |
| [prepare_speed_dataset.py](prepare_speed_dataset.py) | Script tách 4 lớp tốc độ dùng cho demo Colab |
| [train-yolov8n-speed-colab.ipynb](train-yolov8n-speed-colab.ipynb) | Notebook Colab train YOLOv8n + export ONNX |
| [Ke_Hoach_Du_An_ISA_Bien_Bao_Toc_Do.docx](Ke_Hoach_Du_An_ISA_Bien_Bao_Toc_Do.docx) | Tài liệu phân tích biển báo & lộ trình xây dựng hệ thống ISA 6 giai đoạn |
| [docs/adr/0001-suy-luan-tren-laptop.md](docs/adr/0001-suy-luan-tren-laptop.md) | Ghi chú kiến trúc: train trên Colab/GPU, suy luận trên laptop |
| [GLOSSARY.md](GLOSSARY.md) | Thuật ngữ dự án |

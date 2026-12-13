# Vietnamese Traffic Sign Detection with YOLO11s

This folder contains the original YOLO11s traffic-sign workflow and a Colab notebook for the four-class YOLOv8n speed-sign demo.

The Git repository includes the notebooks, dataset class definitions and split lists, and the saved evaluation reports. The historical checkpoints and generated datasets used in the examples are local files.

## Download the dataset

[Download the dataset ZIP](https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v1/traffic-signs-dataset.zip). Extract it into `vietnamese-traffic-signs/` in the project folder so the images are at `vietnamese-traffic-signs/archive/images/`. In Colab, run these commands after cloning the repository and changing to the project directory:

```python
!curl -fL --retry 3 'https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/releases/download/dataset-v1/traffic-signs-dataset.zip' -o /content/traffic-signs-dataset.zip
!unzip -oq /content/traffic-signs-dataset.zip -d vietnamese-traffic-signs/
```

## YOLOv8n speed-sign demo

1. Put `prepare_speed_dataset.py` and `vietnamese-traffic-signs/archive/` under the project folder in Google Drive. Open [the training notebook](train-yolov8n-speed-colab.ipynb) in Colab, enable a GPU, and set `PROJECT` to that folder.
2. Run the notebook to fine-tune `yolov8n.pt` on the 40, 50, 60, and 80 km/h classes at `imgsz=640`. Preparation groups near-duplicate images with perceptual hashes before splitting. Review the split manifest when evaluating scene coverage.
3. Download `yolov8n-speed.onnx` from the notebook's `artifacts/` output and preview it on the laptop. Install `ultralytics==8.4.175` and `onnxruntime` in the laptop's Python environment, then start the camera preview:

   ```bash
   yolo predict model=yolov8n-speed.onnx source=0 imgsz=640 show=True
   ```

The notebook exports the ONNX checkpoint, per-class test metrics, training history, and split manifest. Set `TRAIN_YOLO11S_BASELINE = True` to retrain YOLO11s on the same training groups and compare both models against the same test split. The historical YOLO11s metrics use the earlier split.

## Original YOLO11s workflow

The archived Jupyter notebook prepares the broader Vietnamese traffic-sign dataset, trains and evaluates the YOLO11s detector, and previews a prediction. The `.py` and `.html` files are exports of the local workflow. The PDF is the original archived export.

## Project files

- `vietnam-traffic-sign-with-yolo11s-map-50-0-98.ipynb` — interactive notebook.
- `vietnam-traffic-sign-with-yolo11s-map-50-0-98.py` — Python export.
- `vietnam-traffic-sign-with-yolo11s-map-50-0-98.html` — browser-friendly export.
- `vietnam-traffic-sign-with-yolo11s-map-50-0-98.pdf` — original archived printable export.
- `requirements.txt` — installed versions of the project dependencies, including CUDA-enabled PyTorch.

## Run on Ubuntu

The notebook was authored for Kaggle and has been configured here to use the included dataset on Ubuntu. Create a Python environment and run it from this project folder.

### 1. Install system requirements

Python 3.10 or newer is recommended (the notebook metadata reports Python 3.12). Install Python, venv support, and pip if they are not already available:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

For GPU training, install a compatible NVIDIA driver and CUDA-enabled PyTorch build for your GPU before installing Ultralytics. Follow the [PyTorch install selector](https://pytorch.org/get-started/locally/) for the appropriate command. CPU-only execution works by setting `device="cpu"` in the training cell, but will take substantially longer.

### 2. Create and activate a virtual environment

From this project folder:

```bash
cd /home/tuanmac/vietnam-traffic-sign-yolo11s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name vietnam-traffic-yolo --display-name "Python (Vietnam Traffic YOLO)"
```

Dependencies are installed before running the notebook. The saved requirements use the CUDA 13.0 PyTorch build used on this machine's RTX 4080; choose the appropriate PyTorch build for a different machine using the install selector above.

### 3. Put the dataset in the expected layout

The notebook expects the source images and labels alongside the class names and split lists in this layout:

```text
archive/
├── images/
├── labels/
├── split_dataset/
│   ├── train_files.txt
│   └── test_files.txt
└── classes_vie.txt
```

The current archive includes 3,216 JPEGs and their YOLO label files. The YOLO11s split lists contain 2,552 training images and 639 test images with non-empty labels. If you use a different dataset, regenerate the split lists. If you move the archive, edit the configuration cell near the top:

```python
SRC = "/path/to/vietnamese-traffic-signs/archive"
```

`SRC` must point directly to the `archive` directory. The code expects `.jpg` image filenames, a same-basename `.txt` YOLO label for each image, and class IDs listed in `classes_vie.txt`.

### 4. Open and run the notebook

Start JupyterLab from the project folder:

```bash
cd /home/tuanmac/vietnam-traffic-sign-yolo11s
source .venv/bin/activate
jupyter lab
```

Open `vietnam-traffic-sign-with-yolo11s-map-50-0-98.ipynb`, select the `Python (Vietnam Traffic YOLO)` kernel, and run the cells from top to bottom. The notebook creates `dataset_yolo/`, trains the model, evaluates on the test split, and runs an example prediction.

The notebook has already been executed locally and contains its results. You can open it to inspect the outputs without running training again. Before repeating preprocessing, move the existing `dataset_yolo/` directory aside so the output directory starts empty. Preprocessing writes into existing directories and does not remove samples from earlier runs; the randomized validation split can change between runs.

In the training cell, set `device=0` when a supported GPU is available. For CPU-only use, change it to `device="cpu"`. Training parameters such as `imgsz=832`, `epochs=70`, and `batch=12` are in that cell; reduce image size or batch size if memory is insufficient.

### 5. Update evaluation and inference paths

The notebook now uses local relative paths and sets `BEST_PT` from the actual training run directory. The example inference uses `0009.jpg` from the included dataset. Keep Jupyter's working directory at this project folder so `SRC` and `dataset_yolo/` resolve correctly.

## What the notebook does

1. Reads the archive's train and test lists and randomly reserves 10% of the listed training images for validation (`VAL_RATIO = 0.1`).
2. Counts class instances and identifies heavy and rare classes using `HEAVY_THRESH` and `RARE_THRESH`.
3. Removes near-duplicate training images among heavy-class-only candidates using perceptual hashing (`PHASH_THRESH`).
4. Applies augmentation to training images and additional augmentation to images containing rare classes. Validation and test images are not augmented.
5. Writes the processed YOLO dataset and `dataset_yolo/dataset.yaml`.
6. Fine-tunes `yolo11s.pt`, evaluates the test split, reports mAP/precision/recall, and demonstrates inference.

The validation split is randomized and the notebook does not set a random seed, so a fresh run can produce a different split and results. The perceptual-hash deduplication compares candidate images pairwise and may be slow on large datasets.

## Outputs

- `dataset_yolo/` — prepared train, valid, and test images/labels plus `dataset.yaml`.
- `runs/detect/train*/` — Ultralytics training results, plots, metrics, and model weights, including `weights/best.pt`.

The dataset and training output can require substantial disk space. Keep the source dataset available while preprocessing and use a GPU for practical training speed.

## Completed local run

The full notebook completed on Ubuntu with Python 3.12 and an NVIDIA RTX 4080 on 2026-10-11. Training stopped after 54 epochs under `patience=15`; epoch 39 produced the best validation checkpoint. Preprocessing removed 19 near-duplicates and generated 6,689 augmented training images, 222 validation images, and 556 test images.

The best checkpoint's test results were:

| Metric | Value |
| --- | ---: |
| mAP50 | 0.9738 |
| mAP50-95 | 0.7639 |
| Mean precision | 0.9487 |
| Mean recall | 0.9593 |

These historical results use the [earlier split](https://github.com/macminhtuan131/vietnam-traffic-sign-yolo11s/tree/b408d32afd507d40b2ad266dac89005fcdbf5f28/vietnamese-traffic-signs/archive/split_dataset) with 2,220 training images and 556 test images. The `0-98` in the notebook filename comes from the original project name.

- Best trained weights (local): `runs/detect/train/weights/best.pt`
- [Training history](runs/detect/train/results.csv)
- [Test metrics](runs/detect/val/metrics.json)

To predict with the existing model, activate the environment and run:

```bash
cd /home/tuanmac/vietnam-traffic-sign-yolo11s
source .venv/bin/activate
yolo predict model=runs/detect/train/weights/best.pt source=vietnamese-traffic-signs/archive/images/0009.jpg imgsz=832 conf=0.25 save=True
```

Run these commands from the project folder, rather than `~`. This selects the project's `.venv` and resolves the model and image paths correctly. If you move the project, change the `cd` path accordingly.

For your own image, replace the `source` path. Prediction outputs are saved under a new `runs/detect/predict*/` directory.

# SignConnect AI — ASL Sign Recognition (CNN + Bi-GRU)

## Overview
Real-time American Sign Language (ASL) recognition on **NVIDIA RTX 3050 6GB GPU** trained across all four uploaded datasets:
- **ASL Citizen Full** (`83,398` valid videos / `83,399` total, `2,731` ASL words)
- **WLASL Full** (`11,872` extracted videos / `11,980` total, `2,000` glosses merged with ASL Citizen into `3,343` classes)
- **ASL Alphabets** (`10,873` images, `A–Z`)
- **ASL Digits** (`2,062` images, `0–9`)

## Trained Checkpoints (`E:\SignConnectAI_Data\models\`)
- **`asl_cnn_bigru_3343.pth`** (`ASLCNNBiGRU`, `3,343` words): Combined Val Top-1 `64.87%` / Top-5 `86.52%`, Combined Test Top-1 `61.48%` / Top-5 `84.14%` (`34,930` clips), WLASL Standalone Test Top-1 `37.94%` / Top-5 `71.71%` / Top-10 `80.00%` (`1,990` clips).
- **`asl_static_36.pth`** (`ASLStaticCNNBiGRU`, `36` classes `0–9` & `A–Z`): Val `96.09%`, Test `95.00%`.

## Folder Structure
```text
ai-model/
├── data_preprocessing/
│   ├── download_and_preprocess_wlasl.py  # Downloads remaining Voxel51/WLASL clips & extracts 162 features
│   └── preprocess_asl_citizen.py         # Parallel MediaPipe Hand + Pose extraction (162 features)
├── models/
│   ├── __init__.py
│   ├── features.py                       # Body-frame normalization, velocity, handshape (447 dims), GPU augmentation
│   └── cnn_bigru.py                      # ASLCNNBiGRU (3,343-word model) & ASLStaticCNNBiGRU (36-class 0-9 & A-Z)
├── training/
│   └── train_cnn_bigru.py                # Mixed-precision (AMP) CUDA training, dataset merging & fine-tuning
├── evaluation/
│   └── evaluate_model.py                 # Combined + extra-dataset Top-1 / Top-5 / Top-10 & F1 evaluation
├── inference/
│   ├── webcam_inference.py               # Real-time OpenCV webcam recognition (Words + Digits + Letters)
│   └── web_server.py                     # Tornado HTTP + WebSocket inference server (port 8765) for website
└── requirements.txt
```

## Usage (using `ai-model\.venv312`)
```powershell
# 1. Start WebSocket/HTTP AI inference server for the website (http://localhost:8765)
.\.venv312\Scripts\python.exe inference\web_server.py

# 2. Or run standalone desktop OpenCV webcam recognition
.\.venv312\Scripts\python.exe inference\webcam_inference.py

# Optional flags:
#   --words-50     Use the fast 50-word WLASL+ASL Citizen model (asl_cnn_bigru_realtime.pth)
#   --mode static  Only predict Letters (A-Z) & Digits (0-9)
#   --mode words   Only predict ASL Words
```
Keys inside webcam window: `1` Auto | `2` Letters & Digits | `3` Words | `Q` Quit.

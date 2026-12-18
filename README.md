# SignConnect AI

Full-stack American Sign Language (ASL) learning, conversation, and real-time sign recognition platform built with **React + Vite**, **Spring Boot 4 (Java 21) + MySQL**, and **PyTorch CNN + Bi-GRU + MediaPipe**.

## Repository Structure

```text
SignConnectAI/
├── frontend/                     # React 19 + Vite UI (Auth, Learning, Quizzes, Sign Recognition, History)
├── backend/
│   └── signconnect-backend/      # Spring Boot 4 REST API + JWT auth + MySQL persistence
└── ai-model/                     # PyTorch ASLCNNBiGRU (3,343 words) + ASLStaticCNNBiGRU (0-9 & A-Z)
    ├── data_preprocessing/       # ASL Citizen & WLASL landmark extractors (162 raw features -> 447 engineered)
    ├── models/                   # ASLCNNBiGRU & ASLStaticCNNBiGRU architectures + GPU augmentation
    ├── training/                 # Mixed-precision CUDA training & fine-tuning
    ├── evaluation/               # Val/Test Top-1, Top-5, Top-10 & F1 evaluation
    └── inference/                # Live Tornado WebSocket server (port 8765) & desktop webcam demo
```

## AI Model Summary (`RTX 3050 6GB GPU`)
- **Word Model (`asl_cnn_bigru_3343.pth`)**: `3,343` classes merged from **ASL Citizen Full** (`83,398` valid videos) and **WLASL Full** (`11,872` extracted videos) — Combined Test Top-1 `61.48%` / Top-5 `84.14%` (`34,930` clips), WLASL Standalone Test Top-1 `37.94%` / Top-5 `71.71%` (`1,990` clips).
- **Static Letters & Digits Model (`asl_static_36.pth`)**: `36` classes (`0–9` & `A–Z`) — Test Accuracy `95.00%`.

## Prerequisites & External Model Files
Large model checkpoints and MediaPipe `.task` files are excluded from Git (`.gitignore`). Place these 4 files in your local models directory (`E:\SignConnectAI_Data\models` by default, or set `SIGNCONNECT_MODELS_DIR`):
- `asl_cnn_bigru_3343.pth`
- `asl_static_36.pth`
- `hand_landmarker.task`
- `pose_landmarker_lite.task`

## Running Locally

### 1. MySQL & Spring Boot Backend (`http://localhost:8081`)
Ensure MySQL database `signconnect_db` exists on `localhost:3306`, then inside `backend/signconnect-backend`:
```powershell
$env:DB_USERNAME="root"
$env:DB_PASSWORD="your_mysql_password"
$env:JWT_SECRET="your_jwt_secret"
.\mvnw.cmd spring-boot:run
```

### 2. AI Inference Web Server (`http://localhost:8765`)
Inside `ai-model`:
```powershell
python -m venv .venv312
.\.venv312\Scripts\pip install -r requirements.txt
.\.venv312\Scripts\python.exe inference\web_server.py
```

### 3. React Frontend (`http://localhost:5173`)
Inside `frontend`:
```powershell
npm ci
npm run dev
```

## Production Notes
- Serve the frontend over **HTTPS** (`https://`) and the AI WebSocket over **`wss://`** so browser webcam permissions (`getUserMedia`) work in production.
- Override frontend URLs at build time with `VITE_API_URL` and `VITE_AI_SERVER_URL`.
- Update CORS allowed origins in `backend/signconnect-backend/src/main/java/com/signconnect/config/SecurityConfig.java` and `ai-model/inference/web_server.py` (or reverse-proxy `/api`, `/health`, and `/ws/predict` under one domain).

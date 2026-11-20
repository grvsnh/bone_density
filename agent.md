# AGENTS.md — Pediatric Bone Age Assessment System (Locked ML -> Rust Full-Stack)

## 1. Project Mission & Current Phase
End-to-end automated pediatric skeletal maturity (bone age) web application built with a **locked two-stage ONNX vision pipeline** and a **100% Rust inference & GPU frontend stack**.

- **Current Phase:** **PHASE 2 — Backend (`Axum` + `ort`) & Frontend (`Rune` WASM) Development + Free Cloud Deployment.**
- **ML Status (LOCKED):** Training, evaluation, and ONNX export are **100% complete**. Do **NOT** modify, re-run, or retrain anything inside `/ml` unless explicitly instructed by the user.
- **Zero-Cost Hosting Constraint (\$0/month):** Every piece of infrastructure MUST run on permanent free tiers with zero paid APIs, databases, or cloud credits:
  1. **Model Weights:** Hosted free on **Hugging Face Model Hub** (`yolo26n_hand.onnx`, `bone_age_convnext.onnx`).
  2. **Rust Inference API (`/backend`):** Hosted free on **Hugging Face Spaces (Docker SDK, free CPU tier: 2 vCPU, 16 GB RAM)** exposing `POST /predict` and `GET /health` over HTTPS.
  3. **Rust GPU Web Frontend (`/frontend`):** Compiled to `wasm32-unknown-unknown` and hosted free as static files on **GitHub Pages** (`https://<username>.github.io/<repo>/`).

---

## 2. Locked Model Benchmarks & Architecture (`/ml` — READ-ONLY)
Trained on the RSNA Pediatric Bone Age dataset (`12,611` radiographs) and verified against holdout test data (`benchmark_report.json`):

| Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| **Stage 1 Detector** | `yolo26n_hand.onnx` | Ultralytics YOLO26n (input `640x640`, output `(1, 5, 8400)`). |
| **Stage 1 Detection mAP@50** | **98.35%** (`0.9835`) | Tight hand ROI cropping + Out-of-Distribution (OOD) rejection. |
| **Stage 2 Regressor** | `bone_age_convnext.onnx` | `convnext_nano` + **FiLM** sex modulation + Z-score unscaling (`384x384`). |
| **Holdout Test MAE** | **6.98 months** (`0.58 yrs`) | Evaluated with horizontal-flip Test-Time Augmentation (TTA). |
| **Holdout Test RMSE** | **10.74 months** | Trained with `SmoothL1Loss(beta=0.15)` + `ModelEmaV2`. |
| **Sex Fairness Parity** | Male: **6.76 mo** / Female: **7.23 mo** | Balanced skeletal maturity accuracy across sexes. |
| **Clinical Tolerance** | **59.11%** ≤ 6 mo / **84.87%** ≤ 12 mo | Within standard radiologist inter-observer variability (~6–9 mo). |
| **ONNX Conversion Parity** | **0.000015 months** max diff | Exported at opset 18 with dynamic batch axis. |

---

## 3. Repository Structure
```text
bone-age-ai/
├── AGENTS.md                        # System contracts, architecture & agent guardrails
├── ml/                              # [FROZEN / DO NOT EXECUTE] Completed ML artifacts & notebook
│   ├── bone_age_yolo26_film_convnext_colab.ipynb
│   ├── benchmark_report.json
│   └── models/                      # Local copies (git-ignored if >10MB; hosted on HF Hub)
│       ├── yolo26n_hand.onnx
│       └── bone_age_convnext.onnx
├── backend/                         # [ACTIVE] Rust Axum + ort two-stage inference server
│   ├── Cargo.toml
│   ├── Dockerfile                   # Multi-stage Rust build -> slim Debian runtime for HF Spaces
│   ├── README.md                    # Hugging Face Space YAML frontmatter (sdk: docker, app_port: 7860)
│   └── src/
│       ├── main.rs                  # Axum router, CORS, health check, model bootstrap from HF Hub
│       ├── inference.rs             # Stage 1 YOLO26n crop + CLAHE + Stage 2 ConvNeXt TTA
│       ├── clahe.rs                 # Pure-Rust 8x8 tile CLAHE (clipLimit=2.0) matching OpenCV
│       └── error.rs                 # Typed HTTP error responses (no panics)
└── frontend/                        # [ACTIVE] Rust Rune GPU UI compiled to WebAssembly
    ├── Cargo.toml
    ├── Trunk.toml                   # GitHub Pages public_url & WASM build config
    ├── index.html                   # Canvas mount + hidden <input type="file"> bridge
    └── src/
        ├── main.rs                  # Rune wgpu UI, dark radiology theme, bbox overlay
        └── api.rs                   # Browser fetch() multipart uploader to HF Space URL
```

---

## 4. Strict Tensor & Preprocessing Contracts (Exact Parity Required)

### Stage 1: Hand Detection & OOD Guardrail (`yolo26n_hand.onnx`)
- **Input Tensor:** `images` — `float32`, shape `[1, 3, 640, 640]` (NCHW), RGB, scaled `[0.0, 1.0]`.
- **Output Tensor:** `output0` — `float32`, shape `[1, 5, 8400]` where channels `0..5` are `[cx, cy, w, h, confidence]` in `640x640` pixel coordinates.
- **Post-Processing & OOD Rejection:**
  1. Find `best_idx = argmax(output0[0, 4, 0..8400])`.
  2. Extract `conf = output0[0, 4, best_idx]`, `w_norm = w / 640.0`, `h_norm = h / 640.0`, `area_ratio = w_norm * h_norm`.
  3. **OOD Guardrail:** Reject request with `400 Bad Request` (`"No valid hand radiograph detected"`) unless `conf >= 0.85` AND `0.10 <= area_ratio <= 0.95`.
  4. Map `[cx, cy, w, h]` back to original image dimensions with **5% padding** clamped to image bounds, and crop the hand ROI.

### Stage 2: Bone Age Regression (`bone_age_convnext.onnx`)
- **Preprocessing Parity (MUST match Colab training):**
  1. Convert cropped hand ROI to **8-bit grayscale** (`Luma8`).
  2. Apply **CLAHE** (`clipLimit = 2.0`, `tileGridSize = 8x8`).
  3. Resize to **`384x384`** (`FilterType::Triangle` / bilinear).
  4. Replicate grayscale channel to 3 RGB channels, scale to `[0.0, 1.0]`, and apply ImageNet normalization:
     - `mean = [0.485, 0.456, 0.406]`
     - `std  = [0.229, 0.224, 0.225]`
- **Input Tensors:**
  1. `image` — `float32`, shape `[1, 3, 384, 384]` (NCHW).
  2. `sex` — `float32`, shape `[1, 1]` (`1.0` for Male, `0.0` for Female).
- **Output Tensor:** `bone_age_months` — `float32`, shape `[1, 1]` (already unscaled to months inside the ONNX graph).
- **Test-Time Augmentation (TTA):** Run Stage 2 twice—once on `image` (`p1`) and once on horizontally flipped `image[:, :, :, ::-1]` (`p2`)—and return `0.5 * (p1 + p2)`.

---

## 5. REST API Contract (`POST /predict` & `GET /health`)

- **Server Port:** Bind to `0.0.0.0:7860` (required default port for Hugging Face Docker Spaces).
- **CORS:** Permissive CORS (`Access-Control-Allow-Origin: *`) so the static frontend on `*.github.io` can call the Hugging Face Space API directly.
- **`GET /health`:** Returns `200 OK` JSON `{"status": "ok", "models_loaded": true}`.
- **`POST /predict` (`multipart/form-data`):**
  - `image`: binary file (`png`, `jpg`, `jpeg`, `webp`).
  - `sex`: string (`"male"` or `"female"`, case-insensitive).
- **`200 OK` JSON Response:**
```json
{
  "bone_age_months": 134.5,
  "bone_age_years": 11.2,
  "hand_bbox_norm": [0.142, 0.085, 0.861, 0.934],
  "hand_confidence": 0.982,
  "inference_ms": 48.3
}
```
- **Error Responses:** `400 Bad Request` (invalid image, missing sex, or OOD rejection) and `500 Internal Server Error` (ONNX runtime failure), returned as `{"error": "<message>"}`.

---

## 6. Zero-Cost Deployment Architecture ($0/Month)

1. **Hugging Face Model Hub:**
   - Upload `yolo26n_hand.onnx` and `bone_age_convnext.onnx` to a public HF Model repository (`https://huggingface.co<hf-user>/bone-age-onnx`).
   - Keeps GitHub repository lightweight (no Git LFS bandwidth limits) and lets the Docker container download weights at build or startup time.
2. **Hugging Face Spaces (Backend):**
   - Create a free **Docker Space** (`CPU basic · 2 vCPU · 16 GB RAM · Free`).
   - `backend/README.md` must start with:
     ```yaml
     ---
     title: Bone Age Rust Inference API
     sdk: docker
     app_port: 7860
     ---
     ```
   - `Dockerfile` uses `rust:1.83-slim` to compile `--release` and copies the binary + downloaded `.onnx` files into `debian:bookworm-slim` (`<120 MB` image).
3. **GitHub Pages (Frontend):**
   - Build `/frontend` with `trunk build --release --public-url "/<repo-name>/"` via GitHub Actions on push to `main`.
   - Deploy `frontend/dist/` to `gh-pages` branch.
   - Configure `BACKEND_URL` in frontend to point to `https://<hf-user>-<space-name>.hf.space`.

---

## 7. Agent Guardrails & Coding Rules
1. **Do Not Touch `/ml`:** Never run training scripts, modify `.ipynb`, or alter `.onnx` files in `/ml`.
2. **Zero Panics in Rust:** Never call `.unwrap()` or `.expect()` inside request handlers (`inference.rs`, `main.rs`). Use `?` with a custom `AppError` enum implementing `axum::response::IntoResponse`.
3. **Stateless & HIPAA-Safe:** Process uploaded X-rays strictly in RAM (`Bytes` -> `DynamicImage`). Never write user images to disk or log patient data.
4. **WASM Browser Bridge:** In `/frontend`, use `web-sys` (`HtmlInputElement`, `FileReader`, `FormData`, `web_sys::window().fetch_with_request`) to bridge browser file selection and HTTP requests cleanly into Rune's `wgpu` UI state.

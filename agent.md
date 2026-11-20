# AGENTS.md — Pediatric Bone Age Assessment System (Locked ML -> Rust Full-Stack)

## 1. Project Mission & Current Phase
End-to-end automated pediatric skeletal maturity (bone age) web application built with a **locked two-stage ONNX vision pipeline** and a **100% Rust inference & GPU frontend stack**.

- **Current Phase:** **PHASE 2 — Backend (`Axum` + `ort`) and Frontend (`wgpu` WASM) implemented; free-tier deployment pending.**
- **Frontend stack note:** The UI is a Rust + `wasm-bindgen` application built with **Trunk** and rendered with **`wgpu` 30 / WebGPU** directly. The original "Rune UI" label is retired — there is no Rune runtime, `.rn` file, or JavaScript framework. The GPU preview MUST always degrade to a Canvas2D path.
- **ML Status (LOCKED):** Training, evaluation, and ONNX export are **100% complete**. Do **NOT** modify, re-run, or retrain anything inside `/ml` unless explicitly instructed by the user.
- **GPU-is-optional rule:** GPU execution is a preference, never a requirement. Every GPU path (renderer or execution provider) must have a tested CPU/software fallback, and a failed GPU path must never fail the request.
- **Zero-Cost Hosting Constraint (\$0/month):** Every piece of infrastructure MUST run on permanent free tiers with zero paid APIs, databases, or cloud credits:
  1. **Model Weights:** Hosted free on **Hugging Face Model Hub** (`yolo26n_hand.onnx`, `bone_age_convnext.onnx`).
  2. **Rust Inference API (`/backend`):** Hosted free on **Hugging Face Spaces (Docker SDK, free CPU tier: 2 vCPU, 16 GB RAM)** exposing `POST /predict` and `GET /health` over HTTPS. GPU builds are optional and still fall back to the CPU provider.
  3. **Rust GPU Web Frontend (`/frontend`):** Compiled to `wasm32-unknown-unknown` with Trunk and hosted free as static files on **GitHub Pages** (`https://<username>.github.io/<repo>/`). WebGPU is preferred; Canvas2D is the fallback.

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
├── agent.md                         # System contracts, architecture & agent guardrails
├── README.md                        # Public overview, quick start, deployment & benchmarks
├── CONTRIBUTING.md                  # Two-person ownership split, workflow & contract rules
├── .github/workflows/
│   └── deploy-frontend.yml          # Trunk build -> GitHub Pages (injects backend URLs)
├── ml/                              # [FROZEN / DO NOT EXECUTE] Completed ML artifacts & notebook
│   ├── notebooks/bone_age_model.ipynb
│   ├── benchmark_report.json
│   ├── yolo26n_hand.onnx            # Hosted on HF Hub; local copy for development
│   └── bone_age_convnext.onnx       # Hosted on HF Hub; local copy for development
├── backend/                         # [ACTIVE] Rust Axum + ort two-stage inference server
│   ├── Cargo.toml / Cargo.lock
│   ├── Dockerfile                   # Rust 1.92/trixie build -> slim trixie runtime (HF Spaces)
│   ├── .dockerignore
│   ├── .env.example                 # Model sources, port, threads, logging
│   ├── README.md                    # Hugging Face Space YAML frontmatter (sdk: docker, app_port: 7860)
│   └── src/
│       ├── main.rs                  # Axum router, CORS, health/predict, model retry loop
│       ├── models.rs                # RAM model bootstrap + local/mirror/GPU->CPU fallbacks
│       ├── inference.rs             # Stage 1 YOLO26n crop + CLAHE + Stage 2 ConvNeXt TTA
│       ├── clahe.rs                 # Pure-Rust 8x8 tile CLAHE (clipLimit=2.0) matching OpenCV
│       └── error.rs                 # Typed HTTP error responses (no panics)
└── frontend/                        # [ACTIVE] Rust wgpu UI compiled to WebAssembly
    ├── Cargo.toml / Cargo.lock
    ├── Trunk.toml                   # WASM build config; CI passes the Pages public_url
    ├── index.html                   # Dark radiology UI, canvas mount, file input, endpoint metas
    └── src/
        ├── main.rs                  # UI state, file bridge, results, bbox overlay, fallback badge
        ├── gpu.rs                   # wgpu renderer + Canvas2D fallback
        └── api.rs                   # fetch() multipart uploader with endpoint fallback chain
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
- **`GET /health`:** Returns `200 OK` JSON `{"status": "ok", "models_loaded": true, "device": "cpu"}`. `device` reports the execution provider that actually committed (`cpu`, `cuda`, `directml`, `coreml`, or `mixed (per-stage fallback)`).
  - While models are loading, or after a model-source failure, health stays `200 OK` with `{"status": "degraded", "models_loaded": false, "device": "none"}`; the server retries the configured sources every 60 s.
- **`POST /predict` (`multipart/form-data`, max 32 MB):**
  - `image`: binary file (`png`, `jpg`, `jpeg`, `webp`).
  - `sex`: string (`"male"` or `"female"`, case-insensitive; `m`/`f`/`boy`/`girl` accepted as aliases).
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
- **Error Responses:** `400 Bad Request` (invalid/oversized image, missing sex, or OOD rejection), `503 Service Unavailable` (models not loaded yet — retry shortly), and `500 Internal Server Error` (ONNX runtime failure), all returned as `{"error": "<message>"}`. Internal details are logged, never returned.

---

## 6. Zero-Cost Deployment Architecture ($0/Month)

1. **Hugging Face Model Hub:**
   - Upload `yolo26n_hand.onnx` and `bone_age_convnext.onnx` to a public HF Model repository (`https://huggingface.co/<hf-user>/bone-age-onnx`).
   - Keeps the GitHub repository lightweight (no Git LFS bandwidth limits). Weights are **not** baked into the Docker image.
   - The container downloads weights at startup and loads them with `commit_from_memory`; nothing is written to disk.
   - Config: `MODEL_REPO` (primary), `MODEL_MIRROR_REPO` (optional fallback), `MODEL_BASE_URLS` (explicit bases), `MODEL_DIR` (local/dev use), and `MODEL_ALLOW_LOCAL` (`true` by default; set `false` to force remote sources).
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
   - `Dockerfile` uses **`rust:1.92-slim-trixie`** (edition 2024 + ONNX Runtime's libstdc++ ABI require Rust ≥ 1.92 and Debian 13) with `g++` for linking, then copies the statically linked binary into **`debian:trixie-slim`** (`libstdc++6`, `libgomp1`; ~185 MB image).
   - The prebuilt ONNX Runtime is statically linked, so no `.so` files are shipped. A `HEALTHCHECK` calls `GET /health`.
3. **GitHub Pages (Frontend):**
   - `.github/workflows/deploy-frontend.yml` builds `/frontend` with `trunk build --release --public-url "/<repo-name>/"` and deploys `frontend/dist/` via `upload-pages-artifact` + `deploy-pages` (no `gh-pages` branch). Auto-deploy on push is **disabled until launch**: the workflow is `workflow_dispatch`-only.
   - Repository Actions **variables** (not secrets): `BACKEND_URL=https://<hf-user>-<space-name>.hf.space` and optional `BACKEND_URL_FALLBACK=https://<mirror>-<space-name>.hf.space`. The workflow substitutes the `__BACKEND_URL__` / `__BACKEND_URL_FALLBACK__` placeholders in `frontend/index.html`.
   - Runtime override without rebuilding: `localStorage.setItem("boneage.backendUrls", "https://a.hf.space,https://b.hf.space")`.

---

## 7. Fallback & Resilience Matrix (Required)

| Layer | Preferred | Fallback |
| :--- | :--- | :--- |
| Preview rendering | WebGPU via `wgpu` (WGSL window/level) | Canvas2D + CSS filters when `navigator.gpu` is absent, no adapter/device, or surface failure |
| Compute | CUDA / DirectML / CoreML execution provider (opt-in compile features) | CPU execution provider, per session; never fails the request |
| Weight source | Local `MODEL_DIR` (development) | `MODEL_BASE_URLS` → `MODEL_REPO` → `MODEL_MIRROR_REPO` |
| Startup | Both sessions loaded | Serve `degraded` health, retry every 60 s, return `503` from `/predict` until ready |
| Client endpoint | Primary Space (meta tag) | Runtime `localStorage` override → fallback meta → localhost (dev) → same-origin `/api` proxy |
| GPU build on missing driver | GPU execution provider | Automatic CPU session rebuild with a warning log |

A GPU-only path with no fallback is a **release blocker**. The frontend must remain usable on browsers without WebGPU, and the backend must remain usable on the free CPU Space.

---

## 8. Agent Guardrails & Coding Rules
1. **Do Not Touch `/ml`:** Never run training scripts, modify `.ipynb`, or alter `.onnx` files in `/ml`.
2. **Zero Panics in Rust:** Never call `.unwrap()` or `.expect()` inside request handlers (`inference.rs`, `models.rs`, `main.rs`). Use `?` with the custom `AppError` enum implementing `axum::response::IntoResponse`.
3. **Stateless & HIPAA-Safe:** Process uploaded X-rays strictly in RAM (`Bytes` -> `DynamicImage`). Never write user images to disk or log patient data. Model weights are the only downloaded artifacts and are held in RAM.
4. **WASM Browser Bridge:** In `/frontend`, use `web-sys` (`File`/`Blob`, `FormData`, `fetch_with_request`) to bridge file selection and HTTP requests into the `wgpu` UI state. Do not add a JavaScript framework or reintroduce a Rune dependency.
5. **Fallbacks Are Contracts:** Keep the matrix in §7 intact when changing renderer, compute, model-source, or upload logic. Update `/health.device` to reflect the provider that actually committed.
6. **Contract Changes Are Joint:** Endpoint fields, status codes, preprocessing constants, thresholds and model filenames are frozen unless both owners agree. Follow the process in `CONTRIBUTING.md` §5.
7. **Ownership:** `backend/**` (including HF deployment) belongs to the backend owner; `frontend/**` and the Pages workflow belong to the frontend owner. Shared docs and contracts require co-review. See `CONTRIBUTING.md` §2.

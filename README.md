# Pediatric Bone Age AI

Two-stage pediatric skeletal maturity assessment, end to end in Rust: a locked
ONNX vision pipeline, an Axum inference API, and a WebGPU frontend compiled to
WebAssembly. Runs entirely on free infrastructure.

> **Status:** Phase 2 implemented and locally verified. Deployment to Hugging
> Face (models + Space) and GitHub Pages is pending. Research/education only —
> not a medical device.

![architecture](https://img.shields.io/badge/stack-Rust%20%C2%B7%20ONNX%20%C2%B7%20Axum%20%C2%B7%20wgpu%20%C2%B7%20WASM-4fd1c5)

## How it works

```text
 GitHub Pages (static)                     Hugging Face Space (free CPU)
 ┌──────────────────────────┐   HTTPS      ┌───────────────────────────────┐
 │ Rust + wasm-bindgen      │  multipart   │ Axum + ort                    │
 │  wgpu preview (WebGPU)   │ ───────────▶ │  YOLO26n hand detector        │
 │   └─ Canvas2D fallback   │ ◀─────────── │  → CLAHE ROI                  │
 │  upload + result UI      │    JSON      │  → ConvNeXt + FiLM + h-flip TTA│
 └──────────────────────────┘              └───────────────────────────────┘
        weights loaded in RAM from Hugging Face Model Hub (never baked in)
```

1. **Stage 1 — hand detection:** Ultralytics YOLO26n at `640×640`, with an
   out-of-distribution guardrail (confidence ≥ 0.85, ROI area ratio 0.10–0.95).
2. **Stage 2 — bone age regression:** ConvNeXt-Nano at `384×384` with sex
   conditioning, ImageNet normalization and horizontal-flip TTA.

## Verified benchmarks

| Metric | Result |
| :--- | :--- |
| Stage 1 detection mAP@50 | **98.35%** |
| Holdout MAE | **6.98 months** |
| Holdout RMSE | **10.74 months** |
| Within 6 / 12 months | **59.11% / 84.87%** |
| Male / female MAE | **6.76 / 7.23 months** |
| ONNX parity (max diff) | **0.000015 months** |

Trained on the RSNA Pediatric Bone Age dataset (12,611 radiographs). The ML
artifacts in [`ml/`](./ml) are frozen; see [`benchmark_report.json`](./ml/benchmark_report.json).

## Repository layout

```text
├── agent.md                 # Locked contracts, architecture, fallbacks, guardrails
├── CONTRIBUTING.md          # 2-person ownership split, workflow, deployment
├── backend/                 # Axum + ort inference API (Rust)
│   ├── src/{main,models,inference,clahe,error}.rs
│   ├── Dockerfile           # HF Space image (CPU default, GPU builds optional)
│   └── README.md            # API + Space deployment details
├── frontend/                # Trunk + wgpu WASM UI
│   ├── index.html
│   ├── Trunk.toml
│   └── src/{main,gpu,api}.rs
├── ml/                      # Frozen models, notebook, benchmark report
└── .github/workflows/deploy-frontend.yml
```

## Run it locally

Two terminals. Nothing is deployed, no Docker required.

### Prerequisites

- Rust **≥ 1.92** (`rustup toolchain install stable`)
- `wasm32-unknown-unknown` target and [Trunk](https://trunkrs.dev/)
- Model weights in `ml/` (or a Hugging Face Model repo, see below)

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
```

### Terminal 1 — inference API

```bash
cd backend
MODEL_DIR=../ml BIND_ADDR=127.0.0.1 PORT=7860 cargo run --release
```

Wait for `models loaded` in the log. Verify it:

```bash
curl http://127.0.0.1:7860/health
# {"device":"cpu","models_loaded":true,"status":"ok"}

curl -X POST http://127.0.0.1:7860/predict \
  -F "image=@hand.jpg" \
  -F "sex=male"
```

Weights are read from `../ml` by default. Point them elsewhere with
`MODEL_DIR=/path/to/weights`, or use the Hub:

```bash
MODEL_REPO=your-user/bone-age-onnx cargo run --release
```

### Terminal 2 — web UI

```bash
cd frontend
trunk serve
```

Trunk watches the Rust and HTML, rebuilds on save, and serves the app at
**http://127.0.0.1:8080**. On localhost it automatically calls the API at
`http://127.0.0.1:7860`.

If `trunk` is not on your `PATH` yet, install it once with
`cargo install --locked trunk`.

If you only want to serve an already-built bundle:

```bash
cd frontend
trunk build --release
cd dist && python3 -m http.server 8080 --bind 127.0.0.1
```

To stop either process, press `Ctrl+C` in its terminal.

For any other backend, set the meta tag in `index.html` or use the browser
console:

```js
localStorage.setItem("boneage.backendUrls", "https://your-space.hf.space");
location.reload();
```

Drop a hand radiograph, choose the patient's sex, and press **Assess bone age**.

### Tests

```bash
cd backend  && cargo test && cargo fmt --check
cd frontend && cargo fmt --check \
  && cargo check --target wasm32-unknown-unknown \
  && trunk build --release
```

## API

`POST /predict` — `multipart/form-data`, max 32 MB:

| Field | Value |
| :--- | :--- |
| `image` | PNG, JPG/JPEG or WebP |
| `sex` | `male` / `female` (case-insensitive) |

```json
{
  "bone_age_months": 134.5,
  "bone_age_years": 11.2,
  "hand_bbox_norm": [0.142, 0.085, 0.861, 0.934],
  "hand_confidence": 0.982,
  "inference_ms": 48.3
}
```

Errors are always `{"error": "<message>"}`: `400` invalid input or OOD
rejection, `503` models still loading, `500` runtime failure. Full details in
[`backend/README.md`](./backend/README.md) and [`agent.md` §5](./agent.md).

## GPU-first, never GPU-only

| Layer | Preferred | Fallback |
| :--- | :--- | :--- |
| Preview | WebGPU (`wgpu` + WGSL) | Canvas2D + CSS filters |
| Compute | CUDA / DirectML / CoreML EP | CPU EP (automatic) |
| Weights | local `MODEL_DIR` | `MODEL_BASE_URLS` → `MODEL_REPO` → `MODEL_MIRROR_REPO` |
| Startup | models loaded | `degraded` health + 60 s retry |
| Client | primary Space | runtime override → mirror Space → `/api` proxy |

Optional GPU backend builds (still fall back to CPU at runtime):

```bash
cargo build --release --features cuda       # Linux/NVIDIA
cargo build --release --features directml   # Windows
cargo build --release --features coreml     # macOS
```

## Deployment

### Hugging Face Model Hub

```bash
hf auth login
hf upload <user>/bone-age-onnx ml/yolo26n_hand.onnx yolo26n_hand.onnx
hf upload <user>/bone-age-onnx ml/bone_age_convnext.onnx bone_age_convnext.onnx
```

### Backend — Hugging Face Docker Space

Create a free Docker Space and push the contents of [`backend/`](./backend).
Set the Space variable `MODEL_REPO=<user>/bone-age-onnx` (optional
`MODEL_MIRROR_REPO`). `backend/README.md` carries the required YAML
frontmatter; the image is built by [`backend/Dockerfile`](./backend/Dockerfile).

### Frontend — GitHub Pages

1. Repository **Settings → Pages → Source: GitHub Actions**.
2. Repository **Settings → Variables → Actions**:
   - `BACKEND_URL=https://<user>-<space>.hf.space`
   - `BACKEND_URL_FALLBACK=https://<mirror>-<space>.hf.space` (optional)
3. Deployment is **manual-only for now**. When the backend is live, run
   **Deploy frontend to GitHub Pages** from the Actions tab. Automatic
   deployment on push is intentionally disabled until launch.

## Working on this repo

This is a two-person project with a file-level ownership split so work never
overlaps. Read [`CONTRIBUTING.md`](./CONTRIBUTING.md) before opening a PR:

- **Backend owner:** `backend/**`, model uploads, HF Space.
- **Frontend owner:** `frontend/**`, Pages workflow, UI/UX.
- **Shared:** `agent.md`, `CONTRIBUTING.md`, API contract (co-review required).

The API contract and ML preprocessing constants are frozen. `/ml` must not be
modified.

## Privacy & disclaimer

Radiographs are decoded and processed in RAM only — never written to disk, and
no patient data or filenames are logged. This project is for research and
education; it is not a diagnosis and must not replace a radiologist or clinical
judgement.

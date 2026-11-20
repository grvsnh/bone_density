---
title: Bone Age Rust Inference API
emoji: 🦴
colorFrom: teal
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Bone Age — Rust Inference API

Two-stage pediatric skeletal maturity inference over HTTPS:

1. **`yolo26n_hand.onnx`** — hand detection (640×640), mAP@50 98.35%, with an
   out-of-distribution guardrail.
2. **`bone_age_convnext.onnx`** — ConvNeXt-Nano regressor with FiLM sex
   conditioning (384×384), h-flip TTA. Holdout MAE **6.98 months**, RMSE
   **10.74 months**.

Exact tensor contracts and preprocessing parity live in
[`AGENTS.md` §4](../agent.md). This service is stateless: uploads are decoded
and processed entirely in RAM; nothing is written to disk and no patient
metadata is logged.

## API

### `GET /health`

```json
{ "status": "ok", "models_loaded": true, "device": "cpu" }
```

`status` is `"degraded"` while models are still loading (HTTP 200, so the
Space stays routable; `/predict` returns `503` until ready).

### `POST /predict` (`multipart/form-data`)

| Field   | Type   | Notes                              |
| :------ | :----- | :--------------------------------- |
| `image` | file   | PNG, JPG/JPEG or WebP, ≤ 32 MB     |
| `sex`   | string | `male` / `female` (case-insensitive) |

```json
{
  "bone_age_months": 134.5,
  "bone_age_years": 11.2,
  "hand_bbox_norm": [0.142, 0.085, 0.861, 0.934],
  "hand_confidence": 0.982,
  "inference_ms": 48.3
}
```

Errors are always `{"error": "<message>"}`:

- `400` — invalid image, missing/invalid sex, or OOD rejection
  (`No valid hand radiograph detected`).
- `503` — models not loaded yet (cold start / Hub outage); retry shortly.
- `500` — ONNX Runtime failure (details only in server logs).

```bash
curl -X POST "$SPACE_URL/predict" \
  -F "image=@hand.png" \
  -F "sex=male"
```

## Fallback design (GPU → CPU, Hub → mirror)

| Layer        | Preferred                         | Fallback                                                       |
| :----------- | :-------------------------------- | :------------------------------------------------------------- |
| Rendering    | WebGPU (frontend)                 | Canvas2D + CSS filters                                         |
| Compute      | CUDA / DirectML / CoreML EP       | CPU EP (automatic, per session; never fails the request)       |
| Weights      | local `MODEL_DIR` (dev only)      | `MODEL_BASE_URLS` → `MODEL_REPO` → `MODEL_MIRROR_REPO`          |
| Startup      | both models loaded                | serves degraded `/health`, retries every 60 s                  |
| Client calls | primary Space                     | fallback Space / runtime override in `localStorage`            |

A GPU build logs a warning and rebuilds the session with the CPU provider if
the driver or execution provider is unavailable. The default (and the free
Hugging Face CPU tier) is CPU-only.

## Configuration

All variables are optional except a model source (`MODEL_REPO` or
`MODEL_BASE_URLS`, unless the weights are present in `MODEL_DIR`).

| Variable             | Default                       | Purpose                              |
| :------------------- | :---------------------------- | :----------------------------------- |
| `MODEL_DIR`          | `../ml`                       | Local read-only weights directory    |
| `MODEL_REPO`         | —                             | HF Model Hub repo, e.g. `user/repo`  |
| `MODEL_MIRROR_REPO`  | —                             | Secondary repo if primary fails      |
| `MODEL_BASE_URLS`    | —                             | Comma-separated explicit weight bases |
| `MODEL_ALLOW_LOCAL`  | `true`                        | Set `false` in containers            |
| `ORT_INTRA_THREADS`  | logical CPUs (max 2 on Space) | ONNX Runtime thread count            |
| `PORT`               | `7860`                        | HTTP port (HF requirement)           |
| `BIND_ADDR`          | `0.0.0.0`                     | Bind address                         |
| `RUST_LOG`           | `info,...`                    | Log filter                           |

See [`.env.example`](./.env.example).

## Run locally

```bash
# from the repository root
cd backend
cargo run --release
# weights are read from ../ml by default; override with MODEL_DIR
```

Or with Docker (models downloaded from the Hub):

```bash
docker build -t bone-age-api .
docker run --rm -p 7860:7860 \
  -e MODEL_REPO=your-user/bone-age-onnx \
  bone-age-api
```

```bash
curl localhost:7860/health
curl -X POST localhost:7860/predict -F image=@ml/sample.png -F sex=female
```

## GPU build (optional)

```bash
cargo build --release --features cuda       # Linux/NVIDIA (needs CUDA runtime)
cargo build --release --features directml   # Windows
cargo build --release --features coreml     # macOS
```

The provided Dockerfile builds the CPU configuration used by the free Space.

## Deploy to Hugging Face Spaces

1. Create a **Docker** Space (free CPU basic: 2 vCPU, 16 GB RAM).
2. Push the contents of `backend/` as the Space repository (this README's
   frontmatter sets `sdk: docker` and `app_port: 7860`).
3. Upload both `.onnx` files to a public HF Model repo and set the Space
   variable `MODEL_REPO=<user>/bone-age-onnx` (plus optional
   `MODEL_MIRROR_REPO`).
4. Wait for the build, then check `GET /health` for `"models_loaded": true`.

The frontend expects the Space URL in `<meta name="bone-age-backend">`; CI
injects it from the `BACKEND_URL` repository variable (see
[`CONTRIBUTING.md`](../CONTRIBUTING.md)).

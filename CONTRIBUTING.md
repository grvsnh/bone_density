# Contributing to Bone Age AI

Two people build this project: one backend owner and one frontend owner. The
rules below exist so both can work in parallel without stepping on each other,
and so every change preserves the locked ML contracts in
[`agent.md`](./agent.md).

Read [`agent.md`](./agent.md) first. It is the source of truth for tensors,
preprocessing, the REST contract, deployment targets and guardrails.

---

## 1. Ground rules

1. **`/ml` is frozen.** Do not retrain, re-export, edit the notebook, or modify
   `.onnx` files. The only ML work is uploading the existing weights to the
   Hugging Face Model Hub (backend owner).
2. **The API contract is frozen.** `POST /predict` and `GET /health` request /
   response shapes, the OOD rule, TTA, CLAHE and normalization values are fixed.
   Any change to them is a **joint decision** (see §5), not a solo commit.
3. **Zero panics in request handlers.** Use `AppError` / `?`; no `.unwrap()` or
   `.expect()` in `backend/src/{main,inference,models}.rs` handlers.
4. **Stateless and private.** Images are processed in RAM only. Never write
   uploads to disk, never log filenames, patient names, or pixel data.
5. **Zero-cost hosting.** Free tiers only: HF Model Hub (weights), HF Docker
   Space (API), GitHub Pages (static frontend). No paid services, no cloud
   credits, no paid APIs.
6. **GPU is a preference, not a requirement.** Every GPU path must have a
   working CPU/software fallback. A user with no WebGPU must still get results.

---

## 2. Ownership map (no overlap)

| Area | Owner | Files / systems |
| :--- | :--- | :--- |
| **A — Backend & Inference** | Backend owner | `backend/**`, `backend/Dockerfile`, `backend/README.md` (HF Space), HF Model repo + HF Space settings, model uploads |
| **B — Frontend & Design** | Frontend owner | `frontend/**`, `frontend/index.html`, Trunk config, `.github/workflows/deploy-frontend.yml`, GitHub Pages settings, UI/UX copy |
| **Shared — contract & docs** | Both (co-review) | `agent.md`, `CONTRIBUTING.md`, `.gitignore`, API request/response shape, benchmark numbers |

Rules:

- **Do not edit files you do not own.** If a change is needed there, open an
  issue and tag the owner. Reviewing is welcome; committing is not.
- `.github/workflows/deploy-frontend.yml` belongs to B. If A needs a backend
  CI workflow, A adds a **separate** file (`.github/workflows/backend-*.yml`);
  never edit B's workflow.
- Deployment ownership is split the same way: A deploys the Space, B deploys
  Pages. Neither touches the other's dashboard.
- The HF Space repository is a mirror of `backend/`. A pushes it; nobody edits
  files directly in the Space UI.

### What each owner can ship without asking

**A (backend):** internal refactors in `backend/src`, performance work,
additional tests, Docker/runtime improvements, model-source fallbacks, GPU EP
support behind compile features, documentation inside `backend/`.

**B (frontend):** UI/layout/styling, accessibility, renderer fallbacks,
client-side upload/fallback logic, build config, Pages workflow, static assets.

**Both must agree before:** any change to endpoint paths, field names, error
messages/status codes, preprocessing constants, thresholds, model file names,
or the deployment topology.

---

## 3. Parallel workflow

Use short-lived branches from `main`:

```
feat/backend-<thing>      # A
feat/frontend-<thing>     # B
fix/<area>-<thing>
docs/<thing>
```

1. Pull `main` before starting. Rebase (do not merge `main` into a feature
   branch) and keep branches under a day or two old.
2. Keep PRs scoped to **one area**. If a change needs both areas, split it into
   two PRs: contract/stub first, implementation second.
3. Open the PR with:
   - what changed and why;
   - the exact command(s) you ran to verify;
   - screenshots for UI changes (light/dark not required; WebGPU **and**
     Canvas2D fallback screenshots for renderer work).
4. The other person reviews within one working day. The owner merges after
   approval; no self-merge of shared-contract changes.
5. Never force-push `main`, never rewrite published history, never push secrets.

### Contract-first coordination (the anti-overlap rule)

When a task touches both sides:

1. Write down the wire shape in the PR/issue **before** either side codes.
2. A lands the backend field/endpoint (with backward compatibility where
   possible); B consumes it in a separate PR.
3. Until A's change is deployed, B uses the existing shape. No "temporary"
   divergence on `main`.

### Definition of done

- `cargo check --all-targets` passes in `backend/`;
- `cargo check --target wasm32-unknown-unknown` passes in `frontend/`;
- `trunk build --release` succeeds for any frontend change;
- backend behavior change verified with `curl` (health + one prediction, or a
  documented mock image);
- renderer change verified with WebGPU available **and** with WebGPU disabled
  (`chrome://flags/#enable-unsafe-webgpu` off, or Firefox);
- no secrets, no patient data, no model binaries committed;
- docs updated where behavior changed.

---

## 4. Local development

### Prerequisites

- Rust stable ≥ 1.92 (the `ort` version requires edition 2024).
- `wasm32-unknown-unknown` target and [Trunk](https://trunkrs.dev/) for the
  frontend.
- Docker (optional, for the Space image).

```bash
rustup toolchain install stable
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
```

### Backend (owner A)

```bash
cd backend
cp .env.example .env        # optional; or export variables
cargo run --release         # reads weights from ../ml, serves :7860
```

The server tries `../ml` first, then `MODEL_BASE_URLS`, then `MODEL_REPO`, then
`MODEL_MIRROR_REPO`. If loading fails it still serves `/health` with
`models_loaded: false` and retries every 60 s.

```bash
curl localhost:7860/health
curl -X POST localhost:7860/predict -F image=@../ml/sample.png -F sex=male
```

GPU build (optional, still falls back to CPU):

```bash
cargo run --release --features cuda       # Linux/NVIDIA
cargo run --release --features directml   # Windows
cargo run --release --features coreml     # macOS
```

### Frontend (owner B)

```bash
cd frontend
trunk serve                 # http://127.0.0.1:8080
```

On localhost the app automatically points at `http://127.0.0.1:7860`. For a
deployed API, set the meta tag or, without rebuilding:

```js
localStorage.setItem(
  "boneage.backendUrls",
  "https://your-space.hf.space,https://backup-space.hf.space"
);
location.reload();
```

Production build:

```bash
trunk build --release --public-url "/<repo-name>/"
```

### Full-stack smoke test

```bash
# terminal 1
cd backend && cargo run --release

# terminal 2
cd frontend && trunk serve
```

Upload a hand radiograph, verify the bbox overlay, the result card, and repeat
with WebGPU disabled to confirm the Canvas2D fallback.

---

## 5. Changing the API contract

Required for any of: route path, field name/type, status code, error text, OOD
threshold, tensor shape, preprocessing constant.

1. Open an issue titled `contract: <change>` and describe both sides.
2. Keep it additive first: add a field, deploy, update the client, **then**
   remove the old field in a later PR.
3. A updates `agent.md` §5 and `backend/README.md`; B updates the client and
   `CONTRIBUTING.md` if the workflow changes.
4. Both approve the PR. Deploy backend before frontend.

---

## 6. Deployment responsibilities

### A — weights + Space

```bash
# once, from a machine with the weights
hf auth login
hf upload <user>/bone-age-onnx ../ml/yolo26n_hand.onnx yolo26n_hand.onnx
hf upload <user>/bone-age-onnx ../ml/bone_age_convnext.onnx bone_age_convnext.onnx
```

Then create a **Docker Space** (free CPU basic), push `backend/` as the Space
repo, and set Space variables:

- `MODEL_REPO=<user>/bone-age-onnx` (required)
- `MODEL_MIRROR_REPO=<backup>/bone-age-onnx` (optional fallback)
- leave `MODEL_DIR=/models` (empty in the container)

Verify: `curl https://<user>-<space>.hf.space/health` shows
`"models_loaded": true`.

### B — Pages

1. Repository **Settings → Pages → Source: GitHub Actions**.
2. Repository **Settings → Variables → Actions**:
   - `BACKEND_URL=https://<user>-<space>.hf.space`
   - `BACKEND_URL_FALLBACK=https://<backup>-<space>.hf.space` (optional)
3. Run **Deploy frontend to GitHub Pages** manually from the Actions tab.
   Automatic deployment on push is disabled until launch.
4. Verify the deployed page loads the WASM bundle and that a prediction reaches
   the Space (Network tab: `POST .../predict` → `200`).

If the Space is asleep, the first request can take ~30 s. The frontend retries
the fallback endpoint and then shows a "waking up" message — do not treat that
as a frontend bug.

---

## 7. Conventions

- Rust: `cargo fmt`, treat `cargo clippy -- -D warnings` as the goal, no new
  `unwrap`/`expect` in server handlers.
- TypeScript is not used; the frontend is Rust + `web-sys`, built by Trunk.
  The GPU preview talks to `wgpu` directly (the "Rune wgpu UI" layer in
  `AGENTS.md`); there is no JavaScript framework or Rune runtime dependency.
- Trunk owns wasm-bindgen; do not pin a separate `wasm-bindgen-cli` version
  that disagrees with `Cargo.lock`.
- Error responses stay `{"error": "..."}`; client-facing errors are actionable.
- Commit messages: imperative, one concern per commit
  (`backend: fall back to CPU when CUDA registration fails`).
- Never commit: `.env`, model weights (`.onnx`), `target/`, `frontend/dist/`.
- Do not add a third-party service without checking the free-tier constraint
  and asking the other owner.

---

## 8. Communication

- **Daily:** a short message with what you will touch today. If both need the
  same shared file, agree on the order first.
- **Blockers:** if the other side's deploy is required, say so immediately and
  label the issue `blocked`.
- **Weekly (15 min):** review open PRs, re-read `agent.md` changes, confirm the
  Space + Pages are healthy, and agree on the next milestone.
- **Labels:** `area/backend`, `area/frontend`, `area/contract`, `blocked`,
  `needs-review`.

When in doubt, prefer a smaller PR that touches fewer shared files. Two people
shipping steadily beat two people editing the same file.

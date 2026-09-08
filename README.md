# comfyui-dgx-spark

Docker container for running [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with NVIDIA CUDA 13.0 and GPU acceleration on NVIDIA DGX Spark.

**Project version: 0.1**

> **Which workflows can I run?** See [WORKFLOWS.md](WORKFLOWS.md) — every provisioned workflow, what it is for, the profile that installs it, and how long it takes.

> **Synthetic dataset / labeling?** See sibling [synth_annotations pipeline doc](../synth_annotations/docs/pipeline-generation-labeling.md) (storage map + roles) and [tools/synth_dataset/README.md](tools/synth_dataset/README.md) (CLI). Dataset-augmentation loop (workspace sandbox, no `raw/`): [data/README.md](data/README.md).

## About

**Disclaimer:** this is a strongly opinionated setup for a shared DGX Spark host. Adapted from [dr-vij/DomfyUI-DGX-Spark-Docker-opinionated](https://github.com/dr-vij/DomfyUI-DGX-Spark-Docker-opinionated).

This project provides a ready-to-use Docker infrastructure for running ComfyUI — a powerful node-based interface for Stable Diffusion and other generative models.

**This Docker setup was specifically designed for NVIDIA DGX Spark and ComfyUI.**

### Features

- **CUDA 13.0** — base image `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04`
- **Python 3.12** — modern Python version from Ubuntu 24.04
- **onnxruntime-gpu** — CUDA 13.0 wheel (prebuilt if present, else built from source)
- **Automatic dependency management** — installation and updates on each startup
- **Custom nodes support** — automatic cloning and updating from a list
- **Persistent storage** — models, caches, and data are preserved between restarts
- **Custom wheels** — self-built wheels for CUDA 13.0 / Python 3.12 / aarch64, reused across builds

### What is special here

Stock PyPI often lacks working GPU wheels for this stack (**CUDA 13.0 + Python 3.12 + Linux aarch64**). This image builds or reuses platform-specific wheels and installs them into the mounted venv at startup.

| Wheel | Why it exists |
| --- | --- |
| **flash-attn** / **flash-attn3** | Faster attention kernels; no reliable CUDA 13 / sm_121 PyPI wheel for Spark |
| **onnxruntime-gpu** | ONNX on CUDA; dependency installs often reintroduce CPU-only `onnxruntime`, so the entrypoint reinstalls the GPU wheel last |
| **sageattention** | Optional faster attention when `COMFY_CMDLINE_EXTRA` includes `--use-sage-attention` |
| **decord** | Video decoding for workflows that need it; no usable PyPI wheel for Python 3.12 |
| **comfy-aimdo** | Native `aimdo.so` for aarch64/CUDA 13 (PyPI can ship a stub). Used only if `FORCE_LOCAL_COMFY_AIMDO=true`; otherwise ComfyUI's requirements pin wins |

**Wheel flow**

```text
DGX-Spark-WheelsBuilder/Wheels/   →  build-time input (COPY into image as /opt/prebuilt-wheels)
Dockerfile /opt/<pkg>/*.whl       →  baked into the image (prebuilt if compatible, else compiled)
entrypoint.sh                     →  pip-installs into the venv, then backs up to SelfBuiltWheels/
SelfBuiltWheels/                  →  host backup mount (not auto-fed into the next build)
```

To skip a long compile on the next `docker compose build`, copy matching wheels from `SelfBuiltWheels/` into `DGX-Spark-WheelsBuilder/Wheels/` (same subdirs: `onnxruntime/`, `flash-attn/`, `flash-attn3/`, `sageattention/`), or rebuild just those with [`DGX-Spark-WheelsBuilder/`](DGX-Spark-WheelsBuilder/README.md). `decord` and `comfy-aimdo` are always built in the main Dockerfile today.

## Quick Start

### 1. Clone the repository

```bash
git clone --recursive https://github.com/Vythios-Intelligence/comfyui-dgx-spark.git
cd comfyui-dgx-spark
```

If the repository was already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

### 2. Create .env file

Copy the example env file and edit as needed:

```bash
cp .env.example .env
```

`.env.example` starts with:

```dotenv
UID=900
GID=1001
UPDATE_DEPS=true
DISABLE_ALL_CUSTOM_NODES=false
COMFY_DATA_ROOT=/srv/vythios/shared/comfy
#HF_TOKEN=hf_your_token_here
#COMFY_PORT=8188
#COMFY_HOST_BIND=127.0.0.1
#COMFY_SHM_SIZE=16g
#COMFY_ASSET_PROFILES=wananimate-preprocess
#COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ENABLED=true
#COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST=ComfyUI-WanVideoWrapper,ComfyUI-KJNodes,ComfyUI-WanAnimatePreprocess,ComfyUI-qwenmultiangle
#COMFY_NODE_BLACKLIST=ComfyUI-SAM3
```

Uncomment and set optional variables when you need them (for example `COMFY_ASSET_PROFILES`, `COMFY_NODE_BLACKLIST`, or `HF_TOKEN` for gated downloads).

**Parameters:**
- `UID` — user ID for the container process. Must be `900` to match the `comfy` passwd entry baked into the image (shared-host service account). Changing this without rebuilding the image for a different UID can break libraries that look up the process user (for example PyTorch via `getpwuid`).
- `GID` — group ID for the container process (shared group `vythios` is `1001`). Does not need to match a group inside the image.
- `UPDATE_DEPS` — update ComfyUI and custom nodes on each startup (`true`/`false`)
- `COMFY_DATA_ROOT` — host directory for models, user, input, output, and download caches (default: `/srv/vythios/shared/comfy`)
- `COMFY_PORT` — web interface port (default: `8188`)
- `COMFY_HOST_BIND` — host address Compose binds the port to (default: `127.0.0.1`; use `0.0.0.0` for LAN access)
- `COMFY_SHM_SIZE` — private `/dev/shm` size for the container (default: `16g`)
- `DISABLE_ALL_CUSTOM_NODES` — disable all custom nodes by default (`true`/`false`)
- `COMFY_ASSET_PROFILES` — comma-separated asset profiles to bootstrap inside the container; some profiles also expose the matching custom-node example workflows automatically
- `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ENABLED` — expose third-party `custom_nodes/*/example_workflows` templates in the UI (`true`/`false`)
- `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST` — comma-separated list of custom node folders whose example workflows remain visible and whose referenced assets should be bootstrapped at container startup
- `HF_TOKEN` — optional Hugging Face token; required for any gated asset profile
- `COMFY_NODE_WHITELIST` — comma-separated list of custom node folders to allow
- `COMFY_NODE_BLACKLIST` — comma-separated list of custom node folders to block

Note: `UPDATE_DEPS=true` forces dependency updates inside the container, but it does **not** update this repo. Pull the repo separately with `git pull`.

### 3. Create data directory and shared-host bootstrap

Create the host paths used by Compose:

```bash
mkdir -p "${COMFY_DATA_ROOT:-/srv/vythios/shared/comfy}"/{models,user,input,output,cache/{pip,huggingface,ultralytics}}
mkdir -p venv
```

`mkdir -p` is safe to re-run: it does not change ownership, mode, or ACLs on directories that already exist.

For the shared `vythios` setup (multiple users, one ComfyUI service), bootstrap a dedicated service account and collaborative permissions once:

```bash
# Host service account used by UID/GID in .env (skip if comfy already exists).
# The image also has a matching UID 900 passwd entry so name lookup works inside the container.
sudo useradd \
  --system \
  --uid 900 \
  --gid vythios \
  --create-home \
  --home-dir /var/lib/comfy \
  --shell /usr/sbin/nologin \
  --comment "ComfyUI service" \
  comfy

# Shared data root: setgid + sticky + default ACL for group vythios
DATA_ROOT="${COMFY_DATA_ROOT:-/srv/vythios/shared/comfy}"
sudo mkdir -p "${DATA_ROOT}"/{models,user,input,output,cache/{pip,huggingface,ultralytics}}
sudo chown -R root:vythios "${DATA_ROOT}"
sudo chmod -R 3775 "${DATA_ROOT}"
sudo setfacl -R -m g:vythios:rwx,d:g:vythios:rwx "${DATA_ROOT}"
```

Expected layout:

```text
/srv/vythios/shared/comfy/                 root:vythios  3775 + default ACL
├── models/
├── user/
├── input/
├── output/
└── cache/
    ├── pip/
    ├── huggingface/
    └── ultralytics/
```

- `3775` = owner/group rwx, other r-x, **setgid** (inherit group `vythios`) + **sticky** (users can only delete their own files)
- default ACL keeps new files group-writable even when umask would otherwise make them `644`
- checkout-local `venv/` (and `ComfyUI/` / `custom_nodes/` when `UPDATE_DEPS=true`) must also be writable by group `vythios`; the entrypoint sets `umask 002` so container-created files stay group-collaborative

Creating `/srv/vythios/shared/comfy` may require elevated privileges if you do not have write access to `/srv/vythios/shared`.

### 4. Build Docker image

```bash
docker compose build
```

> ⚠️ **Note:** The first build can take a long time (often 30+ minutes) when compatible wheels are missing under `DGX-Spark-WheelsBuilder/Wheels/` — onnxruntime-gpu, flash-attn, and sageattention then compile from source. Populate that directory (or copy from `SelfBuiltWheels/` after a successful run) to skip those compiles.

### 5. Start

```bash
docker compose up
```

After startup, ComfyUI listens on **http://127.0.0.1:8188** on the Spark host (Compose default bind). From your laptop, forward the port over SSH, then open the UI locally:

```bash
ssh -L 8188:127.0.0.1:8188 <user>@<spark-host>
```

Then open **http://localhost:8188** in your browser. Keep that SSH session open while using the UI.

First `docker compose up` can take a while (venv / torch / deps) before the UI responds.

### Stop

```bash
docker compose down
```

## Synthetic dataset and labeling

This checkout runs ComfyUI for **Qwen multiangle** generation and **SAM3** open-vocab labeling on DGX Spark. Staging COCO lives under the shared data root — not in git.

| Layer | Default path |
| --- | --- |
| This repo (code, nodes, CLI) | checkout root |
| Persistent Comfy data (`COMFY_DATA_ROOT`) | `/srv/vythios/shared/comfy` (`input/`, `output/synth_runs/`, `models/`, `user/workflows/`) |
| Isaac GT / inventory `count_gt` (sibling) | `/srv/vythios/shared/projects/gomez/isaac` + `/srv/vythios/shared/isaac` |
| Shared COCO contract | `/srv/vythios/shared/projects/gomez/synth_annotations` |

Primary CLI modes: `coco` (multiangle + label), `label`, `validate`, `render` (Isaac handoff). Synthetic inventory **ground truth** (RGB + masks + `count_gt`) comes from the sibling Isaac project.

- Pipeline / storage map: [../synth_annotations/docs/pipeline-generation-labeling.md](../synth_annotations/docs/pipeline-generation-labeling.md)
- Operator CLI guide: [tools/synth_dataset/README.md](tools/synth_dataset/README.md)
- Model profiles: [WORKFLOWS.md](WORKFLOWS.md)

## Custom Nodes Management

### Adding custom nodes

Edit the `custom_nodes/custom_nodes.txt` file, adding the git repository URL:

```
https://github.com/author/ComfyUI-CustomNode.git
```

On the next container startup, the node will be automatically cloned and its dependencies installed.

### Pre-installed custom nodes

The default configuration includes:

- **ComfyUI-Manager** — GUI for managing custom nodes
- **ComfyUI-AdvancedLivePortrait** — advanced Live Portrait
- **ComfyUI-Chord** — by Ubisoft
- **ComfyUI-GGUF** — GGUF models support
- **ComfyUI-Inspire-Pack** — useful nodes collection
- **ComfyUI-KJNodes** — additional nodes by kijai
- **ComfyUI-segment-anything-2** — SAM2 segmentation
- **ComfyUI_IPAdapter_plus** — IP-Adapter
- **comfyui_controlnet_aux** — ControlNet preprocessors
- And more...

### Disabling custom nodes

Comment out the line in `custom_nodes.txt` with `#`:

```
# https://github.com/author/ComfyUI-CustomNode.git
```

### What is in `custom_nodes` and how to add/remove

`custom_nodes/` mounts a directory with `custom_nodes.txt`; the repo list is read at container startup.  
Add: put a repo URL into `custom_nodes/custom_nodes.txt`.  
Remove: delete the line or comment it with `#`, then the repo will not be pulled on next start.

### Selective Custom Node Control (env API)

The container supports selective enabling/disabling of custom nodes via `.env`:

- `COMFY_NODE_WHITELIST` — load only listed node folders.
- `COMFY_NODE_BLACKLIST` — load all node folders except listed ones.
- `DISABLE_ALL_CUSTOM_NODES=true` — disable all custom nodes if whitelist/blacklist is not set.

Example blacklist (disable one problematic node, keep the rest):

```dotenv
DISABLE_ALL_CUSTOM_NODES=false
COMFY_NODE_BLACKLIST=ComfyUI-SAM3
```

Priority:
1. `COMFY_NODE_WHITELIST`
2. `COMFY_NODE_BLACKLIST`
3. `DISABLE_ALL_CUSTOM_NODES`

### Custom Node Example Workflows

The default container startup exposes a curated set of third-party example workflow families:

- `ComfyUI-WanVideoWrapper`
- `ComfyUI-KJNodes`
- `ComfyUI-WanAnimatePreprocess`
- `ComfyUI-qwenmultiangle`
- `ComfyUI-DGX-Spark-Templates` — this repo's own bundled workflows

`ComfyUI-DGX-Spark-Templates` is a stub node pack that exists purely to surface workflows this repo provisions but upstream does not ship a template for:

| Template | Why it is here |
| --- | --- |
| Text to Image (Krea 2 Turbo NVFP4) | NVFP4 variant of the bundled turbo template |
| Text to Image (Ideogram v4 NVFP4) | NVFP4 Ideogram 4 with the dual-model guider |
| Text to Image (Krea 2 RAW) | `krea-2-raw` ships a checkpoint no bundled workflow references (52 steps, cfg 1) |
| Text to Image (Krea 2 Turbo Style LoRA) | the nine `krea2_*` style LoRAs are otherwise never exercised |

When a module is present in `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST`, the container now bootstraps its referenced workflow assets during startup using the repo manifest, embedded workflow metadata, and the Hugging Face repo hints shipped with those example JSON files.

Upstream ComfyUI does not read the `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_*` variables yet. Until that feature lands upstream, the entrypoint applies `patches/comfyui/custom-node-example-workflow-gating.patch` to the mounted ComfyUI checkout at startup, together with the other patches in `patches/comfyui/` (each is skipped automatically when its content is already present in the checkout). If a patch does not apply, the container keeps stock ComfyUI behavior for that piece: for this one, every installed custom node's example workflows stay visible, and asset bootstrap still works.

Direct file downloads now leave `.part` files in place for resume and emit periodic size updates to the container log, so `docker logs comfyui` shows startup asset progress instead of looking silent on large pulls.

`COMFY_ASSET_PROFILES` is still the preferred high-level path for repo-owned bundles. Selecting a supported profile also exposes the matching example workflow set automatically.

For example, this profile bootstraps the HunyuanVideo + Leapfusion stack used by the KJNodes example workflow and exposes that example in the template browser:

```dotenv
COMFY_ASSET_PROFILES=leapfusion-hunyuanvideo-i2v
```

To hide all third-party example workflow sets again, set:

```dotenv
COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ENABLED=false
```

To replace the curated default set with your own selection, set:

```dotenv
COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST=ComfyUI-WanVideoWrapper,ComfyUI-KJNodes
```

To expose every third-party example workflow set regardless of profile selection, set:

```dotenv
COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ENABLED=true
```

and leave `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST` empty.

If you want a different explicit subset instead of the curated default, use:

```dotenv
COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST=ComfyUI-WanVideoWrapper,ComfyUI-KJNodes
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `UID` | User ID for running the container; must match the image `comfy` account (`900`) | `900` |
| `GID` | Group ID for running the container (`vythios`); host GID, no image passwd requirement | `1001` |
| `COMFY_DATA_ROOT` | Host root for models, user, input, output, and download caches | `/srv/vythios/shared/comfy` |
| `UPDATE_DEPS` | Update ComfyUI and custom nodes | `false` |
| `COMFY_PORT` | Web interface port | `8188` |
| `COMFY_SHM_SIZE` | Private shared-memory allocation for the container | `16g` |
| `DISABLE_ALL_CUSTOM_NODES` | Disable all custom nodes (fallback mode) | `true` |
| `COMFY_ASSET_PROFILES` | Comma-separated asset profiles to bootstrap; some profiles also expose the matching custom-node example workflows | — |
| `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ENABLED` | Enable the curated third-party example workflow set, or disable all third-party example workflows when set to `false` | `true` |
| `COMFY_CUSTOM_NODE_EXAMPLE_WORKFLOWS_ALLOWLIST` | Comma-separated custom node folders whose example workflows stay visible and trigger startup asset bootstrap | `ComfyUI-WanVideoWrapper,ComfyUI-KJNodes,ComfyUI-WanAnimatePreprocess,ComfyUI-qwenmultiangle` |
| `HF_TOKEN` | Hugging Face token used for gated model downloads | — |
| `COMFY_ASSET_MANIFEST_PATH` | Override path to the asset profile manifest inside the container | `/workspace/asset-profiles.json` |
| `WAN_PREPROCESS_VITPOSE_URL` | Override URL for `vitpose-l-wholebody.onnx` | built-in default |
| `WAN_PREPROCESS_YOLO_URL` | Override URL for `yolov10m.onnx` | built-in default |
| `COMFY_NODE_WHITELIST` | Comma-separated custom node folders to allow | — |
| `COMFY_NODE_BLACKLIST` | Comma-separated custom node folders to block | — |

### Volumes

| Container Path | Local Path | Description |
|----------------|------------|-------------|
| `/workspace/venv` | `./venv` | Python virtual environment (checkout-local) |
| `/workspace/pip_cache` | `${COMFY_DATA_ROOT}/cache/pip` | pip cache |
| `/workspace/cache/huggingface` | `${COMFY_DATA_ROOT}/cache/huggingface` | Hugging Face cache |
| `/workspace/cache/ultralytics` | `${COMFY_DATA_ROOT}/cache/ultralytics` | YOLO cache |
| `/workspace/ComfyUI` | `./ComfyUI` | ComfyUI source code |
| `/workspace/ComfyUI/custom_nodes` | `./custom_nodes` | Custom nodes |
| `/workspace/ComfyUI/models` | `${COMFY_DATA_ROOT}/models` | Models |
| `/workspace/ComfyUI/user` | `${COMFY_DATA_ROOT}/user` | User data |
| `/workspace/ComfyUI/input` | `${COMFY_DATA_ROOT}/input` | Input files |
| `/workspace/ComfyUI/output` | `${COMFY_DATA_ROOT}/output` | Output files |

### External data root

User data (models, input/output) and download caches are mounted from `COMFY_DATA_ROOT` (default: `/srv/vythios/shared/comfy`) so they do not live in git and can be shared across checkouts. The Python `venv` stays checkout-local because it is path-sensitive. Override `COMFY_DATA_ROOT` in `.env` if you want a different host path.

Recommended shared-host defaults:

| Item | Value |
|------|--------|
| Service account | `comfy` (`UID=900`) on the host and in the image passwd database |
| Primary group | `vythios` (`GID=1001`) on the host; compose runs as `900:1001` |
| Image `HOME` | `/var/lib/comfy` (set in the Dockerfile for the `comfy` user) |
| Data root mode | `3775` (`drwxrwsr-t`) owned `root:vythios` |
| ACL | `g:vythios:rwx` and `d:g:vythios:rwx` on the data root |
| Container umask | `002` (set in `entrypoint.sh`) |

See [Create data directory and shared-host bootstrap](#3-create-data-directory-and-shared-host-bootstrap) for the one-time setup commands.

The container uses a private `/dev/shm` allocation via `COMFY_SHM_SIZE` instead of `ipc: host`, following the same containment approach used in the main DGX Spark inference stack.

## Adding Models

Place models in the appropriate subdirectories of `${COMFY_DATA_ROOT}/models/`:

```
$COMFY_DATA_ROOT/models/
├── checkpoints/      # Main models (SD 1.5, SDXL, Flux, etc.)
├── loras/            # LoRA models
├── controlnet/       # ControlNet models
├── vae/              # VAE models
├── embeddings/       # Text embeddings
├── upscale_models/   # Upscale models
└── ...
```

### Asset Profiles

Startup can now resolve repo-managed asset profiles from `asset-profiles.json` inside the container. Profiles remain the main opt-in surface for both asset bootstrap and any matching custom-node example workflow exposure.

Current bundled profiles:

- `wananimate-preprocess` — downloads the helper detection assets used by the bundled WanAnimate preprocessing templates
- `ltx-2.0-*` and `ltx-2.3-*` — opt-in LTX workflow asset profiles for the explicitly bundled LTX templates
- `leapfusion-hunyuanvideo-i2v` — downloads the HunyuanVideo + Leapfusion assets and sample input expected by the KJNodes Leapfusion image-to-video example, then exposes that example workflow in the template browser
- `krea-2-turbo`, `krea-2-turbo-styleloras`, `krea-2-turbo-nvfp4`, `krea-2-raw` — opt-in Krea 2 text-to-image profiles (Turbo fp8 is the standard path; `-styleloras` adds the nine official style LoRAs, `-nvfp4` is the half-size Blackwell-optimized quant, `-raw` is the 52-step undistilled base). Krea 2 requires a ComfyUI checkout from 2026-06-22 or newer — newer than the currently pinned submodule commit — and all Krea 2 downloads are gated (see below)
- `ideogram-4`, `ideogram-4-nvfp4` — opt-in Ideogram 4 text-to-image profiles for the bundled `Text to Image (Ideogram v4)` blueprint. `ideogram-4` downloads exactly the fp8 files the blueprint references (two diffusion models — conditional and unconditional — plus the Qwen3-VL-8B text encoder and Flux 2 VAE, ~30GB); `ideogram-4-nvfp4` fetches the half-size nvfp4 quants instead, which requires switching the two model-loader selections in the blueprint by hand. Like Krea 2, Ideogram 4 needs a ComfyUI checkout newer than the pinned submodule commit, and most downloads are gated (see below)

Note: the LTX profile layer currently bootstraps the model assets referenced by the bundled templates. The two `LTX-2_*_Full_wLora` workflows still also expect the external `RES4LYF` custom node, which is not auto-added by the asset profile system.

The current profile system bootstraps model/helper assets and can expose matching third-party example workflows when the manifest explicitly maps them. If a workflow also depends on an extra custom node repository that is not already in `custom_nodes/custom_nodes.txt`, that node dependency still needs to be added separately.

The LTX 2.0 profiles keep the official upstream Google Gemma repo-snapshot layout expected by the bundled 2.0 example workflows. The LTX 2.3 profiles use the official `Comfy-Org/ltx-2` split text-encoder file and add the local alias expected by the bundled 2.3 example workflows.

The bundled LTX blueprints are aligned at container startup (via `patches/comfyui/ltx-blueprint-profile-alignment.patch`) so `Text to Video (LTX-2.3)` and `Image to Video (LTX-2.3)` default to the same checkpoint and LoRA filenames that the `ltx-2.3-*` asset profiles bootstrap. For direct `/prompt` execution, use the tracked API graph at `ComfyUI/tests/inference/graphs/ltx23_text_to_video_smoke.json` instead of the UI blueprint wrapper; it is the validated low-cost smoke path and expects `example.png` in `ComfyUI/input/`.

Bundled-template coverage is tracked in `ComfyUI/tests/inference/bundled_template_coverage.json` (installed at startup via `patches/comfyui/bundled-template-smoke-harness.patch`). That manifest scans the current `ComfyUI/blueprints` directory at runtime and applies per-template overrides for validated, blocked, smoke-enabled, and manual-prerequisite entries so new bundled templates do not silently fall out of coverage reporting.

List the current bundled-template coverage matrix from inside the container:

```bash
docker exec comfyui python /workspace/ComfyUI/tests/inference/run_bundled_template_smokes.py --list
```

Run every currently enabled container-only smoke path from inside the container:

```bash
docker exec comfyui python /workspace/ComfyUI/tests/inference/run_bundled_template_smokes.py
```

This runner executes only tracked direct `/prompt` graphs. Blueprints that do not yet have a companion API graph remain in the matrix as `todo` or `blocked` until a real smoke path is added.

Some bundled assets are gated on Hugging Face and will not download unless `HF_TOKEN` is set for an account that has accepted access to the corresponding repos. Public assets continue to bootstrap without a token.

Currently gated bundled assets:

- `google/gemma-3-12b-it-qat-q4_0-unquantized` — full snapshot used by `ltx-gemma3-snapshot-text-encoder`, which is required by `ltx-2.0-t2v-distilled`, `ltx-2.0-i2v-distilled`, `ltx-2.0-t2v-full`, `ltx-2.0-i2v-full`, `ltx-2.0-v2v-detailer`, `ltx-2.0-iclora-all-distilled`, and `ltx-2.0-iclora-all-distilled-ref0.5`
- `Lightricks/LTX-2.3-22b-IC-LoRA-HDR` — `ltx-2.3-22b-ic-lora-hdr-0.9.safetensors`, required by `ltx-2.3-iclora-hdr-distilled`
- `Lightricks/LTX-2.3-22b-IC-LoRA-LipDub` — `ltx-2.3-22b-ic-lora-lipdub-0.9.safetensors`, required by `ltx-2.3-iclora-lipdub-two-stage-distilled`
- `Comfy-Org/Krea-2` — every Krea 2 diffusion model, the Qwen3-VL-4B text encoder, and the style LoRAs used by all `krea-2-*` profiles (the Krea 2 Community License must be accepted on Hugging Face; the shared `qwen_image_vae.safetensors` comes from the ungated Qwen-Image repo instead)
- `Comfy-Org/Ideogram-4` — the conditional and unconditional Ideogram 4 diffusion models used by `ideogram-4` and `ideogram-4-nvfp4` (the Ideogram non-commercial model agreement must be accepted on Hugging Face)
- `Comfy-Org/flux2-dev` — `flux2-vae.safetensors`, required by both Ideogram 4 profiles (FLUX dev non-commercial license; the Qwen3-VL-8B text encoder comes from the ungated `Comfy-Org/Qwen3-VL` repo)

Hugging Face approval is per repo. A token that works for the official Gemma repo or the HDR LoRA can still be denied for LipDub until that specific repo access has been accepted.

### Automatic WanAnimate Detection Models

When `COMFY_ASSET_PROFILES=wananimate-preprocess`, startup will create the detection-model directories and download the default example-workflow assets if they are missing:

- `$COMFY_DATA_ROOT/models/detection/vitpose-l-wholebody.onnx`
- `$COMFY_DATA_ROOT/models/detection/onnx/yolov10m.onnx`
- `$COMFY_DATA_ROOT/models/sam2/sam2.1_hiera_base_plus.safetensors`

This keeps the bundled WanAnimate example workflows closer to turnkey on a fresh setup.

Unset `COMFY_ASSET_PROFILES` if you prefer to manage these model files manually.

### Verifying Profiles (smoke lanes)

Every asset profile has a smoke lane that loads a real bundled workflow, queues it and waits for the output — so "the models downloaded" is checked as "the workflow actually runs", not just "the files exist". The harness lives in `scripts/smoke/`:

| File | Purpose |
| --- | --- |
| `wf_smoke.py` | Converts a UI-format workflow (bundled template, blueprint or custom-node example) into an API prompt, expanding subgraphs, then queues it and waits |
| `run_lanes.py` | Runs lanes sequentially and writes an incremental report |
| `lanes.json` | Profile → workflow mapping; an optional third element is a per-lane model substitution map |
| `audit_refs.py` | Checks that every model a lane's workflow loads actually resolves on disk |
| `build_matrix.py` | Cross-checks profile files against the model references in every workflow |

Run it against the running container:

```bash
docker cp scripts/smoke/wf_smoke.py  comfyui:/tmp/wf_smoke.py
docker cp scripts/smoke/run_lanes.py comfyui:/tmp/run_lanes.py
docker cp scripts/smoke/lanes.json   comfyui:/tmp/lanes.json

# all lanes, or pass profile names to run a subset
docker exec comfyui python3 -u /tmp/run_lanes.py
docker exec comfyui python3 -u /tmp/run_lanes.py krea-2-turbo ideogram-4
```

Results land in `/tmp/lane_report.json` inside the container. Note that a lane passing only proves the graph executed — when a template is new or its sampler settings changed, look at the output image/video too.

A passing lane is not the same guarantee as a working template: the harness can satisfy a missing model from an inner-node default or a stub input, so run the audit as well. It checks that a user who provisions a profile and opens its workflow sees no missing models:

```bash
docker cp scripts/smoke/audit_refs.py comfyui:/tmp/audit_refs.py
docker exec comfyui python3 /tmp/audit_refs.py
```

All 35 profiles currently pass both checks.

### Clearing caches

```bash
DATA_ROOT="${COMFY_DATA_ROOT:-/srv/vythios/shared/comfy}"

# Clear pip cache
rm -rf "${DATA_ROOT}/cache/pip/"*

# Clear HuggingFace cache
rm -rf "${DATA_ROOT}/cache/huggingface/"*

# Clear Ultralytics cache
rm -rf "${DATA_ROOT}/cache/ultralytics/"*

# Full venv reinstall (checkout-local)
rm -rf venv/*
```

### How to wipe the environment

Minimal:

```bash
docker compose down
rm -rf venv/*
rm -rf "${COMFY_DATA_ROOT:-/srv/vythios/shared/comfy}/cache/"*
```

Fully (including downloaded models and user data):

```bash
rm -rf "${COMFY_DATA_ROOT:-/srv/vythios/shared/comfy}"/*
```

### PyTorch version pin in entrypoint

In `entrypoint.sh`, PyTorch is always installed from the CUDA 13.0 index:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

This is an intentional pin for DGX Spark; change the line in `entrypoint.sh` if you want a different version flow.

## Changelog

### 2026-03-07 — v0.1

- Added project versioning (`0.1`)
- Identified and documented regression source on latest ComfyUI stack: `ComfyUI-SAM3`
- Added env-based custom node control API:
  - `COMFY_NODE_WHITELIST`
  - `COMFY_NODE_BLACKLIST`
  - `DISABLE_ALL_CUSTOM_NODES`
- Finalized practical workaround: disable only `ComfyUI-SAM3` via blacklist

If you are on a recent ComfyUI build and get black images / hangs around `Requested to load WanVAE`:

1. Set in `.env`:
   - `DISABLE_ALL_CUSTOM_NODES=false`
   - `COMFY_NODE_BLACKLIST=ComfyUI-SAM3`
2. Restart container: `docker compose down && docker compose up`
3. Re-test the same workflow.

### 2026-02-23 — decord support for ComfyUI-RMBG / SAM3

- Built **decord** wheel from [source](https://github.com/dr-vij/decord) (forked with FFmpeg 7 fixes) with CUDA/NVDEC enabled — no pre-built wheel exists for Python 3.12
- Added decord wheel to `entrypoint.sh` (backup + install on startup, same as flash-attn and onnxruntime-gpu)
- Enabled `video` driver capability in `docker-compose.yml` so the container gets access to hardware video decoding
- Added `libopengl0` to fix a missing library warning

## License

This repo only provides configuration and Docker wiring (and I do not really care about that). ComfyUI has its own license — see [ComfyUI License](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE). All models have their own licenses. All wheels and third-party libraries have their own licenses as well — please check and comply with each upstream.

## Author

Vythios Intelligence — adapted from [dr-vij](https://github.com/dr-vij/DomfyUI-DGX-Spark-Docker-opinionated).

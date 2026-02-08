# AI Photo Generator (Local)

Flask + Vanilla JS application for local AI image generation using local model files.

## Features

- Automatically scans `models/` and `loras/`.
- Supports generation with `prompt` + optional `attachment` (img2img/reference).
- Supports an optional `negative_prompt` for both txt2img and img2img.
- Supports `width` / `height` and advanced generation parameters.
- Generates a unique `generation_id` for each run.
- Saves outputs under `outputs/<generation_id>/`.
- Appends metadata and output paths to `json/history.json` using atomic writes.
- Writes live progress state to `json/progress/<generation_id>.json` using atomic writes.
- Provides icon-only download/delete controls in the UI.
- Uses GPU when CUDA is available, otherwise falls back to CPU.
- LoRA loading requires `peft` (included in `requirements.txt`).

## Project Structure

```text
ai-photo-generator/
  app.py
  requirements.txt
  README.md
  /static
    index.html
    styles.css
    app.js
  /models
    (user models here)
  /loras
    (user LoRAs here)
  /outputs
    /<generation_id>
      output_001.png
      ...
  /json
    history.json
    /progress
      <generation_id>.json
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open:

- [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Model and LoRA Placement

### Model folder (`models/`)

Supported loading paths:

1. Diffusers directory format (recommended)
   - Example: `models/sd15/` (contains `model_index.json`, etc.)
2. Single-file model (`.safetensors`, `.ckpt`, `.pt`, `.bin`)
   - Example: `models/anything_v5.safetensors`

Note: Single-file loading support can vary by model type and diffusers version. Diffusers directory format is the most reliable option.

### LoRA folder (`loras/`)

- You can place a single-file LoRA (`.safetensors`, `.ckpt`, `.pt`, `.bin`) or a LoRA directory.
- The selected LoRA from UI is applied to the pipeline.
- If LoRA selection fails with a PEFT error, reinstall dependencies and restart:
  - `pip install -r requirements.txt`

## API Summary

- `GET /api/health`
- `GET /api/system`
- `GET /api/models`
- `GET /api/loras`
- `POST /api/generate` (`multipart/form-data`, async queue start)
- `GET /api/progress/<generation_id>`
- `GET /api/history`
- `DELETE /api/history/<generation_id>`
- `DELETE /api/history`
- `GET /api/download/<generation_id>/<filename>`
- `GET /outputs/<path:filename>`

## Progress Polling

- `POST /api/generate` returns quickly with `generation_id` and `status: queued`.
- The frontend polls `GET /api/progress/<generation_id>` every ~700ms.
- Progress state uses:
  - `status`: `queued | running | done | error`
  - `progress`: `0..100`
  - `message`: current stage text

## Negative Prompt

- The UI includes a `Negative Prompt` textarea.
- Backend accepts `negative_prompt` as an optional string.
- `negative_prompt` is sent to diffusers pipeline calls and saved in history.

## Scheduler Options

- The UI includes a `Scheduler` dropdown.
- Backend validates scheduler values and applies the selected scheduler per request.
- Supported values:
  - `Euler a`
  - `Euler`
  - `DPM++ 2M Karras` (default)
  - `DPM++ 3M SDE Exponential`
  - `DDIM`
  - `UniPC`

## Delete Endpoints

- `DELETE /api/history/<generation_id>`
  - Removes the history item.
  - Removes `outputs/<generation_id>/`.
  - Removes `json/progress/<generation_id>.json`.
  - Removes optional `json/history/<generation_id>.json` if present.
- `DELETE /api/history`
  - Clears `json/history.json`.
  - Removes all generation folders under `outputs/`.
  - Removes all files under `json/progress/`.

## Generate Validations

- `width` / `height`: `128` - `2048`, and must be divisible by `8`
- `num_images`: `1` - `8`
- `strength`: `0.0` - `1.0`

## Performance Note

- If CUDA is available, GPU is used.
- If CUDA is unavailable, generation runs on CPU and can be significantly slower.

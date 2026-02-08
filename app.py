from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

TORCH_IMPORT_ERROR: Optional[str] = None
DIFFUSERS_IMPORT_ERROR: Optional[str] = None
PEFT_IMPORT_ERROR: Optional[str] = None
PEFT_AVAILABLE = True

try:
    import torch
except Exception as exc:  # pragma: no cover - dependency/runtime specific
    torch = None
    TORCH_IMPORT_ERROR = str(exc)

try:
    from diffusers import (
        AutoPipelineForImage2Image,
        AutoPipelineForText2Image,
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
        StableDiffusionImg2ImgPipeline,
        StableDiffusionPipeline,
        UniPCMultistepScheduler,
    )
except Exception as exc:  # pragma: no cover - dependency/runtime specific
    AutoPipelineForImage2Image = None
    AutoPipelineForText2Image = None
    DDIMScheduler = None
    DPMSolverMultistepScheduler = None
    EulerAncestralDiscreteScheduler = None
    EulerDiscreteScheduler = None
    StableDiffusionImg2ImgPipeline = None
    StableDiffusionPipeline = None
    UniPCMultistepScheduler = None
    DIFFUSERS_IMPORT_ERROR = str(exc)

try:
    import peft  # type: ignore  # noqa: F401
except Exception as exc:  # pragma: no cover - dependency/runtime specific
    PEFT_AVAILABLE = False
    PEFT_IMPORT_ERROR = str(exc)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LORAS_DIR = BASE_DIR / "loras"
OUTPUTS_DIR = BASE_DIR / "outputs"
JSON_DIR = BASE_DIR / "json"
PROGRESS_DIR = JSON_DIR / "progress"
HISTORY_FILE = JSON_DIR / "history.json"

MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".bin"}
LORA_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".bin"}
MAX_NUM_IMAGES = 8
GENERATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UNEXPECTED_KWARG_PATTERN = re.compile(r"unexpected keyword argument ['\"]([^'\"]+)['\"]")

SCHEDULER_OPTIONS: Tuple[str, ...] = (
    "Euler a",
    "Euler",
    "DPM++ 2M Karras",
    "DPM++ 3M SDE Exponential",
    "DDIM",
    "UniPC",
)
SCHEDULER_DEFAULT = "DPM++ 2M Karras"

LANCZOS_RESAMPLE = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS

HISTORY_LOCK = threading.Lock()
PROGRESS_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()
GENERATION_LOCK = threading.Lock()

PIPELINE_CACHE: Dict[str, Dict[str, Any]] = {
    "txt2img": {"model_id": None, "pipe": None},
    "img2img": {"model_id": None, "pipe": None},
}

app = Flask(__name__, static_folder="static", static_url_path="/static")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _api_error(message: str, status_code: int = 400, details: Optional[str] = None):
    payload: Dict[str, Any] = {"error": message}
    if details:
        payload["details"] = details
    return jsonify(payload), status_code


def _ensure_directories() -> None:
    for path in (MODELS_DIR, LORAS_DIR, OUTPUTS_DIR, JSON_DIR, PROGRESS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    if not HISTORY_FILE.exists():
        _atomic_write_json(HISTORY_FILE, {"items": []})


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(
        prefix=f"{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _load_history() -> Dict[str, Any]:
    _ensure_directories()
    with HISTORY_LOCK:
        if not HISTORY_FILE.exists():
            return {"items": []}
        try:
            with HISTORY_FILE.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except json.JSONDecodeError:
            return {"items": []}

        if not isinstance(payload, dict):
            return {"items": []}
        items = payload.get("items")
        if not isinstance(items, list):
            payload["items"] = []
        return payload


def _append_history_item(item: Dict[str, Any]) -> None:
    with HISTORY_LOCK:
        payload = {"items": []}
        if HISTORY_FILE.exists():
            try:
                with HISTORY_FILE.open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
                    payload = loaded
            except json.JSONDecodeError:
                payload = {"items": []}

        payload["items"].insert(0, item)
        _atomic_write_json(HISTORY_FILE, payload)


def _remove_history_item(generation_id: str) -> None:
    with HISTORY_LOCK:
        payload = {"items": []}
        if HISTORY_FILE.exists():
            try:
                with HISTORY_FILE.open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
                    payload = loaded
            except json.JSONDecodeError:
                payload = {"items": []}

        filtered_items = [
            item
            for item in payload.get("items", [])
            if isinstance(item, dict) and item.get("generation_id") != generation_id
        ]
        _atomic_write_json(HISTORY_FILE, {"items": filtered_items})


def _clear_history_items() -> None:
    with HISTORY_LOCK:
        _atomic_write_json(HISTORY_FILE, {"items": []})


def _relative_path(path: Path) -> str:
    return path.relative_to(BASE_DIR).as_posix()


def _make_item_id(prefix: str, relative_path: str) -> str:
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:10]
    stem = Path(relative_path).stem
    normalized = "".join(ch.lower() if ch.isalnum() else "_" for ch in stem)
    normalized = "_".join(filter(None, normalized.split("_")))
    if not normalized:
        normalized = prefix
    return f"{prefix}_{normalized}_{digest}"


def _scan_models() -> List[Dict[str, Any]]:
    _ensure_directories()
    items: List[Dict[str, Any]] = []
    for entry in sorted(MODELS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        include = False
        item_format = "unknown"

        if entry.is_dir():
            include = True
            item_format = "diffusers_dir" if (entry / "model_index.json").exists() else "directory"
        elif entry.is_file() and entry.suffix.lower() in MODEL_EXTENSIONS:
            include = True
            item_format = "single_file"

        if not include:
            continue

        relative = _relative_path(entry)
        items.append(
            {
                "id": _make_item_id("model", relative),
                "name": entry.stem if entry.is_file() else entry.name,
                "path": relative,
                "format": item_format,
            }
        )
    return items


def _looks_like_lora_dir(path: Path) -> bool:
    common_files = (
        "adapter_config.json",
        "pytorch_lora_weights.bin",
        "pytorch_lora_weights.safetensors",
    )
    if any((path / file_name).exists() for file_name in common_files):
        return True

    for child in path.iterdir():
        if child.is_file() and child.suffix.lower() in LORA_EXTENSIONS:
            return True
    return False


def _scan_loras() -> List[Dict[str, Any]]:
    _ensure_directories()
    items: List[Dict[str, Any]] = []
    for entry in sorted(LORAS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        include = False
        item_format = "unknown"

        if entry.is_dir() and _looks_like_lora_dir(entry):
            include = True
            item_format = "lora_dir"
        elif entry.is_file() and entry.suffix.lower() in LORA_EXTENSIONS:
            include = True
            item_format = "single_file"

        if not include:
            continue

        relative = _relative_path(entry)
        items.append(
            {
                "id": _make_item_id("lora", relative),
                "name": entry.stem if entry.is_file() else entry.name,
                "path": relative,
                "format": item_format,
            }
        )
    return items


def _find_by_id(items: List[Dict[str, Any]], item_id: str) -> Optional[Dict[str, Any]]:
    for item in items:
        if item.get("id") == item_id:
            return item
    return None


def _is_safe_generation_id(generation_id: str) -> bool:
    return bool(GENERATION_ID_PATTERN.fullmatch(generation_id))


def _progress_file_path(generation_id: str) -> Path:
    return PROGRESS_DIR / f"{generation_id}.json"


def _history_item_file_path(generation_id: str) -> Path:
    return JSON_DIR / "history" / f"{generation_id}.json"


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except IsADirectoryError:
        shutil.rmtree(path, ignore_errors=True)


def _remove_generation_artifacts(generation_id: str) -> None:
    _remove_path(OUTPUTS_DIR / generation_id)
    _remove_path(_progress_file_path(generation_id))
    _remove_path(_history_item_file_path(generation_id))


def _remove_all_generation_artifacts() -> None:
    if OUTPUTS_DIR.exists():
        for child in OUTPUTS_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)

    if PROGRESS_DIR.exists():
        for child in PROGRESS_DIR.iterdir():
            _remove_path(child)

    history_dir = JSON_DIR / "history"
    if history_dir.exists():
        for child in history_dir.iterdir():
            _remove_path(child)


def _unknown_progress_payload(generation_id: str) -> Dict[str, Any]:
    return {
        "generation_id": generation_id,
        "status": "unknown",
        "progress": 0,
        "message": "No progress found.",
        "updated_at": _now_iso(),
    }


def _read_progress_payload(generation_id: str) -> Optional[Dict[str, Any]]:
    progress_path = _progress_file_path(generation_id)
    with PROGRESS_LOCK:
        if not progress_path.exists():
            return None
        try:
            with progress_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    return payload


def _short_message(message: str, max_len: int = 180) -> str:
    cleaned = (message or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 3]}..."


def _write_progress_state(generation_id: str, status: str, progress: int, message: str) -> None:
    payload = {
        "generation_id": generation_id,
        "status": status,
        "progress": int(max(0, min(100, progress))),
        "message": _short_message(message, 220),
        "updated_at": _now_iso(),
    }
    with PROGRESS_LOCK:
        _atomic_write_json(_progress_file_path(generation_id), payload)


def _mark_progress_error(generation_id: str, error: Exception) -> None:
    current = _read_progress_payload(generation_id) or {}
    current_progress = current.get("progress", 0)
    if not isinstance(current_progress, int):
        current_progress = 0
    _write_progress_state(
        generation_id,
        "error",
        current_progress,
        _short_message(str(error) or "Generation failed.", 220),
    )


def _device_name() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _generation_available() -> Tuple[bool, str]:
    if torch is None:
        return False, f"torch import failed: {TORCH_IMPORT_ERROR or 'unknown error'}"
    if DIFFUSERS_IMPORT_ERROR:
        return False, f"diffusers import failed: {DIFFUSERS_IMPORT_ERROR}"
    if AutoPipelineForText2Image is None and StableDiffusionPipeline is None:
        return False, "No text-to-image pipeline class is available."
    if AutoPipelineForImage2Image is None and StableDiffusionImg2ImgPipeline is None:
        return True, "text-to-image available, image-to-image fallback unavailable"
    return True, "ok"


def _parse_int(
    raw_value: Optional[str],
    field_name: str,
    default: Optional[int] = None,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    value: int
    if raw_value is None or str(raw_value).strip() == "":
        if default is None:
            raise ValueError(f"`{field_name}` is required.")
        value = default
    else:
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"`{field_name}` must be an integer.") from exc

    if minimum is not None and value < minimum:
        raise ValueError(f"`{field_name}` must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"`{field_name}` must be <= {maximum}.")
    return value


def _parse_float(
    raw_value: Optional[str],
    field_name: str,
    default: Optional[float] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    value: float
    if raw_value is None or str(raw_value).strip() == "":
        if default is None:
            raise ValueError(f"`{field_name}` is required.")
        value = default
    else:
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"`{field_name}` must be a number.") from exc

    if minimum is not None and value < minimum:
        raise ValueError(f"`{field_name}` must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"`{field_name}` must be <= {maximum}.")
    return value


def _save_attachment_image(file_storage, output_file: Path) -> None:
    try:
        file_storage.stream.seek(0)
        image = Image.open(file_storage.stream)
        image = image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("`attachment` must be a valid image file.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read `attachment`: {exc}") from exc

    image.save(output_file, format="PNG")


def _loader_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"local_files_only": True}
    if torch is not None:
        kwargs["torch_dtype"] = torch.float16 if _device_name() == "cuda" else torch.float32
    return kwargs


def _invoke_loader(loader, source: str, kwargs: Dict[str, Any]):
    # Some diffusers versions accept different loader keyword arguments.
    try:
        return loader(source, **kwargs)
    except TypeError:
        relaxed = dict(kwargs)
        relaxed.pop("local_files_only", None)
        try:
            return loader(source, **relaxed)
        except TypeError:
            relaxed.pop("torch_dtype", None)
            return loader(source, **relaxed)


def _build_loader_candidates(mode: str, model_path: Path):
    candidates = []
    if model_path.is_dir():
        if mode == "txt2img":
            if AutoPipelineForText2Image is not None:
                candidates.append(
                    ("AutoPipelineForText2Image.from_pretrained", AutoPipelineForText2Image.from_pretrained)
                )
            if StableDiffusionPipeline is not None:
                candidates.append(
                    ("StableDiffusionPipeline.from_pretrained", StableDiffusionPipeline.from_pretrained)
                )
        else:
            if AutoPipelineForImage2Image is not None:
                candidates.append(
                    ("AutoPipelineForImage2Image.from_pretrained", AutoPipelineForImage2Image.from_pretrained)
                )
            if StableDiffusionImg2ImgPipeline is not None:
                candidates.append(
                    (
                        "StableDiffusionImg2ImgPipeline.from_pretrained",
                        StableDiffusionImg2ImgPipeline.from_pretrained,
                    )
                )
    else:
        if mode == "txt2img":
            if AutoPipelineForText2Image is not None and hasattr(AutoPipelineForText2Image, "from_single_file"):
                candidates.append(
                    ("AutoPipelineForText2Image.from_single_file", AutoPipelineForText2Image.from_single_file)
                )
            if StableDiffusionPipeline is not None and hasattr(StableDiffusionPipeline, "from_single_file"):
                candidates.append(
                    ("StableDiffusionPipeline.from_single_file", StableDiffusionPipeline.from_single_file)
                )
        else:
            if AutoPipelineForImage2Image is not None and hasattr(AutoPipelineForImage2Image, "from_single_file"):
                candidates.append(
                    ("AutoPipelineForImage2Image.from_single_file", AutoPipelineForImage2Image.from_single_file)
                )
            if StableDiffusionImg2ImgPipeline is not None and hasattr(
                StableDiffusionImg2ImgPipeline, "from_single_file"
            ):
                candidates.append(
                    (
                        "StableDiffusionImg2ImgPipeline.from_single_file",
                        StableDiffusionImg2ImgPipeline.from_single_file,
                    )
                )
    return candidates


def _configure_pipeline(pipe: Any):
    device = _device_name()
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_attention_slicing"):
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
    return pipe


def _load_pipeline_for_model(model_path: Path, mode: str):
    kwargs = _loader_kwargs()
    errors: List[str] = []
    for label, loader in _build_loader_candidates(mode, model_path):
        try:
            loaded = _invoke_loader(loader, str(model_path), kwargs)
            return _configure_pipeline(loaded)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    errors_text = "; ".join(errors) if errors else "No compatible loaders were found."
    raise RuntimeError(f"Could not load model `{model_path.name}` for {mode}. {errors_text}")


def _cleanup_old_pipe(old_pipe: Any) -> None:
    if old_pipe is None:
        return
    try:
        if _device_name() == "cuda":
            old_pipe.to("cpu")
            if torch is not None:
                torch.cuda.empty_cache()
    except Exception:
        pass


def _get_cached_pipeline(model_item: Dict[str, Any], mode: str):
    if mode not in ("txt2img", "img2img"):
        raise ValueError("Invalid generation mode.")

    previous_pipe = None
    with PIPELINE_LOCK:
        slot = PIPELINE_CACHE[mode]
        if slot["model_id"] == model_item["id"] and slot["pipe"] is not None:
            return slot["pipe"]

        previous_pipe = slot["pipe"]
        model_path = BASE_DIR / model_item["path"]
        new_pipe = _load_pipeline_for_model(model_path, mode)
        PIPELINE_CACHE[mode] = {"model_id": model_item["id"], "pipe": new_pipe}

    _cleanup_old_pipe(previous_pipe)
    return PIPELINE_CACHE[mode]["pipe"]


def _unload_existing_lora(pipe: Any) -> None:
    if hasattr(pipe, "unload_lora_weights"):
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass


def _apply_lora(pipe: Any, lora_item: Optional[Dict[str, Any]]) -> None:
    _unload_existing_lora(pipe)
    if not lora_item:
        return
    if not PEFT_AVAILABLE:
        raise RuntimeError("LoRA support requires `peft`. Install dependencies and restart the app.")

    lora_path = BASE_DIR / lora_item["path"]
    if not lora_path.exists():
        raise RuntimeError(f"LoRA path does not exist: {lora_path}")

    adapter_name = "selected_lora"
    attempts: List[Tuple[str, Dict[str, Any]]] = []
    if lora_path.is_file():
        attempts.extend(
            [
                (str(lora_path.parent), {"weight_name": lora_path.name, "adapter_name": adapter_name}),
                (str(lora_path.parent), {"weight_name": lora_path.name}),
                (str(lora_path), {"adapter_name": adapter_name}),
                (str(lora_path), {}),
            ]
        )
    else:
        attempts.extend(
            [
                (str(lora_path), {"adapter_name": adapter_name}),
                (str(lora_path), {}),
            ]
        )

    last_error: Optional[Exception] = None
    loaded = False
    for source, kwargs in attempts:
        try:
            pipe.load_lora_weights(source, **kwargs)
            loaded = True
            break
        except TypeError:
            safe_kwargs = dict(kwargs)
            safe_kwargs.pop("adapter_name", None)
            try:
                pipe.load_lora_weights(source, **safe_kwargs)
                loaded = True
                break
            except Exception as exc:
                last_error = exc
        except Exception as exc:
            last_error = exc

    if not loaded:
        if last_error and "PEFT backend is required" in str(last_error):
            raise RuntimeError(
                "LoRA support requires the PEFT backend. Install `peft` and restart the app."
            ) from last_error
        raise RuntimeError(f"LoRA could not be loaded: {last_error}")

    # `set_adapters` is safer than hard fusing and easier to switch off.
    if hasattr(pipe, "set_adapters"):
        for candidate in (adapter_name, "default_0", "default"):
            try:
                pipe.set_adapters([candidate], adapter_weights=[1.0])
                return
            except Exception:
                try:
                    pipe.set_adapters([candidate])
                    return
                except Exception:
                    try:
                        pipe.set_adapters(candidate)
                        return
                    except Exception:
                        continue


def _make_generator(seed: int):
    if torch is None:
        return None
    return torch.Generator(device=_device_name()).manual_seed(seed)


def _next_generation_id() -> str:
    while True:
        generation_id = str(uuid.uuid4())
        candidate = OUTPUTS_DIR / generation_id
        if not candidate.exists():
            return generation_id


def _compute_generation_progress(completed_steps: int, total_steps: int) -> int:
    if total_steps <= 0:
        return 10
    bounded_completed = max(0, min(completed_steps, total_steps))
    progress = 10 + int((bounded_completed / total_steps) * 85)
    return max(10, min(95, progress))


def _scheduler_from_config_with_fallback(
    scheduler_cls: Any,
    scheduler_name: str,
    scheduler_config: Any,
    **kwargs: Any,
) -> Any:
    effective_kwargs = dict(kwargs)
    while True:
        try:
            return scheduler_cls.from_config(scheduler_config, **effective_kwargs)
        except TypeError as exc:
            match = UNEXPECTED_KWARG_PATTERN.search(str(exc))
            if not match:
                raise
            unsupported_arg = match.group(1)
            if unsupported_arg not in effective_kwargs:
                raise
            app.logger.warning(
                "Scheduler `%s`: unsupported argument `%s` in this diffusers version; applying fallback.",
                scheduler_name,
                unsupported_arg,
            )
            effective_kwargs.pop(unsupported_arg, None)


def _apply_scheduler(pipe: Any, scheduler_name: str) -> None:
    scheduler_config = pipe.scheduler.config

    if scheduler_name == "Euler a":
        if EulerAncestralDiscreteScheduler is None:
            raise RuntimeError("Euler Ancestral scheduler is unavailable in this diffusers build.")
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(scheduler_config)
        return

    if scheduler_name == "Euler":
        if EulerDiscreteScheduler is None:
            raise RuntimeError("Euler scheduler is unavailable in this diffusers build.")
        pipe.scheduler = EulerDiscreteScheduler.from_config(scheduler_config)
        return

    if scheduler_name == "DDIM":
        if DDIMScheduler is None:
            raise RuntimeError("DDIM scheduler is unavailable in this diffusers build.")
        pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
        return

    if scheduler_name == "UniPC":
        if UniPCMultistepScheduler is None:
            raise RuntimeError("UniPC scheduler is unavailable in this diffusers build.")
        pipe.scheduler = UniPCMultistepScheduler.from_config(scheduler_config)
        return

    if scheduler_name == "DPM++ 2M Karras":
        if DPMSolverMultistepScheduler is None:
            raise RuntimeError("DPM++ scheduler is unavailable in this diffusers build.")
        pipe.scheduler = _scheduler_from_config_with_fallback(
            DPMSolverMultistepScheduler,
            scheduler_name,
            scheduler_config,
            algorithm_type="dpmsolver++",
            solver_order=2,
            use_karras_sigmas=True,
        )
        return

    if scheduler_name == "DPM++ 3M SDE Exponential":
        if DPMSolverMultistepScheduler is None:
            raise RuntimeError("DPM++ scheduler is unavailable in this diffusers build.")
        pipe.scheduler = _scheduler_from_config_with_fallback(
            DPMSolverMultistepScheduler,
            scheduler_name,
            scheduler_config,
            algorithm_type="sde-dpmsolver++",
            solver_order=3,
            use_exponential_sigmas=True,
            use_karras_sigmas=False,
        )
        return

    raise RuntimeError(f"Unsupported scheduler: {scheduler_name}")


def _is_unexpected_kw_error(exc: TypeError, arg_name: str) -> bool:
    text = str(exc)
    return "unexpected keyword argument" in text and arg_name in text


def _invoke_pipeline_call(pipeline: Any, call_kwargs: Dict[str, Any]):
    try:
        return pipeline(**call_kwargs)
    except TypeError as exc:
        if _is_unexpected_kw_error(exc, "negative_prompt") and "negative_prompt" in call_kwargs:
            relaxed = dict(call_kwargs)
            relaxed.pop("negative_prompt", None)
            return pipeline(**relaxed)
        raise


def _call_pipeline_with_progress(
    pipeline: Any,
    mode: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    strength: float,
    generator: Any,
    input_image: Optional[Image.Image],
    progress_callback,
) -> Tuple[Any, bool]:
    base_kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "generator": generator,
    }

    if mode == "img2img":
        base_kwargs["image"] = input_image
        base_kwargs["strength"] = strength
    else:
        base_kwargs["width"] = width
        base_kwargs["height"] = height

    base_kwargs = {key: value for key, value in base_kwargs.items() if value is not None}

    def callback_on_step_end(_pipe, step_index, _timestep, callback_kwargs):
        progress_callback(step_index)
        return callback_kwargs

    try:
        kwargs = dict(base_kwargs)
        kwargs["callback_on_step_end"] = callback_on_step_end
        return _invoke_pipeline_call(pipeline, kwargs), True
    except TypeError as exc:
        if not _is_unexpected_kw_error(exc, "callback_on_step_end"):
            raise

    def legacy_callback(step_index, _timestep, _latents):
        progress_callback(step_index)

    try:
        kwargs = dict(base_kwargs)
        kwargs["callback"] = legacy_callback
        kwargs["callback_steps"] = 1
        return _invoke_pipeline_call(pipeline, kwargs), True
    except TypeError as exc:
        callback_unsupported = _is_unexpected_kw_error(exc, "callback") or _is_unexpected_kw_error(
            exc, "callback_steps"
        )
        if not callback_unsupported:
            raise

    return _invoke_pipeline_call(pipeline, base_kwargs), False


def _run_generation_task(task: Dict[str, Any]) -> None:
    generation_id = task["generation_id"]
    generation_dir = task["generation_dir"]
    model_item = task["model_item"]
    lora_item = task["lora_item"]
    scheduler_name = task["scheduler"]
    prompt = task["prompt"]
    negative_prompt = task["negative_prompt"]
    width = task["width"]
    height = task["height"]
    steps = task["steps"]
    guidance = task["guidance"]
    strength = task["strength"]
    num_images = task["num_images"]
    seed = task["seed"]
    created_at = task["created_at"]
    input_image_path = task["input_image_path"]
    input_image_url = task["input_image_url"]

    mode = "img2img" if input_image_path else "txt2img"
    outputs: List[str] = []

    try:
        _write_progress_state(generation_id, "running", 1, "Starting generation...")

        if mode == "img2img" and AutoPipelineForImage2Image is None and StableDiffusionImg2ImgPipeline is None:
            raise RuntimeError("img2img pipeline is unavailable in current diffusers version.")

        resized_input: Optional[Image.Image] = None
        if input_image_path:
            with Image.open(input_image_path) as source_image:
                resized_input = source_image.convert("RGB").resize((width, height), LANCZOS_RESAMPLE)

        with GENERATION_LOCK:
            _write_progress_state(generation_id, "running", 5, "Loading model...")
            pipeline = _get_cached_pipeline(model_item, mode)
            _write_progress_state(generation_id, "running", 7, f"Applying scheduler: {scheduler_name}...")
            _apply_scheduler(pipeline, scheduler_name)

            if lora_item:
                _write_progress_state(generation_id, "running", 10, "Applying LoRA...")
            else:
                _write_progress_state(generation_id, "running", 10, "Preparing generation...")
            _apply_lora(pipeline, lora_item)

            total_estimated_steps = max(1, num_images * steps)

            for index in range(num_images):
                image_number = index + 1
                image_seed = seed + index
                generator = _make_generator(image_seed)
                image_offset = index * steps

                _write_progress_state(
                    generation_id,
                    "running",
                    _compute_generation_progress(image_offset, total_estimated_steps),
                    f"Generating image {image_number}/{num_images}...",
                )

                def on_step(step_index: int, *, _image_number=image_number, _offset=image_offset):
                    try:
                        numeric_step = int(step_index)
                    except (TypeError, ValueError):
                        numeric_step = 0
                    bounded_step = max(0, min(steps - 1, numeric_step))
                    completed_steps = _offset + bounded_step + 1
                    progress_value = _compute_generation_progress(completed_steps, total_estimated_steps)
                    _write_progress_state(
                        generation_id,
                        "running",
                        progress_value,
                        f"Generating image {_image_number}/{num_images} (step {bounded_step + 1}/{steps})...",
                    )

                result, callback_used = _call_pipeline_with_progress(
                    pipeline=pipeline,
                    mode=mode,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    strength=strength,
                    generator=generator,
                    input_image=resized_input,
                    progress_callback=on_step,
                )

                if not callback_used:
                    completed_steps = (index + 1) * steps
                    _write_progress_state(
                        generation_id,
                        "running",
                        _compute_generation_progress(completed_steps, total_estimated_steps),
                        f"Generated image {image_number}/{num_images}.",
                    )

                image = result.images[0].convert("RGB")
                filename = f"output_{image_number:03d}.png"
                output_path = generation_dir / filename
                image.save(output_path, format="PNG")
                outputs.append(f"/outputs/{generation_id}/{filename}")

        _write_progress_state(generation_id, "running", 95, "Saving outputs...")
        history_item = {
            "generation_id": generation_id,
            "created_at": created_at,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model": {
                "id": model_item["id"],
                "name": model_item["name"],
            },
            "lora": {
                "id": lora_item["id"] if lora_item else None,
                "name": lora_item["name"] if lora_item else None,
            },
            "params": {
                "width": width,
                "height": height,
                "steps": steps,
                "guidance": guidance,
                "seed": seed,
                "num_images": num_images,
                "strength": strength,
                "scheduler": scheduler_name,
            },
            "input_image": input_image_url,
            "outputs": outputs,
        }
        _write_progress_state(generation_id, "running", 98, "Writing history...")
        _append_history_item(history_item)
        _write_progress_state(generation_id, "done", 100, "Completed")
    except Exception as exc:
        traceback.print_exc()
        _mark_progress_error(generation_id, exc)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True})


@app.get("/api/system")
def api_system():
    available, reason = _generation_available()
    return jsonify(
        {
            "ok": True,
            "device": _device_name(),
            "torch_version": getattr(torch, "__version__", None) if torch is not None else None,
            "generation_available": available,
            "detail": reason,
            "peft_available": PEFT_AVAILABLE,
            "peft_detail": PEFT_IMPORT_ERROR if not PEFT_AVAILABLE else "ok",
            "schedulers": list(SCHEDULER_OPTIONS),
        }
    )


@app.get("/api/models")
def api_models():
    return jsonify({"models": _scan_models()})


@app.get("/api/loras")
def api_loras():
    return jsonify({"loras": _scan_loras()})


@app.get("/api/history")
def api_history():
    return jsonify(_load_history())


@app.delete("/api/history/<generation_id>")
def api_delete_history_item(generation_id: str):
    _ensure_directories()
    if not _is_safe_generation_id(generation_id):
        return _api_error("Invalid generation_id.", 400)

    _remove_history_item(generation_id)
    _remove_generation_artifacts(generation_id)
    return jsonify({"ok": True, "deleted": generation_id})


@app.delete("/api/history")
def api_delete_all_history():
    _ensure_directories()
    _clear_history_items()
    _remove_all_generation_artifacts()
    return jsonify({"ok": True, "deleted_all": True})


@app.get("/api/progress/<generation_id>")
def api_progress(generation_id: str):
    _ensure_directories()
    if not _is_safe_generation_id(generation_id):
        return jsonify(_unknown_progress_payload(generation_id))

    payload = _read_progress_payload(generation_id)
    if payload is None:
        return jsonify(_unknown_progress_payload(generation_id))
    return jsonify(payload)


@app.post("/api/generate")
def api_generate():
    available, reason = _generation_available()
    if not available:
        return _api_error("Image generation stack is not available.", 500, reason)

    prompt = (request.form.get("prompt") or "").strip()
    if not prompt:
        return _api_error("`prompt` is required.", 400)

    negative_prompt = (request.form.get("negative_prompt") or "").strip()
    scheduler_name = (request.form.get("scheduler") or SCHEDULER_DEFAULT).strip() or SCHEDULER_DEFAULT
    if scheduler_name not in SCHEDULER_OPTIONS:
        return _api_error(
            "`scheduler` is invalid. Allowed values: " + ", ".join(SCHEDULER_OPTIONS),
            400,
        )

    model_id = (request.form.get("model_id") or "").strip()
    if not model_id:
        return _api_error("`model_id` is required.", 400)

    models = _scan_models()
    model_item = _find_by_id(models, model_id)
    if model_item is None:
        return _api_error("Selected model was not found.", 400)

    lora_id = (request.form.get("lora_id") or "").strip()
    lora_item = None
    if lora_id:
        loras = _scan_loras()
        lora_item = _find_by_id(loras, lora_id)
        if lora_item is None:
            return _api_error("Selected LoRA was not found.", 400)
        if not PEFT_AVAILABLE:
            return _api_error(
                "LoRA support requires `peft`. Run `pip install -r requirements.txt` and restart.",
                400,
                PEFT_IMPORT_ERROR,
            )

    try:
        width = _parse_int(request.form.get("width"), "width", default=512, minimum=128, maximum=2048)
        height = _parse_int(request.form.get("height"), "height", default=512, minimum=128, maximum=2048)
        steps = _parse_int(request.form.get("steps"), "steps", default=25, minimum=1, maximum=150)
        num_images = _parse_int(
            request.form.get("num_images"),
            "num_images",
            default=1,
            minimum=1,
            maximum=MAX_NUM_IMAGES,
        )
        guidance = _parse_float(request.form.get("guidance"), "guidance", default=7.5, minimum=0.0, maximum=30.0)
        strength = _parse_float(request.form.get("strength"), "strength", default=0.75, minimum=0.0, maximum=1.0)
    except ValueError as exc:
        return _api_error(str(exc), 400)

    if width % 8 != 0 or height % 8 != 0:
        return _api_error("`width` and `height` must be divisible by 8.", 400)

    seed_raw = request.form.get("seed")
    try:
        seed = _parse_int(seed_raw, "seed", default=random.randint(0, 2**31 - 1), minimum=0, maximum=2**31 - 1)
    except ValueError as exc:
        return _api_error(str(exc), 400)

    generation_id = _next_generation_id()
    generation_dir = OUTPUTS_DIR / generation_id
    generation_dir.mkdir(parents=True, exist_ok=False)
    created_at = _now_iso()

    attachment = request.files.get("attachment")
    input_image_path: Optional[Path] = None
    input_image_url: Optional[str] = None

    if attachment and attachment.filename:
        input_image_path = generation_dir / "input.png"
        try:
            _save_attachment_image(attachment, input_image_path)
            input_image_url = f"/outputs/{generation_id}/input.png"
        except ValueError as exc:
            return _api_error(str(exc), 400)

    if input_image_path and AutoPipelineForImage2Image is None and StableDiffusionImg2ImgPipeline is None:
        return _api_error("img2img pipeline is unavailable in current diffusers version.", 500)

    _write_progress_state(generation_id, "queued", 0, "Queued")

    task = {
        "generation_id": generation_id,
        "generation_dir": generation_dir,
        "created_at": created_at,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "model_item": model_item,
        "lora_item": lora_item,
        "scheduler": scheduler_name,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "num_images": num_images,
        "strength": strength,
        "input_image_path": input_image_path,
        "input_image_url": input_image_url,
    }

    worker = threading.Thread(target=_run_generation_task, args=(task,), daemon=True)
    worker.start()

    return (
        jsonify(
            {
                "generation_id": generation_id,
                "status": "queued",
                "outputs": [],
                "meta": {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "model_id": model_item["id"],
                    "lora_id": lora_item["id"] if lora_item else None,
                    "scheduler": scheduler_name,
                    "width": width,
                    "height": height,
                    "seed": seed,
                    "created_at": created_at,
                },
            }
        ),
        202,
    )


@app.get("/api/download/<generation_id>/<path:filename>")
def api_download(generation_id: str, filename: str):
    if not _is_safe_generation_id(generation_id):
        return _api_error("Invalid generation_id.", 400)

    safe_filename = Path(filename).name
    if safe_filename != filename:
        return _api_error("Invalid filename.", 400)

    generation_dir = OUTPUTS_DIR / generation_id
    target = generation_dir / safe_filename
    if not generation_dir.is_dir() or not target.is_file():
        return _api_error("File not found.", 404)

    return send_from_directory(generation_dir, safe_filename, as_attachment=True)


@app.get("/outputs/<path:filename>")
def serve_outputs(filename: str):
    return send_from_directory(OUTPUTS_DIR, filename)


if __name__ == "__main__":
    _ensure_directories()
    app.run(host="127.0.0.1", port=5000)

"""M1.4: evaluate the frozen PyTorch checkpoint on INTERNAL VALIDATION images only."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from experiments.severity_sweep import (make_blur_transform, make_downscale_transform,
                                        make_jpeg_transform)
from models.dual_stream_net import DualStreamNet
from utils.constants import CLASS_NAMES
from utils.dct_utils import image_to_dct, normalize_dct
from utils.transforms import normalize_rgb, resize_image, to_chw_tensor_array

from .common import LABELS, M1Error

EVALUATION_SPLIT = "val"  # deliberately not configurable
_FACTORIES = {"jpeg": make_jpeg_transform, "blur": make_blur_transform,
              "downscale": make_downscale_transform}


def make_transform(condition: dict):
    """Reuses the transforms behind the earlier severity sweep, so numbers are comparable."""
    if condition["type"] == "none":
        return lambda image: image
    return _FACTORIES[condition["type"]](condition["value"])


def preprocess(path: Path, transform, image_size: int):
    """Decode -> degrade at native resolution -> the same steps the backend runs."""
    with Image.open(path) as opened:
        image = transform(opened.convert("RGB"))
    array = np.array(resize_image(image, image_size))
    rgb = to_chw_tensor_array(normalize_rgb(array)).astype(np.float32)
    freq = to_chw_tensor_array(normalize_dct(image_to_dct(array))).astype(np.float32)
    return rgb, freq


def select_parity_records(records: list[dict], per_class: int) -> list[dict]:
    """Deterministic sample: evenly spaced over each class's path-sorted validation records."""
    chosen = []
    for label in LABELS:
        group = sorted((r for r in records if r["label"] == label), key=lambda r: r["relative_path"])
        count = min(per_class, len(group))
        chosen += [group[i * len(group) // count] for i in range(count)]
    return chosen


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")


def check_preprocessing_parity(data_dir: Path, records: list[dict], per_class: int,
                               image_size: int, repo_root: Path) -> dict:
    """Compare harness tensors with the training Dataset and the backend on a SAMPLE of val."""
    from data.dataset import DeepfakeDataset

    sample = select_parity_records(records, per_class)
    paths = [Path(data_dir) / r["relative_path"] for r in sample]
    identity = make_transform({"type": "none"})
    dataset = DeepfakeDataset(str(Path(data_dir) / EVALUATION_SPLIT), image_size=image_size,
                              train=False)
    positions = {p.resolve(): i for i, (p, _) in enumerate(dataset.samples)}
    try:
        sys.path.insert(0, str(repo_root / "backend"))
        from app.services.image_service import preprocess_for_model
        backend_error = None
    except Exception as error:  # noqa: BLE001 - reported, and the check fails
        preprocess_for_model, backend_error = None, f"{type(error).__name__}: {error}"

    worst = {"training_dataset": 0.0, "backend": 0.0}
    for path in paths:
        ours = preprocess(path, identity, image_size)
        rgb, freq, _ = dataset[positions[path.resolve()]]
        theirs = {"training_dataset": (rgb.numpy(), freq.numpy())}
        if preprocess_for_model is not None:
            with Image.open(path) as opened:
                rgb, freq = preprocess_for_model(np.array(opened.convert("RGB")), image_size)
            theirs["backend"] = (rgb.numpy(), freq.numpy())
        for name, tensors in theirs.items():
            worst[name] = max(worst[name], *map(_difference, ours, tensors))

    def outcome(name):
        return {"status": "identical" if worst[name] == 0.0 else "different",
                "max_abs_difference": worst[name]}

    result = {
        "scope": "sample only; not every image was compared",
        "images_checked": len(sample),
        "images_available": len(records),
        "checked_per_class": {label: sum(r["label"] == label for r in sample) for label in LABELS},
        "paths": [r["relative_path"] for r in sample],
        "training_dataset": outcome("training_dataset"),
        "backend": outcome("backend") if backend_error is None else
        {"status": f"not checked ({backend_error})", "max_abs_difference": None}}
    return result


def load_model(checkpoint: Path, config: dict, device: torch.device):
    config = copy.deepcopy(config)
    config["model"]["spatial_pretrained"] = False  # every weight comes from the checkpoint
    model = DualStreamNet.from_config(config)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict(model, data_dir: Path, records: list[dict], condition: dict, image_size: int,
            batch_size: int, device: torch.device) -> np.ndarray:
    """Return logits (N, 2) in the order of `records`."""
    if any(r["split"] != EVALUATION_SPLIT for r in records):
        raise M1Error("Refusing to run the model on a non-validation image.")
    transform = make_transform(condition)
    logits, started = [], time.perf_counter()
    for start in range(0, len(records), batch_size):
        batch = [preprocess(Path(data_dir) / r["relative_path"], transform, image_size)
                 for r in records[start:start + batch_size]]
        rgb = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
        freq = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
        with torch.inference_mode():
            logits.append(model(rgb, freq).cpu().numpy())
        done = start + len(batch)
        if (start // batch_size) % 10 == 0 or done == len(records):
            rate = done / (time.perf_counter() - started)
            print(f"  {condition['name']}: {done}/{len(records)} "
                  f"(about {(len(records) - done) / rate / 60:.1f} min left)", flush=True)
    return np.concatenate(logits).astype(np.float64)


def onnx_parity(onnx_path: Path, data_dir: Path, records: list[dict], torch_logits: np.ndarray,
                image_size: int) -> dict:
    """The deployed /predict/fast model, one image at a time, on unmodified val images."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    identity = make_transform({"type": "none"})
    worst, disagreements = 0.0, 0
    for record, reference in zip(records, torch_logits):
        rgb, freq = preprocess(Path(data_dir) / record["relative_path"], identity, image_size)
        output = session.run(None, {"rgb": rgb[None], "freq": freq[None]})[0][0]
        worst = max(worst, float(np.abs(output - reference).max()))
        disagreements += int((output[1] > output[0]) != (reference[1] > reference[0]))
    return {"images": len(records), "max_abs_logit_difference": worst,
            "decision_disagreements": disagreements}


def load_ml_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config["class_names"] != CLASS_NAMES or CLASS_NAMES != list(LABELS):
        raise M1Error("Class mapping in config, utils.constants and the harness disagree.")
    return config

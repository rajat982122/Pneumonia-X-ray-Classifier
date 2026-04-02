from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from flask import Flask, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename

from src.config import CLASS_NAMES
from src.dataset import build_eval_transform
from src.gradcam import generate_gradcam_overlay
from src.model import build_model

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
GENERATED_DIR = BASE_DIR / "static" / "generated"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "inference_log.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_resnet50_pneumonia.pth"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
MODEL: torch.nn.Module | None = None
MODEL_READY = False


def load_model_once() -> None:
    global MODEL, MODEL_READY

    model = build_model(pretrained=False)
    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        MODEL_READY = True
    else:
        MODEL_READY = False
    MODEL = model.to(DEVICE).eval()


def log_prediction(
    filename: str,
    top_prediction: str,
    confidence: float,
    probabilities: dict[str, float],
) -> None:
    file_exists = LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(
                [
                    "timestamp",
                    "filename",
                    "top_prediction",
                    "confidence",
                    "all_probabilities_json",
                ]
            )
        writer.writerow(
            [
                datetime.utcnow().isoformat(),
                filename,
                top_prediction,
                round(confidence, 4),
                json.dumps(probabilities),
            ]
        )


def predict_image(image_path: Path) -> tuple[list[dict[str, float]], str]:
    if MODEL is None or not MODEL_READY:
        raise RuntimeError(
            "Model checkpoint not found. Run the training step first so "
            "checkpoints/best_resnet50_pneumonia.pth exists."
        )

    transform = build_eval_transform()
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    probability_map = {
        label: float(probability) for label, probability in zip(CLASS_NAMES, probs)
    }
    ranked = sorted(probability_map.items(), key=lambda item: item[1], reverse=True)
    predictions = [{"label": label, "probability": round(score, 4)} for label, score in ranked]

    top_label = predictions[0]["label"]
    top_index = CLASS_NAMES.index(top_label)
    heatmap_name = f"{image_path.stem}_gradcam.jpg"
    heatmap_path = generate_gradcam_overlay(
        model=MODEL,
        image_path=image_path,
        class_index=top_index,
        output_path=GENERATED_DIR / heatmap_name,
        device=DEVICE,
    )

    log_prediction(
        filename=image_path.name,
        top_prediction=top_label,
        confidence=predictions[0]["probability"],
        probabilities=probability_map,
    )

    return predictions, heatmap_path.name


@app.route("/", methods=["GET"])
def index() -> str:
    return render_template("index.html", model_ready=MODEL_READY)


@app.route("/predict", methods=["POST"])
def predict() -> str:
    if "xray_image" not in request.files:
        return render_template("index.html", error="Please upload an X-ray image.", model_ready=MODEL_READY)

    uploaded_file = request.files["xray_image"]
    if uploaded_file.filename == "":
        return render_template("index.html", error="Please select a file.", model_ready=MODEL_READY)

    filename = secure_filename(uploaded_file.filename)
    save_path = UPLOAD_DIR / filename
    uploaded_file.save(save_path)

    try:
        predictions, heatmap_filename = predict_image(save_path)
    except RuntimeError as exc:
        return render_template("index.html", error=str(exc), model_ready=MODEL_READY)

    return render_template(
        "results.html",
        filename=filename,
        top_predictions=predictions,
        heatmap_filename=heatmap_filename,
    )


load_model_once()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

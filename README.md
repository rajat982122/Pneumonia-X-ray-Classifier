# Pneumonia X-ray Classifier

Simple deep learning project for classifying chest X-rays as `NORMAL` or `PNEUMONIA` using a pretrained ResNet-50 and showing a GradCAM heatmap in a Flask web app.

> This is an academic project. Do NOT use for actual clinical diagnosis.

## Demo
### Home Page
![Home Page](Ss1.png)

### Prediction Result
![Prediction Result](Ss2.png)

## What It Does
- Trains a ResNet-50 model on a chest X-ray pneumonia dataset
- Predicts `NORMAL` or `PNEUMONIA`
- Generates a GradCAM heatmap
- Lets you upload an X-ray in a simple Flask app
- Saves inference logs to `app/logs/inference_log.csv`

## Tech Stack
- Python
- PyTorch
- torchvision
- Flask
- OpenCV
- pytorch-grad-cam

## Project Structure
```text
chest-xray-medical-ai/
├── app/
├── checkpoints/
├── sample_images/
├── scripts/
├── src/
├── Ss1.png
├── Ss2.png
└── README.md
```

## Run
Paste this:

```bash
cd "/Users/a91982/Work/Resume Project/Fraud Detection System/chest-xray-medical-ai" && bash scripts/run_demo.sh
```

If port `5000` is busy, run:

```bash
cd "/Users/a91982/Work/Resume Project/Fraud Detection System/chest-xray-medical-ai"
source .venv/bin/activate
python -c "from app.app import app; app.run(host='0.0.0.0', port=5001, debug=True)"
```

Then open:
- `http://127.0.0.1:5000`
- or `http://127.0.0.1:5001`

## Training Result
- Test AUC: `0.9346`
- Test Accuracy: `0.8093`

Confusion Matrix:

```text
[[119, 115],
 [  4, 386]]
```

## Notes
- The big dataset archive is not included in the GitHub repo
- Model checkpoints are also ignored from Git
- Screenshots `Ss1.png` and `Ss2.png` are included in the README as demo images

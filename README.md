# Indian Sign Language Recognition System

Real-time word-level Indian Sign Language recognition using deep learning and computer vision.

---

## Overview

This system recognises Indian Sign Language gestures in real time using a fine-tuned ResNet-18 model. It supports 82 ISL word classes and runs directly through a webcam, with predictions served via a Flask REST API and displayed on a web interface.

Built to make communication more accessible for the hearing-impaired community.

---

## Demo

> 📹 **Demo video coming soon** — recording in progress.
> 
> To run it locally, follow the setup steps below.

---

## Results

| Metric | Value |
|---|---|
| Model | ResNet-18 (fine-tuned) |
| Classes | 82 ISL word classes |
| Training epochs | ~120 (with early stopping) |
| Accuracy | ~81% |
| Inference speed | Real-time (~2 FPS on CPU) |

### Training Curve

![Training Accuracy and Loss](training_curve.png)

> **How to add this:** Rename your graph image to `training_curve.png` and place it in the root of this repository.

---

## How It Works

1. **Data collection** — ISL gesture videos collected per class
2. **Frame extraction** — `video_to_frames.py` converts videos into image frames
3. **Preprocessing** — `data_preprocess.py` applies augmentation (flip, rotation, colour jitter) and splits data into train/val
4. **Training** — ResNet-18 pretrained on ImageNet, final layer replaced for 82-class classification, trained with Adam optimizer
5. **Inference** — Flask API receives webcam frames, runs model prediction, returns class label to the web frontend in real time

---

## Project Structure

```
├── app.py                  # Flask backend — REST API for inference
├── train.py                # Model training script
├── data_preprocess.py      # Augmentation and train/val split
├── video_to_frames.py      # Convert video dataset to frames
├── class_names.json        # 82 ISL class labels
├── Best_Model_.pth         # Trained model weights
├── requirements.txt        # Dependencies
└── Sign_language_frontend/ # Web UI (HTML, CSS, JS)
```

---

## Tech Stack

- **Deep Learning:** PyTorch, torchvision (ResNet-18)
- **Computer Vision:** OpenCV
- **Backend:** Flask (REST API)
- **Frontend:** HTML, CSS, JavaScript
- **Data:** Custom ISL video dataset, frame-extracted and augmented

---

## Setup & Run

### Prerequisites
- Python 3.8+
- Webcam
- GPU optional (CPU works for inference)

### Installation

```bash
git clone https://github.com/SArora2712/Indian-Sign-Language-recognition-by-WORD.git
cd Indian-Sign-Language-recognition-by-WORD
pip install -r requirements.txt
```

### Run the app

```bash
python app.py
```

Open your browser at `http://localhost:5000`, allow camera access, and click **Start Recognition**.

---

---

## Model Architecture

- Base: **ResNet-18** pretrained on ImageNet
- Final fully connected layer replaced: `512 → 82 classes`
- Regularisation: Batch normalisation + Dropout
- Optimiser: Adam (`lr=0.001`, weight decay enabled)
- Image size: 128×128
- Batch size: 64

---

## What I Learned

- How transfer learning dramatically reduces training time on custom datasets
- Building a full ML pipeline from raw video data to a deployed web app
- Handling class imbalance and augmentation strategies for gesture data
- Connecting a PyTorch model to a live REST API with Flask

---

## Future Improvements

- [ ] Deploy live on Hugging Face Spaces or Render
- [ ] Expand dataset to improve accuracy beyond 81%
- [ ] Add sentence-level ISL recognition (currently word-level only)
- [ ] Explore lightweight models (MobileNet) for mobile deployment

---

## Author

**Sukhman Arora**
B.Tech CSE, Amity University Punjab | 2027

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](www.linkedin.com/in/sukhman-arora-45b5272b6)
[![GitHub](https://img.shields.io/badge/GitHub-SArora2712-black?style=flat&logo=github)](https://github.com/SArora2712)

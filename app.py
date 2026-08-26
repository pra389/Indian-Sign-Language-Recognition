import os
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet34, ResNet34_Weights
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import io
import base64
import json


# --------------------------------------------------
# Flask App
# --------------------------------------------------

FRONTEND_FOLDER = "Sign_language_frontend"

app = Flask(
    __name__,
    static_url_path="",
    static_folder=FRONTEND_FOLDER
)

CORS(app)


# --------------------------------------------------
# Load Class Names
# --------------------------------------------------

with open("class_names.json") as f:
    class_names = json.load(f)


# --------------------------------------------------
# Load Trained Model
# --------------------------------------------------

def get_model(num_classes, model_path="Best_Model_.pth"):

    model = resnet34(weights=ResNet34_Weights.DEFAULT)

    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.5),
        torch.nn.Linear(
            model.fc.in_features,
            num_classes
        )
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu"
        )
    )

    model.eval()

    return model


# Load trained model
model = get_model(len(class_names))


# --------------------------------------------------
# Image Transformation
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Frontend Routes
# --------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(
        FRONTEND_FOLDER,
        "dashboard.html"
    )


@app.route("/dashboard")
def dashboard():
    return send_from_directory(
        FRONTEND_FOLDER,
        "dashboard.html"
    )


@app.route("/recognition")
def recognition():
    return send_from_directory(
        FRONTEND_FOLDER,
        "index.html"
    )


# --------------------------------------------------
# API Status
# --------------------------------------------------

@app.route("/api/status", methods=["GET"])
def status():

    return jsonify({
        "model_loaded": True,
        "num_classes": len(class_names)
    })


# --------------------------------------------------
# Prediction API
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.json["image_data"]

        image_data = base64.b64decode(
            data.split(",")[1]
        )

        image = Image.open(
            io.BytesIO(image_data)
        ).convert("RGB")

        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():

            outputs = model(img_tensor)

            probs = torch.softmax(
                outputs,
                dim=1
            )

            conf, pred = torch.max(
                probs,
                1
            )

        return jsonify({
            "prediction": class_names[pred.item()],
            "confidence": float(conf.item())
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# --------------------------------------------------
# Run Flask
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
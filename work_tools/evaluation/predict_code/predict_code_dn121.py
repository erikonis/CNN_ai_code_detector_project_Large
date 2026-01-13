from ctypes import ArgumentError
import torch
from torchvision import transforms
from PIL import Image
import sys
import torch.nn as nn
from torchvision.models import densenet121
from transformCodeToImage import code_to_image

"""
This script loads a trained and specified model, intakes the image and outputs a model's prediction.
It is designed to work with a binary classification model (e.g., human vs. ai).
Probability of 0 represents human prediction, and 1 represents AI.

Usage (in console):
python predict_image.py <model.pth> <code.java>
"""


def load_model(model_path, device):
    model = densenet121(weights=None)  # Do not use pretrained weights
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model.to(device)


def preprocess_image(image):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0)


def predict_code(model, device, code_path):
    dic = code_to_image(code_path)

    if dic["state"] == "bad":
        raise ArgumentError(
            "The height is too low for the image to be evaluated. The file must be at least 192B in size."
        )

    input_tensor = preprocess_image(dic["image"]).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
        pred = 1 if prob > 0.5 else 0
    return pred, prob


def main(model_path, code_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    pred, prob = predict_code(model, device, code_path)
    return pred, prob


if __name__ == "__main__":
    # Usage: python predict_single_image.py model.pth image.jpg
    model_path = sys.argv[1]
    code_path = sys.argv[2]
    pred, prob = main(model_path, code_path=code_path)
    print(f"Prediction: {pred} (probability: {prob:.4f})")
    print(f"(0 - Human, 1 - AI)")

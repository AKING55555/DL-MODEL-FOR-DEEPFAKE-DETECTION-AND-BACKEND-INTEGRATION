import torch
import os
from PIL import Image
from collections import defaultdict

from models.model import build_model
from datasets.transforms import test_transform

DEVICE = "cpu"

# Load model ONCE
model = build_model().to(DEVICE)
model.load_state_dict(
    torch.load("models/best_model.pth", map_location=DEVICE)
)
model.eval()

def predict_video(frames_dir, threshold=0.5):
    probs = []

    for img_name in os.listdir(frames_dir):
        img_path = os.path.join(frames_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = test_transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(image)
            prob_fake = torch.softmax(output, dim=1)[0][1].item()
            probs.append(prob_fake)

    mean_prob = sum(probs) / len(probs)
    label = "FAKE" if mean_prob >= threshold else "REAL"

    return {
        "prediction": label,
        "confidence": round(mean_prob, 3)
    }

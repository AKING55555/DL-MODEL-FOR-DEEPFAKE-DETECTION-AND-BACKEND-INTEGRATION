# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader

# from datasets.video_split import split_videos
# from datasets.frame_dataset import FrameDataset
# from datasets.transforms import train_transform
# from models.model import build_model
# from training.train_epoch import train_one_epoch

# DEVICE = "cpu"   # FORCE CPU FOR DEBUG

# print("🔹 Loading video split")
# train_videos, _, _ = split_videos("data/frames")

# print("🔹 Creating dataset")
# dataset = FrameDataset(train_videos, transform=train_transform)

# # 🔥 LIMIT DATASET HARD
# dataset.samples = dataset.samples[:8]
# print("🔹 Dataset size:", len(dataset))

# print("🔹 Creating DataLoader")
# loader = DataLoader(
#     dataset,
#     batch_size=2,
#     shuffle=False,
#     num_workers=0   # 🔥 CRITICAL FOR WINDOWS
# )

# print("🔹 Building model")
# model = build_model().to(DEVICE)

# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# print("🔹 Starting training smoke test")
# loss = train_one_epoch(model, loader, criterion, optimizer, DEVICE)

# print("✅ DONE. Loss:", loss)

"""
Smoke tests for Deepfake Detection Pipeline
Run: python testing.py
"""

import os
import shutil

print("\n==============================")
print("TESTING PIPELINE STARTED")
print("==============================\n")

# --------------------------------------------------
# TEST 2: Frame Extraction
# --------------------------------------------------
print("[TEST 2] Frame extraction")

from app.video_utils import extract_frames

SAMPLE_VIDEO = "sample.mp4"   # <-- PUT A SMALL VIDEO HERE
TEST_FRAMES_DIR = "test_frames"

if not os.path.exists(SAMPLE_VIDEO):
    print("❌ FAIL: sample.mp4 not found in project root")
    print("➡ Put a small video named sample.mp4 in root folder")
    exit(1)

# clean old frames
if os.path.exists(TEST_FRAMES_DIR):
    shutil.rmtree(TEST_FRAMES_DIR)

frames_dir = extract_frames(
    video_path=SAMPLE_VIDEO,
    output_dir=TEST_FRAMES_DIR,
    fps=1,
    max_frames=5
)

frames = os.listdir(frames_dir)
assert len(frames) > 0, "❌ FAIL: No frames extracted"

print(f"✅ PASS: Extracted {len(frames)} frames")

# --------------------------------------------------
# TEST 3: Single-frame inference
# --------------------------------------------------
print("\n[TEST 3] Single-frame inference")

from PIL import Image
import torch
from app.inference import model
from datasets.transforms import test_transform

img_path = os.path.join(frames_dir, frames[0])
image = Image.open(img_path).convert("RGB")
tensor = test_transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(tensor)
    prob_fake = torch.softmax(output, dim=1)[0][1].item()

assert 0.0 <= prob_fake <= 1.0, "❌ FAIL: Invalid probability"

print(f"✅ PASS: Fake probability = {prob_fake:.3f}")

# --------------------------------------------------
# TEST 4: Video-level inference (frames → decision)
# --------------------------------------------------
print("\n[TEST 4] Video-level inference")

from app.inference import predict_video

result = predict_video(frames_dir)

assert "prediction" in result and "confidence" in result, \
    "❌ FAIL: Invalid inference output"

print(f"✅ PASS: Prediction = {result['prediction']} | Confidence = {result['confidence']}")

# --------------------------------------------------
# TEST 5: Backend logic check (no server)
# --------------------------------------------------
print("\n[TEST 5] Backend inference logic")

assert result["prediction"] in ["REAL", "FAKE"], "❌ FAIL: Invalid class label"
assert 0.0 <= result["confidence"] <= 1.0, "❌ FAIL: Invalid confidence score"

print("✅ PASS: Backend logic valid")

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------
print("\nCleaning up test artifacts...")
shutil.rmtree(TEST_FRAMES_DIR)

print("\n==============================")
print("ALL TESTS PASSED 🎉")
print("==============================\n")



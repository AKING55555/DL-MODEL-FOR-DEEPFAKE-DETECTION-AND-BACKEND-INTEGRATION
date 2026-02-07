import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from app.video_utils import extract_frames
from app.inference import predict_video

app = FastAPI()

# CORS for React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # in production, restrict this
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
FRAME_DIR = "temp_frames"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAME_DIR, exist_ok=True)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    video_path = os.path.join(UPLOAD_DIR, f"{video_id}.mp4")

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    frames_path = extract_frames(
        video_path,
        output_dir=os.path.join(FRAME_DIR, video_id),
        fps=1,
        max_frames=20
    )

    result = predict_video(frames_path)
    return result

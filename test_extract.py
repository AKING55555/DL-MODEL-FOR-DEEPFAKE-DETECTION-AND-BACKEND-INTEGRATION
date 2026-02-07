import os
from preprocessing.extract_frames import extract_frames

# -------- PATH CONFIG --------
RAW_REAL_DIR = "data/raw/real"
RAW_FAKE_DIR = "data/raw/fake"

FRAME_REAL_DIR = "data/frames/real"
FRAME_FAKE_DIR = "data/frames/fake"

FPS_SAMPLE = 1
MAX_FRAMES = 30
# ----------------------------

def extract_from_folder(input_dir, output_dir):
    if not os.path.exists(input_dir):
        print(f"[SKIP] Folder does not exist: {input_dir}")
        return

    videos = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov"))
    ]

    if len(videos) == 0:
        print(f"[INFO] No videos found in {input_dir}")
        return

    for video in videos:
        video_path = os.path.join(input_dir, video)
        video_name = os.path.splitext(video)[0]
        output_path = os.path.join(output_dir, video_name)

        print(f"[EXTRACTING] {video_path}")
        extract_frames(
            video_path=video_path,
            output_dir=output_path,
            fps_sample=FPS_SAMPLE,
            max_frames=MAX_FRAMES
        )

if __name__ == "__main__":
    os.makedirs(FRAME_REAL_DIR, exist_ok=True)
    os.makedirs(FRAME_FAKE_DIR, exist_ok=True)

    print("=== Extracting REAL videos ===")
    extract_from_folder(RAW_REAL_DIR, FRAME_REAL_DIR)

    print("\n=== Extracting FAKE videos ===")
    extract_from_folder(RAW_FAKE_DIR, FRAME_FAKE_DIR)

    print("\n✅ Frame extraction completed.")

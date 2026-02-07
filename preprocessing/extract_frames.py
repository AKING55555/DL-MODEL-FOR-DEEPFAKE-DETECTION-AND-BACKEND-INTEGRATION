import cv2
import os

print("extract_frames loaded")

def extract_frames(
    video_path,
    output_dir,
    fps_sample=1,
    max_frames=30
):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    video_fps = int(cap.get(cv2.CAP_PROP_FPS))

    frame_interval = max(video_fps // fps_sample, 1)
    count, saved = 0, 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or saved >= max_frames:
            break

        if count % frame_interval == 0:
            frame_path = os.path.join(
                output_dir, f"frame_{saved:03d}.jpg"
            )
            cv2.imwrite(frame_path, frame)
            saved += 1

        count += 1

    cap.release()

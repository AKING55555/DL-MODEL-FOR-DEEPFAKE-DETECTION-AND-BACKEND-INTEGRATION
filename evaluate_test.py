import torch
from torch.utils.data import DataLoader

from datasets.video_split import split_videos
from datasets.frame_dataset import FrameDataset
from datasets.transforms import test_transform
from models.model import build_model
from training.validate import validate_video_level
from training.video_aggregate import aggregate_videos
from training.metrics import compute_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load test split
_, _, test_videos = split_videos("data/frames")

test_dataset = FrameDataset(test_videos, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32)

# Load trained model
model = build_model().to(DEVICE)
model.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE))
model.eval()

# Video-level validation
video_probs, video_labels = validate_video_level(
    model, test_loader, DEVICE
)

# Aggregate frame predictions → video predictions
y_true, y_pred = aggregate_videos(video_probs, video_labels, threshold=0.5)

# Compute metrics
metrics = compute_metrics(y_true, y_pred)

print("\n📊 VIDEO-LEVEL FINAL TEST RESULTS\n")
for k, v in metrics.items():
    print(k, ":\n", v)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.video_split import split_videos
from datasets.frame_dataset import FrameDataset
from datasets.transforms import train_transform, val_transform
from models.model import build_model
from training.train_epoch import train_one_epoch
from training.validate import validate
from training.metrics import compute_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 2
BATCH_SIZE = 4
LR = 1e-4
PATIENCE = 5
BEST_MODEL_PATH = "models/best_model.pth"

train_videos, val_videos, test_videos = split_videos("data/frames")

train_ds = FrameDataset(train_videos, transform=train_transform)
val_ds = FrameDataset(val_videos, transform=val_transform)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,      # 🔥 REQUIRED ON WINDOWS
    pin_memory=False
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    num_workers=0,
    pin_memory=False
)


model = build_model().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_f1 = -1
no_improve = 0

for epoch in range(EPOCHS):
    loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    y_true, y_pred = validate(model, val_loader, DEVICE)
    metrics = compute_metrics(y_true, y_pred)

    print(
        f"Epoch {epoch+1} | "
        f"Loss {loss:.4f} | "
        f"Acc {metrics['accuracy']:.4f} | "
        f"F1 {metrics['f1']:.4f}"
    )

    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        no_improve = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print("✅ Best model saved")
    else:
        no_improve += 1

    if no_improve >= PATIENCE:
        print("⏹ Early stopping")
        break

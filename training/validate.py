import torch
from collections import defaultdict

def validate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch_idx, (images, labels, _) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

            # 🔹 LOG EVERY 50 BATCHES
            if batch_idx % 50 == 0:
                print(f"   [Val] Batch {batch_idx}")

    return y_true, y_pred



def validate_video_level(model, loader, device):
    """
    Video-level validation (USED DURING FINAL EVALUATION)

    Returns:
        video_probs: dict {video_id: [frame_fake_probabilities]}
        video_labels: dict {video_id: label}
    """
    model.eval()

    video_probs = defaultdict(list)
    video_labels = {}

    with torch.no_grad():
        for images, labels, video_ids in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # fake-class probability

            for prob, label, vid in zip(probs, labels, video_ids):
                video_probs[vid].append(prob.item())
                video_labels[vid] = label.item()

    return video_probs, video_labels

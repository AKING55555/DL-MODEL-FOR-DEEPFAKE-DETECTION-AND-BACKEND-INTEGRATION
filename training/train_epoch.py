import torch

import torch

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch_idx, (images, labels, _) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # 🔹 LOG EVERY 50 BATCHES
        if batch_idx % 50 == 0:
            print(f"   [Train] Batch {batch_idx} | Loss {loss.item():.4f}")

    return total_loss / len(loader)

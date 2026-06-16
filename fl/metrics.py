from typing import Dict
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model, dataset, batch_size: int, device: str) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return {"test_loss": total_loss / max(total, 1), "test_accuracy": correct / max(total, 1)}

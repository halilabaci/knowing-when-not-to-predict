"""Common inference contract: raw logits, original dataset labels and IDs."""
import numpy as np
import torch
from src.models.resnet import build_model

def load_model(checkpoint_path, device="cpu"):
    """Checkpoint must contain a model_state_dict produced by build_model()."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()

@torch.inference_mode()
def predict_logits(model, dataloader, device="cpu"):
    """Each batch must be (images, labels, sample_ids), with numeric IDs."""
    model.eval()
    logits, labels, ids = [], [], []
    for images, targets, sample_ids in dataloader:
        logits.append(model(images.to(device)).float().cpu().numpy())
        labels.append(torch.as_tensor(targets).cpu().numpy())
        ids.append(torch.as_tensor(sample_ids).cpu().numpy())
    if not logits:
        raise ValueError("Empty dataloader.")
    return tuple(np.concatenate(parts, axis=0) for parts in (logits, labels, ids))

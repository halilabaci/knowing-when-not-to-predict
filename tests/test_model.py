import torch
from src.models.resnet import build_model
from src.common.inference import predict_logits

def test_model_and_inference():
    model = build_model().eval()
    images = torch.zeros(2, 3, 32, 32)
    labels = torch.tensor([0, 1])
    ids = torch.tensor([10, 11])
    z, y, i = predict_logits(model, [(images, labels, ids)])
    assert z.shape == (2, 10)
    assert y.tolist() == [0, 1]
    assert i.tolist() == [10, 11]

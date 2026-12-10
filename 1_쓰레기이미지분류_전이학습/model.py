import torch
from torch import nn
from torchvision import models

CLASSES = ['battery', 'biological', 'brown-glass', 'cardboard', 'clothes', 'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass']
CANDIDATES = {'ConvNeXt-Tiny': ('convnext_tiny', 'ConvNeXt_Tiny_Weights', 'IMAGENET1K_V1'), 'EfficientNet-B3': ('efficientnet_b3', 'EfficientNet_B3_Weights', 'IMAGENET1K_V1'), 'ViT-B/16': ('vit_b_16', 'ViT_B_16_Weights', 'IMAGENET1K_V1')}
MODEL_NAME = 'EfficientNet-B3'

def weights_for(name):
    _, enum, version = CANDIDATES[name]
    return getattr(getattr(models, enum), version)

def make_transfer_model(name, pretrained):
    builder = getattr(models, CANDIDATES[name][0])
    model = builder(weights=weights_for(name) if pretrained else None)
    if name == "ViT-B/16":
        if not pretrained:
            # ViT 입력 크기를 가중치의 공식 전처리와 맞춥니다.
            assert model.image_size == weights_for(name).transforms().crop_size[0]
        model.heads.head = nn.Linear(model.heads.head.in_features, len(CLASSES))
        return model, model.heads, nn.Sequential(*list(model.encoder.layers.children())[-2:], model.encoder.ln)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model, model.classifier, model.features[-2:]

def load_model(weights_path, device):
    net, _, _ = make_transfer_model(MODEL_NAME, pretrained=False)
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return net


def get_transform():
    return weights_for(MODEL_NAME).transforms()

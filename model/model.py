import torch.nn as nn
from .utils import *

def criar_modelo(
    backbone: str,
    num_classes: int,
    pretrained='DEFAULT',
    dropout_rate=0.2,
    trainable_blocks=3
):
    backbone = backbone.lower()

    if backbone == "mobilenet":
        model = models.mobilenet_v2(weights=pretrained)

        for param in model.parameters():
            param.requires_grad = False

        for param in model.features[-trainable_blocks:].parameters():
            param.requires_grad = True

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

        for param in model.classifier.parameters():
            param.requires_grad = True

    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=pretrained)

        for param in model.parameters():
            param.requires_grad = False

        for param in model.features[-trainable_blocks:].parameters():
            param.requires_grad = True

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

        for param in model.classifier.parameters():
            param.requires_grad = True

    else:
        raise ValueError("backbone deve ser 'mobilenet' ou 'efficientnet_b0'")

    return model

def carregar_modelo(backbone, num_classes, dataset_type, path_weights):

    model = criar_modelo(backbone, num_classes, pretrained=None) 

    try:
       model.load_state_dict(torch.load(path_weights, map_location=DEVICE, weights_only=True))
    except FileNotFoundError:
        print(f"ERRO: Arquivo {path_weights} não encontrado! Treine o modelo antes.")
        return None

    model.to(DEVICE)
    model.eval()
    return model
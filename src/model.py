
from segmentation_models_pytorch import Unet
import torch

from src import config


def build_model(encoder_name=config.ENCODER, encoder_weights=config.ENCODER_WEIGHTS):
    model = Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )
    return model


if __name__ == "__main__":
    model = build_model()
    model.eval()
    with torch.no_grad():
        output = model(torch.randn((2, 3, 256, 256)))
        print(output.shape)
        n_params = sum(p.numel() for p in model.parameters())
        print(n_params)

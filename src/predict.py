import torch
from torchvision.io import read_image, ImageReadMode, write_png
from src.train import get_device
from src.model import build_model
from src.dataset import pipeline
import src.config as config


def load_models(device):
    model_list = []
    for fold_idx in range(config.N_FOLDS):
        model = build_model()
        state_dict = torch.load(
            config.CHECKPOINT_DIR / f"fold_{fold_idx}.pt", map_location=device
        )
        model.to(device)
        model.load_state_dict(state_dict)
        model.eval()
        model_list.append(model)
    return model_list


def load_image(path):
    test_image = read_image(str(path), mode=ImageReadMode.RGB)
    image = pipeline(test_image)
    return image


@torch.no_grad()
def predict(models, image, device):
    image = image.unsqueeze(0)
    image = image.to(device)
    sum_prob = 0
    for model in models:
        sum_prob += torch.sigmoid(model(image))
    return (sum_prob / len(models)).squeeze(0)


def save_mask(prob, path, device):
    prob_bin = prob > 0.5
    mask = (prob_bin * 255).to(torch.uint8)
    mask = mask.to("cpu")
    write_png(mask, str(path))


def main():
    device = get_device()
    models = load_models(device)
    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    for image_path in sorted(config.TEST_DIR.glob("*.png")):
        image = load_image(image_path)
        pred = predict(models, image, device)
        save_mask(pred, config.PREDICTION_DIR / image_path.name, device)
        pred = pred > 0.5
        mean_pred = pred.to(torch.float32).mean().item()
        print(f"{image_path.name}: Dachanteil {mean_pred:.1%}")
        
if __name__=="__main__":
    main()
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config
from src.dataset import RoofDataset, get_image_mask_pairs, make_folds
from src.metrics import iou_score
from src.predict import load_image, load_models, predict
from src.train import get_device

OUTPUT_DIR = config.PREDICTION_DIR.parent  # outputs/


def denormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image.cpu()
    image = (image * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def show_overlay(ax, image, mask):
    ax.imshow(image)
    ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.5)


def plot_test_predictions(models, device):
    image_paths = sorted(config.TEST_DIR.glob("*.png"))
    n = len(image_paths)
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9), squeeze=False)

    for i, image_path in enumerate(image_paths):
        image = load_image(image_path)
        prob = predict(models, image, device)

        mask = (prob > 0.5).squeeze(0).cpu().numpy()
        image_show = denormalize(image)

        axes[0, i].imshow(image_show)
        axes[0, i].set_title(image_path.name)
        axes[1, i].imshow(mask, cmap="gray")
        axes[1, i].set_title(f"Vorhersage ({mask.mean():.1%} Dach)")
        show_overlay(axes[2, i], image_show, mask)
        axes[2, i].set_title("Overlay")

    for ax in axes.flat:
        ax.axis("off")

    fig.tight_layout()
    out_path = OUTPUT_DIR / "test_predictions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


@torch.no_grad()
def plot_val_examples(model, fold_idx, device):
    pairs = get_image_mask_pairs()
    _, val_pairs = make_folds(pairs)[fold_idx]
    dataset = RoofDataset(val_pairs)
    n = len(dataset)
    fig, axes = plt.subplots(4, n, figsize=(3 * n, 12), squeeze=False)

    for i in range(n):
        image, label = dataset[i]
        logits = model(image.unsqueeze(0).to(device))
        iou = iou_score(logits, label.unsqueeze(0).to(device))

        pred = (torch.sigmoid(logits) > 0.5).squeeze().cpu().numpy()
        label_show = label.squeeze().cpu().numpy()
        image_show = denormalize(image)

        axes[0, i].imshow(image_show)
        axes[0, i].set_title(val_pairs[i][0].name)
        axes[1, i].imshow(label_show, cmap="gray")
        axes[1, i].set_title("Label")
        axes[2, i].imshow(pred, cmap="gray")
        axes[2, i].set_title(f"Vorhersage (IoU {iou:.2f})")
        show_overlay(axes[3, i], image_show, pred)
        axes[3, i].set_title("Overlay")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(f"Validierung Fold {fold_idx}")
    fig.tight_layout()
    out_path = OUTPUT_DIR / f"val_fold{fold_idx}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


def main():
    device = get_device()
    models = load_models(device)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_test_predictions(models, device)

    for fold_idx in [1, 3]:  # schwächster und bester Fold
        plot_val_examples(models[fold_idx], fold_idx, device)


if __name__ == "__main__":
    main()
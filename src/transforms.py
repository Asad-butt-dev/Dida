from torchvision.transforms import v2
import matplotlib.pyplot as plt
import torch

def get_train_transform():

    return v2.Compose(
        [
            v2.RandomHorizontalFlip(0.5),
            v2.RandomVerticalFlip(0.5),
            v2.RandomChoice(
                [
                    v2.RandomRotation(degrees=(0, 0)),
                    v2.RandomRotation(degrees=(90, 90)),
                    v2.RandomRotation(degrees=(180, 180)),
                    v2.RandomRotation(degrees=(270, 270)),
                ]
            ),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    )


def get_val_transform():
    return None


if __name__ == "__main__":
    from src.dataset import get_image_mask_pairs, RoofDataset

    pairs = get_image_mask_pairs()
    dataset = RoofDataset(pairs, transform=get_train_transform())
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))  # 1 Zeile, 2 Spalten
    for i in range(5):
        image, mask = dataset[0]
        print("img_shape:" + str(image.shape) + "label_shape" + str(mask.shape))
        print(mask.unique())
        print(mask.mean())
        image_show = (image * std + mean).clamp(0, 1).permute(1, 2, 0)
        mask_show = mask.squeeze(0)
        axes[0, i].imshow(image_show)
        axes[0, i].set_title(f"Bild {i}")
        axes[1, i].imshow(mask_show, cmap="gray")
        axes[1, i].set_title(f"Maske {i}")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("outputs/argumentation.png", dpi=150)
    plt.show()
    

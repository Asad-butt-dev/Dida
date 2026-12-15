import torch
import random
import torchvision
from statistics import mean, stdev
from torch.utils.data import DataLoader
from src import config
from src.dataset import get_image_mask_pairs, make_folds, RoofDataset
from src.transforms import get_train_transform
from src.model import build_model
from src.losses import BCEDiceLoss
from src.metrics import dice_score, iou_score


def get_device():
    if torch.cuda.is_available():
        name = "cuda"
    elif torch.backends.mps.is_available():
        name = "mps"
    else:
        name = "cpu"
    return torch.device(name)


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    sum_loss = 0
    model.train()
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        sum_loss += loss.item()
        optimizer.step()
    return sum_loss / len(loader)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    sum_loss = 0
    sum_dice = 0
    sum_iou = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            sum_loss += loss_fn(logits, labels).item()
            sum_dice += dice_score(logits, labels)
            sum_iou += iou_score(logits, labels)
    return (sum_loss / len(loader), sum_dice / len(loader), sum_iou / len(loader))


def train_fold(fold_idx, train_pairs, val_pairs, device):
    model = build_model()
    loss_fn = BCEDiceLoss()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    train_set = RoofDataset(pairs=train_pairs, transform=get_train_transform())
    val_set = RoofDataset(pairs=val_pairs)
    train_loader = DataLoader(train_set, config.BATCH_SIZE, True)
    val_loader = DataLoader(val_set, len(val_set), False)
    best_iou, best_dice = -1, -1
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    for epoch in range(config.EPOCHS):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, dice, iou = evaluate(model, val_loader, loss_fn, device)
        print(
            f"Fold {fold_idx} | Epoche {epoch + 1} | train {train_loss:.4f} | val {val_loss:.4f} | dice {dice:.4f} | iou {iou:.4f}"
        )
        if best_iou < iou:
            best_iou = iou
            best_dice = dice
            torch.save(
                model.state_dict(), config.CHECKPOINT_DIR / f"fold_{fold_idx}.pt"
            )
    return (best_dice, best_iou)


def main():
    set_seed(config.SEED)
    pairs = get_image_mask_pairs()
    pairs_nfolds = make_folds(pairs)
    device = get_device()
    print(device)
    dice_scores = []
    iou_scores = []
    for fold_idx, (train_pairs, val_pairs) in enumerate(pairs_nfolds):
        dice, iou = train_fold(fold_idx, train_pairs, val_pairs, device)
        dice_scores.append(dice)
        iou_scores.append(iou)
    for fold_idx, (dice, iou) in enumerate(zip(dice_scores, iou_scores)):
        print("Fold:" + str(fold_idx) + " Dice:" + str(dice) + " IoU:" + str(iou))
    dice_mean = mean(dice_scores)
    iou_mean = mean(iou_scores)
    dice_std = stdev(dice_scores)
    iou_std = stdev(iou_scores)
    print(f"Dice: {dice_mean:.4f} ± {dice_std:.4f}")
    print(f"IoU: {iou_mean:.4f} ± {iou_std:.4f}")


if __name__ == "__main__":
    main()

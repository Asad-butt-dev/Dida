from torch import nn
import torch


class BCEDiceLose(nn.Module):
    def __init__(self, bce_weight=0.5, eps=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.eps = eps

    def dice_loss(self, logits, targets):
        probabilities = torch.sigmoid(logits)
        intersection = (probabilities * targets).sum(dim=(1, 2, 3))
        sum_pred = probabilities.sum(dim=(1, 2, 3))
        sum_mask = targets.sum(dim=(1, 2, 3))
        dice = ((2 * intersection + self.eps) / (sum_pred + sum_mask + self.eps)).mean(
            dim=0
        )
        return 1 - dice

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.bce_weight * bce + (1 - self.bce_weight) * dice

if __name__ == "__main__":
        mask = torch.zeros((2, 1, 256, 256))
        mask[..., :128] = 1
        loss=BCEDiceLose()
        logits_1 = (mask * 2 - 1) * 10
        logits_2 = -(mask * 2 -1) * 10
        logits_3 = mask * 0
        print(loss(logits_1,mask))
        print(loss(logits_2,mask))
        print(loss(logits_3,mask))

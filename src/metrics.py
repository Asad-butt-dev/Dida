import torch


def binarize(logits, threshold=0.5):
    return (torch.sigmoid(logits) > threshold).to(torch.float32)


@torch.no_grad()
def dice_score(logits, targets, eps=1e-6):
    pred = binarize(logits)
    intersection = (pred * targets).sum(dim=(1, 2, 3))
    sum_pred = pred.sum((1, 2, 3))
    sum_targets = targets.sum((1, 2, 3))
    dice = (2 * intersection + eps) / (sum_pred + sum_targets + eps)
    return dice.mean().item()


@torch.no_grad()
def iou_score(logits, targets, eps=1e-6):
    pred = binarize(logits)
    intersection = (pred * targets).sum(dim=(1, 2, 3))
    sum_pred = pred.sum((1, 2, 3))
    sum_targets = targets.sum((1, 2, 3))
    iou=(intersection+eps)/(sum_targets+sum_pred-intersection+eps)
    return iou.mean().item()

if __name__=="__main__":
    mask=torch.zeros((2,1,256,256))
    mask[...,:128]=1
    logits_1=(mask*2-1)*10
    logits_2=-logits_1
    logits_3=torch.zeros((2,1,256,256))+10
    logits_4=torch.zeros((2,1,256,256))
    logits_4[...,:64]=10
    print("dice:"+str(dice_score(logits_1,mask))+" iou:"+str(iou_score(logits_1,mask)))
    print("dice:"+str(dice_score(logits_2,mask))+" iou:"+str(iou_score(logits_2,mask)))
    print("dice:"+str(dice_score(logits_3,mask))+" iou:"+str(iou_score(logits_3,mask)))
    print("dice:"+str(dice_score(logits_4,mask))+" iou:"+str(iou_score(logits_4,mask)))
    mask=torch.zeros((2,1,256,256))
    logits_5=mask-10
    print("dice:"+str(dice_score(logits_5,mask))+" iou:"+str(iou_score(logits_5,mask)))
      
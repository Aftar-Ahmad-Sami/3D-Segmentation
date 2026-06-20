import torch
from segmentation_models_pytorch_3d.metrics import f1_score, iou_score, get_stats

def dice_coefficient(pred, target, seg_type, num_classes):
    if seg_type == 'binary':
        tp, fp, fn, tn = get_stats(pred, target, mode = seg_type, threshold = 0.5, num_classes = num_classes)
    else:
        tp, fp, fn, tn = get_stats(pred, target, mode = seg_type, num_classes = num_classes)
        tp = tp[:, 1:]
        fp = fp[:, 1:]
        fn = fn[:, 1:]
        tn = tn[:, 1:]


    if num_classes == 1 or seg_type == 'binary':
        dice = f1_score(tp, fp, fn, tn, reduction='micro')
    else:
        dice = f1_score(tp, fp, fn, tn, reduction='macro')

    return dice

def jaccard_score(pred, target, seg_type, num_classes):
    if seg_type == 'binary':
        tp, fp, fn, tn = get_stats(pred, target, mode = seg_type, threshold = 0.5, num_classes = num_classes)
    else:
        tp, fp, fn, tn = get_stats(pred, target, mode = seg_type,  num_classes = num_classes)
        tp = tp[:, 1:]
        fp = fp[:, 1:]
        fn = fn[:, 1:]
        tn = tn[:, 1:]

    if num_classes == 1 or seg_type == 'binary':
        iou = iou_score(tp, fp, fn, tn, reduction='micro')
    else:
        iou = iou_score(tp, fp, fn, tn, reduction='macro')

    return iou
import os
import torch
import nibabel as nib
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm
from segmentation_models_pytorch_3d.metrics import f1_score, iou_score, get_stats

class NiftiDataset(Dataset):
    def __init__(self, gt_dir, pred_dir, size=(100, 224, 224)):
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.size = size
        self.mask_files = [f for f in os.listdir(self.gt_dir) if f.endswith('.nii.gz')]

    def __len__(self):
        return len(self.mask_files)

    def __getitem__(self, idx):
        mask_file = self.mask_files[idx]
        gt_path = os.path.join(self.gt_dir, mask_file)
        pred_path = os.path.join(self.pred_dir, mask_file)

        if not os.path.exists(gt_path) or not os.path.exists(pred_path):
            raise FileNotFoundError(f"File {gt_path} or {pred_path} not found!")

        try:
            gt_mask = nib.load(gt_path).get_fdata()
            self.size = gt_mask.shape
            pred_mask = nib.load(pred_path).get_fdata()
        except Exception as e:
            print(f"Error loading {mask_file}: {e}")
            return None

        # Convert to torch tensors
        gt_mask = torch.from_numpy(gt_mask).long()
        pred_mask = torch.from_numpy(pred_mask).long()

        # Add channel dimension if not present
        if gt_mask.dim() == 3:
            gt_mask = gt_mask.unsqueeze(0)
        if pred_mask.dim() == 3:
            pred_mask = pred_mask.unsqueeze(0)

        # Ensure CDHW format
        #gt_mask = gt_mask.permute(0, 3, 1, 2)

        # Resize masks using nearest neighbor interpolation
        gt_mask = F.interpolate(gt_mask.unsqueeze(0).float(), size=self.size, mode='nearest').squeeze(0).long()
        pred_mask = F.interpolate(pred_mask.unsqueeze(0).float(), size=self.size, mode='nearest').squeeze(0).long()

        # Remove the channel dimension from the masks
        gt_mask = gt_mask.squeeze(0)
        pred_mask = pred_mask.squeeze(0)

        return gt_mask, pred_mask, mask_file

def dice_coefficient(pred, target, seg_type, num_classes):
    if seg_type == 'binary':
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, threshold=0.5, num_classes=num_classes)
    else:
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, num_classes=num_classes)

  

    tp = tp[:, 1:]
    fp = fp[:, 1:]
    fn = fn[:, 1:]
    tn = tn[:, 1:]

 

    if num_classes == 3 or seg_type == 'binary':
        dice = f1_score(tp, fp, fn, tn, reduction='micro')
    else:
        dice = f1_score(tp, fp, fn, tn, reduction=None)  # Get individual class dice scores

   

    return dice.squeeze()

def jaccard_score(pred, target, seg_type, num_classes):
    if seg_type == 'binary':
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, threshold=0.5, num_classes=num_classes)
    else:
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, num_classes=num_classes)

    tp = tp[:, 1:]
    fp = fp[:, 1:]
    fn = fn[:, 1:]
    tn = tn[:, 1:]

    if num_classes == 3 or seg_type == 'binary':
        iou = iou_score(tp, fp, fn, tn, reduction='micro')
    else:
        iou = iou_score(tp, fp, fn, tn, reduction=None)  # Get individual class IoU scores

    return iou.squeeze()

def calculate_metrics(gt_mask, pred_mask, seg_type, num_classes, reduction):
    if seg_type == 'binary':
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, threshold=0.5, num_classes=num_classes)
    else:
        tp, fp, fn, tn = get_stats(pred, target, mode=seg_type, num_classes=num_classes)

    # remove background class
    tp = tp[:, 1:]
    fp = fp[:, 1:]
    fn = fn[:, 1:]
    tn = tn[:, 1:]


    iou = iou_score(tp, fp, fn, tn, reduction = reduction)
    dice = f1_score(tp, fp, fn, tn, reduction = reduction)


    return dice, iou

# Example usage
if __name__ == "__main__":
    gt_dir = r"C:\Rusab\Other_datasets\CT_scans\Processed_nifti\Data\Test\fold_1\masks"
    pred_dir = r"C:\Rusab\results\lung_shohan_resnet18_unet"
    dataset = NiftiDataset(gt_dir, pred_dir)
    
    seg_type = "multiclass"  # or "binary" if it's a binary segmentation task
    num_classes = 2  # Change this to the number of classes in your segmentation task
    class_names = ["Lungs"]  # Modify this to match your class names

    total_dice = torch.zeros(num_classes)
    total_iou = torch.zeros(num_classes)
    valid_samples = 0
    
    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        if sample is None:
            continue
        
        gt_mask, pred_mask, mask_file = sample
        
        dice, iou = calculate_metrics(gt_mask.unsqueeze(0), pred_mask.unsqueeze(0), seg_type, num_classes)
        
        total_dice += dice
        total_iou += iou
        valid_samples += 1
        
        #print(f"File: {mask_file}")
        #for idx, class_name in enumerate(class_names):
            #print(f"  {class_name}: Dice: {dice[idx]:.4f}, IoU: {iou[idx]:.4f}")
    
    if valid_samples > 0:
        avg_dice = total_dice / valid_samples
        avg_iou = total_iou / valid_samples
        
        print("Average Metrics:")
        for idx, class_name in enumerate(class_names):
            print(f"  {class_name}: Average Dice: {avg_dice[idx]:.4f}, Average IoU: {avg_iou[idx]:.4f}")
    else:
        print("No valid samples found.")

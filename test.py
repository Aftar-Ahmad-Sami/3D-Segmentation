import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import nibabel as nib

from config import config
from dataset import NiftiDataset
from model import get_model
from train import test_model
from utils import dice_coefficient, iou_score

def load_and_test_model():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    dataset = NiftiDataset(config.DATA_DIR)
    _, test_data = train_test_split(dataset, test_size=0.2, random_state=42)
    test_loader = DataLoader(test_data, batch_size=config.BATCH_SIZE)
    
    # Load model
    model = get_model().to(device)
    model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))
    model.eval()
    
    # Test the model
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_dice, test_iou, test_preds, test_masks = test_model(model, test_loader, criterion, device)
    
    print(f'Test Loss: {test_loss:.4f}')
    print(f'Test Dice: {test_dice:.4f}')
    print(f'Test IoU: {test_iou:.4f}')
    
    # Save test predictions
    for i, (pred, mask) in enumerate(zip(test_preds, test_masks)):
        nib.save(nib.Nifti1Image(pred, np.eye(4)), os.path.join(config.SAVE_DIR, f'test_pred_{i}.nii.gz'))
        nib.save(nib.Nifti1Image(mask, np.eye(4)), os.path.join(config.SAVE_DIR, f'test_mask_{i}.nii.gz'))
    
    # Calculate and save per-sample metrics
    sample_dices = []
    sample_ious = []
    for pred, mask in zip(test_preds, test_masks):
        sample_dices.append(dice_coefficient(torch.from_numpy(pred), torch.from_numpy(mask)).item())
        sample_ious.append(iou_score(torch.from_numpy(pred), torch.from_numpy(mask)).item())
    
    np.savez(os.path.join(config.SAVE_DIR, 'per_sample_metrics.npz'),
             sample_dices=sample_dices,
             sample_ious=sample_ious)
    
    print(f'Per-sample metrics saved to {os.path.join(config.SAVE_DIR, "per_sample_metrics.npz")}')

if __name__ == '__main__':
    load_and_test_model()
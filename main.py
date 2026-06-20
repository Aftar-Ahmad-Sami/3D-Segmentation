import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import nibabel as nib

from segmentation_models_pytorch_3d.losses import DiceLoss

from config import config
from dataset import NiftiDataset
from model import get_model, get_loss
from train import train_model, test_model

import ssl
ssl._create_default_https_context = ssl._create_unverified_context



def main():
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize a list to store metrics for all folds
    all_metrics = []
    
    # Paths to the train, test, and val directories
    train_dir = os.path.join(config.DATA_DIR, 'Train')
    val_dir = os.path.join(config.DATA_DIR, 'Val')
    test_dir = os.path.join(config.DATA_DIR, 'Test')

    for idx in range(config.FOLDS[0], config.FOLDS[1]+1):

        #Create predicted mask folder
        os.makedirs(os.path.join(config.SAVE_DIR, 'Generated_Mask', f'fold_{idx}'), exist_ok=True)

        # Load datasets
        train_data = NiftiDataset(train_dir, f'fold_{idx}', config.IMAGE_SIZE)
        val_data = NiftiDataset(val_dir, f'fold_{idx}', config.IMAGE_SIZE)
        test_data = NiftiDataset(test_dir, f'fold_{idx}', config.IMAGE_SIZE)

        # Create DataLoaders
        train_loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=config.BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=config.BATCH_SIZE, shuffle=False)
        
        # Initialize model
        model = get_model().to(device)
        
        # Initialize loss and optimizer
        criterion = get_loss()
        optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        
        # Train the model
        train_losses, val_losses, test_losses, train_dices, val_dices, test_dices, train_ious, val_ious, test_ious = train_model(
            model, train_loader, val_loader, test_loader, criterion, optimizer, config.NUM_EPOCHS, device, config, idx
        )
        
        # Load best model and test
        best_model_path = os.path.join(config.SAVE_DIR, config.FOLDER_NAME + '_' + f"fold_{idx}" + '_' + 'best.pth')
        model.load_state_dict(torch.load(best_model_path))
        test_loss, test_dice, test_iou, test_preds, test_masks, test_filenames = test_model(model, test_loader, criterion, device)

        # Save metrics
        # np.savez(config.METRICS_PATH, 
        #         train_losses=train_losses, val_losses=val_losses, 
        #         train_dices=train_dices, val_dices=val_dices, 
        #         train_ious=train_ious, val_ious=val_ious,
        #         test_loss=test_loss, test_dice=test_dice, test_iou=test_iou)
            # Save metrics for this fold
        fold_metrics = {
            'fold': idx,
            'train_loss': train_losses[-1],
            'val_loss': val_losses[-1],
            'test_loss': test_loss,
            'train_dice': train_dices[-1],
            'val_dice': val_dices[-1],
            'test_dice': test_dice,
            'train_iou': train_ious[-1],
            'val_iou': val_ious[-1],
            'test_iou': test_iou
        }
        all_metrics.append(fold_metrics)

        # Save test predictions
        for pred, filename in zip(test_preds, test_filenames):
            # Create the prediction filename
            pred_filename = filename
            
            # Full path for saving the prediction
            save_path = os.path.join(config.SAVE_DIR, 'Generated_Mask', f'fold_{idx}', pred_filename)
            pred = np.transpose(pred, (1, 2, 0))
            # Save the prediction as a NIfTI file
            nib.save(nib.Nifti1Image(pred.astype(np.uint8), np.eye(4)), save_path)

        
        # Plot training curves
        plt.figure(figsize=(12, 4))
        plt.subplot(131)
        plt.plot(train_losses, label='Train')
        plt.plot(val_losses, label='Validation')
        plt.plot(test_losses, label='Test')
        plt.title('Loss')
        plt.legend()
        
        plt.subplot(132)
        plt.plot(train_dices, label='Train')
        plt.plot(val_dices, label='Validation')
        plt.plot(test_dices, label='Test')
        plt.title('Dice Coefficient')
        plt.legend()
        
        plt.subplot(133)
        plt.plot(train_ious, label='Train')
        plt.plot(val_ious, label='Validation')
        plt.plot(test_ious, label='Test')
        plt.title('IoU Score')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.SAVE_DIR, f'plots_fold_{idx}'))
        plt.close()

        #Save directory 
        save_metrics_to_csv(config, all_metrics)

def save_metrics_to_csv(config, all_metrics):
    # Convert the list of dictionaries to a DataFrame
    df = pd.DataFrame(all_metrics)
    
    # Calculate and add averages
    averages = df.mean(numeric_only=True).to_frame().T
    averages['fold'] = 'Mean'
    
    # Concatenate the average row to the original dataframe
    df = pd.concat([df, averages], ignore_index=True)
    
    # Save the DataFrame to CSV
    csv_path = os.path.join(config.SAVE_DIR, 'all_results.csv')
    df.to_csv(csv_path, index=False)
    

if __name__ == '__main__':
    main()
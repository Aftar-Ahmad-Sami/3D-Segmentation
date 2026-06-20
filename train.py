import torch
import torch.nn as nn
import torch.optim as optim
import os
import torch.nn.functional as F
from tqdm import tqdm
from config import config
from utils import dice_coefficient, jaccard_score

def train_model(model, train_loader, val_loader, test_loader, criterion, optimizer, num_epochs, device, config, idx):
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses, test_losses = [], [], []
    train_dices, val_dices, test_dices = [], [], []
    train_ious, val_ious, test_ious = [], [], []
    print('Training for fold', idx)
    for epoch in range(num_epochs):
        model.train()
        train_loss, train_dice, train_iou = 0, 0, 0
        
        for images, masks, _ in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Training', leave=False):
            images, masks = images.to(device), masks.to(device)


            optimizer.zero_grad()
            outputs = model(images)
            # print(f"Output shape: {outputs.shape}, dtype: {outputs.dtype}")
            # #outputs = torch.argmax(outputs, dim=1)
            # print(f"Output shape: {outputs.shape}, dtype: {outputs.dtype}")
            # print(torch.unique(outputs))
            
            #outputs = torch.argmax(outputs, dim=1)
            #print('pred', outputs.shape, 'target', masks.shape)
            #print('pred', outputs.shape, 'target', masks.shape)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = torch.argmax(outputs, dim=1)
            
            train_dice += dice_coefficient(pred, masks, config.MODE, config.CLASSES).item()
            train_iou += jaccard_score(pred, masks, config.MODE, config.CLASSES).item()
        
        train_loss /= len(train_loader)
        train_dice /= len(train_loader)
        train_iou /= len(train_loader)
        
        train_losses.append(train_loss)
        train_dices.append(train_dice)
        train_ious.append(train_iou)
        
        model.eval()
        val_loss, val_dice, val_iou = 0, 0, 0
        test_loss, test_dice, test_iou = 0, 0, 0
        
        with torch.no_grad():
            for images, masks, _s in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Validation', leave=False):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                #print('pred', outputs.shape, 'target', masks.shape)
                loss = criterion(outputs, masks)
                
                val_loss += loss.item()
                pred = torch.argmax(outputs, dim=1)
                val_dice += dice_coefficient(pred, masks, config.MODE, config.CLASSES).item()
                val_iou += jaccard_score(pred, masks, config.MODE, config.CLASSES).item()
        
            for images, masks, _s in tqdm(test_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Test', leave=False):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                #print('pred', outputs.shape, 'target', masks.shape)
                loss = criterion(outputs, masks)
                
                test_loss += loss.item()
                pred = torch.argmax(outputs, dim=1)
                test_dice += dice_coefficient(pred, masks, config.MODE, config.CLASSES).item()
                test_iou += jaccard_score(pred, masks, config.MODE, config.CLASSES).item()

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        val_iou /= len(val_loader)
        
        val_losses.append(val_loss)
        val_dices.append(val_dice)
        val_ious.append(val_iou)
        
        test_loss /= len(test_loader)
        test_dice /= len(test_loader)
        test_iou /= len(test_loader)
        
        test_losses.append(test_loss)
        test_dices.append(test_dice)
        test_ious.append(test_iou)
        
        print(f'\nEpoch: {epoch+1}/{num_epochs} \tTrain Loss: {train_loss:.4f} \tVal Loss: {val_loss:.4f} \tTest Loss: {test_loss:.4f}')
        print(f'\t\tTrain Dice: {100 * train_dice:.2f}% \tVal Dice: {100 * val_dice:.2f}% \tTest Dice: {100 * test_dice:.2f}%')
        print(f'\t\tTrain IoU: {100 * train_iou:.2f}% \tVal IoU: {100 * val_iou:.2f}% \tTest IoU: {100 * test_iou:.2f}%')

        model_save_path = os.path.join(config.SAVE_DIR, config.FOLDER_NAME + '_' + f"fold_{idx}")
        torch.save(model.state_dict(), model_save_path + '_' + 'last.pth')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path + '_' + 'best.pth')
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f'Early stopping after {epoch+1} epochs')
  
                break
    
    return train_losses, val_losses, test_losses, train_dices, val_dices, test_dices, train_ious, val_ious, test_ious

def test_model(model, test_loader, criterion, device):
    model.eval()
    test_loss, test_dice, test_iou = 0, 0, 0
    all_preds, all_masks, all_filenames = [], [], []
    
    with torch.no_grad():
        for images, masks, filenames in tqdm(test_loader, desc='Testing'):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            
            loss = criterion(outputs, masks)
            
            test_loss += loss.item()
            pred = torch.argmax(outputs, dim=1)
            test_dice += dice_coefficient(pred, masks, config.MODE, config.CLASSES).item()
            test_iou += jaccard_score(pred, masks, config.MODE, config.CLASSES).item()
            
            all_preds.extend(pred.cpu().numpy())
            all_masks.extend(masks.cpu().numpy())
            all_filenames.extend(filenames)
    
    test_loss /= len(test_loader)
    test_dice /= len(test_loader)
    test_iou /= len(test_loader)
    
    print(f'Test Loss: {test_loss:.4f}, Dice: {test_dice:.4f}, IoU: {test_iou:.4f}')
    
    return test_loss, test_dice, test_iou, all_preds, all_masks, all_filenames
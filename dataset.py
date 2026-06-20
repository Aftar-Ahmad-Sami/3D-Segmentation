import os
import torch
import nibabel as nib
import torch.nn.functional as F
from torch.utils.data import Dataset

class NiftiDataset(Dataset):
    def __init__(self, data_dir, fold_idx, size=(100,224,224), ONN=False):
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, fold_idx, 'images')
        self.mask_dir = os.path.join(data_dir, fold_idx, 'masks')
        self.size = size
        self.ONN = ONN
        
        self.image_files = [f for f in os.listdir(self.image_dir) if f.endswith('.nii.gz')]
        self.mask_files = [f for f in os.listdir(self.mask_dir) if f.endswith('.nii.gz')]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image_file = self.image_files[idx]
        mask_file = self.mask_files[idx]
        
        image_path = os.path.join(self.image_dir, image_file)
        mask_path = os.path.join(self.mask_dir, mask_file)
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File {image_path} not found!")

        try:
            image = nib.load(image_path).get_fdata()
            mask = nib.load(mask_path).get_fdata()
        except:
            print(image_path)
        
        # Normalize image

        image = (image - image.min()) / (image.max() - image.min())

            
        
        # Convert to torch tensors
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).long()

        
        # if self.ONN:
        #     image = 2.0*image - 1
        
        # Add channel dimension if not present
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if mask.dim() == 3:
            mask = mask.unsqueeze(0)
        
        # Ensure CDHW format
        image = image.permute(0, 3, 1, 2)
        mask = mask.permute(0, 3, 1, 2)
        
        # Resize image using trilinear interpolation
        image = F.interpolate(image.unsqueeze(0), size=self.size, mode='trilinear', align_corners=False).squeeze(0)
        
        # Resize mask using nearest neighbor interpolation
        mask = F.interpolate(mask.unsqueeze(0).float(), size=self.size, mode='nearest').squeeze(0).long()
        
        # Remove the channel dimension from the mask
        mask = mask.squeeze(0)
        mask = mask.long()

        return image, mask, image_file
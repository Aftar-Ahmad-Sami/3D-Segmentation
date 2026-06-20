import os
import numpy as np
import nibabel as nib
import torchio as tio
from glob import glob
from tqdm import tqdm

# Specify the folder where images and masks are stored
image_folder = r'C:\Rusab\Other_datasets\Histogram3\Processed_nifti\Data\Train\fold_2\images'
mask_folder = r'C:\Rusab\Other_datasets\Histogram3\Processed_nifti\Data\Train\fold_2\masks'

# Number of times each augmentation is performed
num_augmentations = 3

# Get all image and mask file paths (they have the same names)
image_files = sorted(glob(os.path.join(image_folder, '*.nii.gz')))
mask_files = [os.path.join(mask_folder, os.path.basename(image_file)) for image_file in image_files]

# Define augmentations in an array
augmentations = [
    ('rotated', tio.RandomAffine(degrees=(-10,10))),
    ('translated', tio.RandomAffine(translation=(-10,10))),
    ('flipped_lr', tio.RandomFlip(axes='LR')),
    ('flipped_ap', tio.RandomFlip(axes='AP')),
    #MRI Only
    # ('noisy', tio.RandomNoise()), 
    # ('biasfield', tio.RandomBiasField()),

]

def save_with_original_header(augmented_data, original_nifti, output_path):
    # Load the original NIfTI file to get its header and affine
    original_img = nib.load(original_nifti)
    
    # Ensure the augmented data is 3D
    if augmented_data.ndim == 4:
        if augmented_data.shape[0] == 1:  # If the first dimension is singleton
            augmented_data = augmented_data[0, ...]
        else:
            raise ValueError(f"Unexpected 4D data shape: {augmented_data.shape}")
    elif augmented_data.ndim != 3:
        raise ValueError(f"Unexpected data shape: {augmented_data.shape}")
    
   
    # Ensure the augmented data has the same shape as the original
    # if augmented_data.shape != original_img.shape:
    #     augmented_data = resize_to_match(augmented_data, original_img.shape)
    
    # Create a new NIfTI image with augmented data, but original header and affine
    new_img = nib.Nifti1Image(augmented_data, original_img.affine, original_img.header)
    
    # Update the header to reflect any changes in the data
    new_img.header['dim'][1:4] = augmented_data.shape
    
    # Save the new image
    nib.save(new_img, output_path)

def resize_to_match(data, target_shape):
    # Simple resize function to match target shape
    # You might want to use a more sophisticated interpolation method depending on your needs
    return np.resize(data, target_shape)

for image_file, mask_file in tqdm(zip(image_files, mask_files), ncols=100, desc='Augmenting data'):
    # Load the image and mask
    image = tio.ScalarImage(image_file)
    mask = tio.LabelMap(mask_file)  # LabelMap ensures masks are treated as discrete labels

    # Combine into a subject
    subject = tio.Subject(image=image, mask=mask)

    # Loop through each augmentation in the array
    for aug_name, aug_transform in augmentations:
        for i in range(num_augmentations):
            # Apply augmentation
            augmented_subject = aug_transform(subject)
            
            # Generate filenames for augmented data
            aug_image_name = os.path.basename(image_file).replace('.nii.gz', f'_{aug_name}_{i+1}.nii.gz')
            aug_mask_name = os.path.basename(mask_file).replace('.nii.gz', f'_{aug_name}_{i+1}.nii.gz')
            
            # Save augmented files with original header and affine
            aug_image_path = os.path.join(image_folder, aug_image_name)
            aug_mask_path = os.path.join(mask_folder, aug_mask_name)
            
            save_with_original_header(augmented_subject['image'].numpy(), image_file, aug_image_path)
            save_with_original_header(augmented_subject['mask'].numpy().astype(np.uint8), mask_file, aug_mask_path)

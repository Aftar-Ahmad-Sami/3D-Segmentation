import os
import nibabel as nib

def find_channel_dimensions(nii_folder):
    highest_depth = -1
    lowest_depth = float('inf')

    for filename in os.listdir(nii_folder):
        if filename.endswith(".nii") or filename.endswith(".nii.gz"):
            file_path = os.path.join(nii_folder, filename)
            img = nib.load(file_path)
            data = img.get_fdata()
            depth = data.shape[2]  # Assuming depth is the third dimension

            if depth > highest_depth:
                highest_depth = depth
            if depth < lowest_depth:
                lowest_depth = depth

    return highest_depth, lowest_depth

# Example usage
nii_folder = r'C:\Rusab\Data\Train\fold_1\images'
highest, lowest = find_channel_dimensions(nii_folder)
print(f"Highest depth dimension: {highest}")
print(f"Lowest depth dimension: {lowest}")

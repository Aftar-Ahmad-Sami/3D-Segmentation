import nibabel as nib
import numpy as np
from vedo import Volume, Plotter, build_lut, settings

# Set font for visual elements
settings.default_font = "Antares"

# nifti_file_pred =  r"d:\sumon\results\new_resnet18_Unet_liver2\Generated_Mask\fold_1\volume-0.nii.gz"
# nifti_file_gt = r"d:\sumon\processnfti\Data\Test\fold_1\masks\volume-0.nii.gz"

# Load the NIfTI files for ground truth (GT) and prediction (pred)
nifti_file_gt = r'C:\Rusab\Data\Test\fold_1\masks\amos_0032.nii.gz'
nifti_file_pred = r'C:\Rusab\results\new_densenet121_Unet_amos_resized\amos_0032.nii.gz'

nifti_data_gt = nib.load(nifti_file_gt).get_fdata()
nifti_data_pred = nib.load(nifti_file_pred).get_fdata()

nifti_affine = nib.load(nifti_file_gt).affine
nifti_header = nib.load(nifti_file_gt).header

# Define the available classes and their names
classes = list(range(1, 16))
class_names = [
    "Spleen",
    "Right Kidney",
    "Left Kidney",
    "Gall Bladder",
    "Esophagus",
    "Liver",
    "Stomach",
    "Aorta",
    "Postcava",
    "Pancreas",
    "Right Adrenal Gland",
    "Left Adrenal Gland",
    "Duodenum",
    "Bladder",
    "Prostate/Uterus"
]

# Create the color lookup table (LUT) for the classes
lut = build_lut(
    [
        [1, "red"],
        [2, "blue"],
        [3, "green"],
        [4, "yellow"],
        [5, "purple"],
        [6, "orange"],
        [7, "cyan"],
        [8, "magenta"],
        [9, "brown"],
        [10, "pink"],
        [11, "gray"],
        [12, "lime"],
        [13, "indigo"],
        [14, "violet"],
        [15, "gold"]
    ],
    interpolate=False,
)

# Function to visualize the selected classes as discrete isosurfaces in 3D
def visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data, renderer_index):
      # Clear the specific renderer

    
    if not selected_classes:
        return  # Do nothing if no classes are selected
    #print(selected_classes)
    # Create a mask that includes only the selected classes
    masked_data = np.zeros_like(nifti_data)
    for cls in selected_classes:
        masked_data[nifti_data == cls] = cls
    
    # Create a Vedo Volume from the masked data
    vol = Volume(masked_data, spacing=nifti_header.get_zooms())

    # Extract discrete isosurfaces
    iso_discrete = vol.isosurface_discrete(
        selected_classes,
        nsmooth=20,
    )
    iso_discrete.cmap(lut)  # Apply color mapping

    # Optionally, add the bounding box for context
    box = vol.box()

    # Display the isosurfaces and the box in the specific renderer
    print(f'*****plotted_{renderer_index}')
    plotter.at(renderer_index).show([iso_discrete, box], resetcam=True, axes=3, interactive=False)

# Create plotter instance with 2 renderers side by side
plotter = Plotter(shape=(1, 2), axes=3, bg="white")

# Initialize with no classes selected
selected_classes = []

# Function to toggle class visibility
def buttonfunc(obj, ename, class_index):
    global selected_classes
    if class_index in selected_classes:
        selected_classes.remove(class_index)

    else:
        selected_classes.append(class_index)
    button_list[class_index-1].switch()
    plotter.at(0).clear()
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_gt, renderer_index=0)
    plotter.at(1).clear(deep = True)
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_pred, renderer_index=1)


button_list = []
# Add buttons for each class
for i, class_name in enumerate(class_names):
    button_list.append(plotter.add_button(
        lambda obj, ename, i=i+1: buttonfunc(obj, ename, i),
        pos=(0.1, 0.9 - i * 0.05),  # Adjust position for each button
        states=[f"Show {class_name}", f"Hide {class_name}"],
        c=["w", "w"],
        bc=["dg", "dv"],
        font="courier",
        size=11,
        bold=True,
        italic=False,
    ))

# Start interactive visualization
plotter.show(interactive=True).close()
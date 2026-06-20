import nibabel as nib
import numpy as np
import vedo
from vedo import Volume, Plotter

# Load the NIfTI file
nifti_file = r'Data/Test/fold_1/masks/amos_0008.nii.gz'
nifti_data = nib.load(nifti_file).get_fdata()
nifti_affine = nib.load(nifti_file).affine
nifti_header = nib.load(nifti_file).header

# Define the available classes and their names
classes = list(range(1, 16))
class_names = [
    "Liver", "Left Kidney", "Right Kidney", "Spleen", "Stomach", "Bladder", 
    "Aorta", "Pancreas", "Inferior Vena Cava", "Duodenum", "Prostate/Uterus", 
    "Gallbladder", "Esophagus", "Left Adrenal Gland", "Right Adrenal Gland"
]

# Create the color mapping using a list of tuples (value, color)
color_mapping = [
    (1, "red"),
    (2, "blue"),
    (3, "green"),
    (4, "yellow"),
    (5, "purple"),
    (6, "orange"),
    (7, "cyan"),
    (8, "magenta"),
    (9, "brown"),
    (10, "pink"),
    (11, "gray"),
    (12, "lime"),
    (13, "indigo"),
    (14, "violet"),
    (15, "gold")
]

# Define transparency mapping for all classes
alpha_mapping = [0.0] * (len(classes) + 1)
for i in classes:
    alpha_mapping[i] = 1.0  # Full opacity for all classes

# Function to visualize the selected classes in 3D with all axes
def visualize_classes(selected_classes, plotter):
    plotter.clear()  # Clear the previous visualization
    
    if not selected_classes:
        return  # Do nothing if no classes are selected

    # Create a mask that includes only the selected classes
    masked_data = np.zeros_like(nifti_data)
    for cls in selected_classes:
        masked_data[nifti_data == cls] = cls
    
    # Create a Vedo Volume from the masked data
    vol = Volume(masked_data, spacing=nifti_header.get_zooms())

    # Apply the color and transparency maps to the volume
    vol.color(color_mapping).alpha(alpha_mapping).alpha_unit(10).add_scalarbar3d(title="Color-Alpha Transfer Function", c="k")

    # Display the volume with all three axes
    plotter.show(vol, resetcam=True, interactive=False)

# Create a plotter instance
plotter = Plotter(axes=4, bg="white")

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
    visualize_classes(selected_classes, plotter)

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
plotter.show().close()

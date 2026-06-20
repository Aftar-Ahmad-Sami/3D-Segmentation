import nibabel as nib
import numpy as np
from vedo import Volume, Plotter, build_lut, Text3D, settings

# Set font for visual elements
settings.default_font = "Antares"

# Load the NIfTI file
nifti_file = r'c:\Rusab\Other_datasets\For 3D\Processed_nifti\Data\Train\fold_1\masks\TCGA-BC-4073-slice.nii.gz'
nifti_data = nib.load(nifti_file).get_fdata()
nifti_affine = nib.load(nifti_file).affine
nifti_header = nib.load(nifti_file).header

# Define the available classes and their names
classes = list(range(1, 2))
class_names = [
    "Liver"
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
def visualize_classes_as_discrete_isosurfaces(selected_classes, plotter):
    plotter.clear()  # Clear the previous visualization
    
    if not selected_classes:
        return  # Do nothing if no classes are selected

    # Create a mask that includes only the selected classes
    masked_data = np.zeros_like(nifti_data)
    for cls in selected_classes:
        masked_data[nifti_data == cls] = cls
    
    # Create a Vedo Volume from the masked data
    vol = Volume(masked_data, spacing=nifti_header.get_zooms())

    # Extract discrete isosurfaces
    iso_discrete = vol.isosurface_discrete(
        selected_classes,
        nsmooth=10,
    )
    iso_discrete.cmap(lut)  # Apply color mapping

    # Optionally, add the bounding box for context
    box = vol.box()

    # Display the isosurfaces and the box
    plotter.show([iso_discrete, box], resetcam=True, axes=1)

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
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter)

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

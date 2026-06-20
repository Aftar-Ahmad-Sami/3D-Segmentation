import nibabel as nib
import numpy as np
from vedo import Volume, Plotter, build_lut, settings

# Set font for visual elements
settings.default_font = "Antares"

# Load the NIfTI files for ground truth (GT) and prediction (pred)
nifti_file_gt = r'd:\Rusab\oaizib_001.nii.gz'
nifti_file_pred = r'd:\Rusab\oaizib_001.nii.gz'

nifti_data_gt = nib.load(nifti_file_gt).get_fdata()
nifti_data_pred = nib.load(nifti_file_pred).get_fdata()

nifti_affine = nib.load(nifti_file_gt).affine
nifti_header = nib.load(nifti_file_gt).header

# Define the available classes and their names
classes = list(range(1, 16))
class_names = [
    "Spleen", "Right Kidney", "Left Kidney", "Gall Bladder", "Esophagus",
    "Liver", "Stomach", "Aorta", "Postcava", "Pancreas", "Right Adrenal Gland",
    "Left Adrenal Gland", "Duodenum", "Bladder", "Prostate/Uterus"
]

# Create the color lookup table (LUT) for the classes
lut = build_lut(
    [[i+1, color] for i, color in enumerate([
        "red", "blue", "green", "yellow", "purple", "orange", "cyan",
        "magenta", "brown", "pink", "gray", "lime", "indigo", "violet", "gold"
    ])],
    interpolate=False,
)

# Function to visualize selected classes as discrete isosurfaces
def visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data, renderer_index):
    if not selected_classes:
        return  # Do nothing if no classes are selected
    
    # Create a mask for selected classes
    masked_data = np.zeros_like(nifti_data)
    for cls in selected_classes:
        masked_data[nifti_data == cls] = cls
    
    # Create Vedo Volume and extract isosurfaces
    vol = Volume(masked_data, spacing=nifti_header.get_zooms())
    iso_discrete = vol.isosurface_discrete(selected_classes, nsmooth=20)
    iso_discrete.cmap(lut)
    box = vol.box()  # Bounding box for context

    # Display in the specified renderer
    plotter.at(renderer_index).show([iso_discrete, box], resetcam=True, axes=3, interactive=False)

# Create plotter instance with two renderers
plotter = Plotter(shape=(1, 2), axes=3, bg="white")
selected_classes = []  # Track selected classes

# Toggle individual class visibility
def toggle_class(obj, event, class_id):
    global selected_classes
    if class_id in selected_classes:
        selected_classes.remove(class_id)
    else:
        selected_classes.append(class_id)
    button_list[class_id-1].switch()  # Update button state
    
    # Update visualizations
    plotter.at(0).clear()
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_gt, 0)
    plotter.at(1).clear(deep=True)
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_pred, 1)

# Toggle all classes visibility
def toggle_all_classes(obj, event):
    global selected_classes
    current_state = obj.status()
    
    if current_state == 0:  # "Show All" clicked
        selected_classes = list(range(1, 16))
        for btn in button_list:
            if btn.status() == 0: btn.switch()
    else:  # "Hide All" clicked
        selected_classes = []
        for btn in button_list:
            if btn.status() == 1: btn.switch()
    
    # Update visualizations
    plotter.at(0).clear()
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_gt, 0)
    plotter.at(1).clear(deep=True)
    visualize_classes_as_discrete_isosurfaces(selected_classes, plotter, nifti_data_pred, 1)

# Add individual class toggle buttons
button_list = []
for i, name in enumerate(class_names):
    btn = plotter.add_button(
        lambda obj, event, i=i+1: toggle_class(obj, event, i),
        pos=(0.1, 0.9 - i*0.05),
        states=[f"Show {name}", f"Hide {name}"],
        c=["white", "white"],
        bc=["darkgreen", "darkred"],
        font="courier",
        size=11,
        bold=True,
    )
    button_list.append(btn)

# Add "Show All/Hide All" button
toggle_all_btn = plotter.add_button(
    toggle_all_classes,
    pos=(0.1, 0.95),  # Position above individual buttons
    states=["Show All", "Hide All"],
    c=["white", "white"],
    bc=["green", "red"],
    font="courier",
    size=11,
    bold=True,
)

# Start interactive visualization
plotter.show(interactive=True).close()
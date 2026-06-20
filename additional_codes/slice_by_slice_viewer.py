import sys
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, rotate
from PyQt5.QtWidgets import QApplication, QMainWindow, QSlider, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, QPushButton
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

# Dark mode settings for Matplotlib
plt.style.use('dark_background')

class NiftiViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        # Set up dark theme for PyQt5
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
            }
            QPushButton {
                background-color: #444444;
                color: white;
                border: none;
                padding: 8px;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #555555;
            }
            QSlider::handle:horizontal {
                background: #888888;
                border: none;
                width: 18px;
            }
        """)

        # Directories for Image, Mask, Prediction
        self.image_dir = None
        self.mask_dir = None
        self.pred_dir = None

        # List of patient file names
        self.patient_files = []
        self.current_patient_index = 0

        # Rotation angle
        self.rotation_angle = 0

        # Set up PyQt5 layout
        self.setWindowTitle('NIfTI Viewer - Dark Mode')
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QVBoxLayout(self.central_widget)

        # Add buttons to load directories
        self.load_button = QPushButton('Load Directories')
        self.load_button.clicked.connect(self.load_directories)
        layout.addWidget(self.load_button)

        # Create a slider to scroll through slices
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.update_slice)
        layout.addWidget(self.slider)

        # Create buttons for next volume and rotation
        button_layout = QHBoxLayout()
        self.next_volume_button = QPushButton('Next Volume')
        self.next_volume_button.clicked.connect(self.next_volume)
        button_layout.addWidget(self.next_volume_button)

        self.rotate_button = QPushButton('Rotate 90°')
        self.rotate_button.clicked.connect(self.rotate_images)
        button_layout.addWidget(self.rotate_button)

        layout.addLayout(button_layout)

        # Set up Matplotlib figure and canvas
        self.fig, self.axs = plt.subplots(1, 4, figsize=(12, 4))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)

        # Apply dark mode to Matplotlib plots
        self.apply_dark_mode_to_figure()

        # Flag to track if data is loaded
        self.data_loaded = False

    def apply_dark_mode_to_figure(self):
        """Apply dark mode settings to Matplotlib figure and axes."""
        self.fig.patch.set_facecolor('#2b2b2b')
        for ax in self.axs:
            ax.set_facecolor('#2b2b2b')
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.title.set_color('white')

    def load_directories(self):
        # Select directories for Image, Mask, and Prediction
        self.image_dir = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        self.mask_dir = QFileDialog.getExistingDirectory(self, "Select Mask Directory")
        self.pred_dir = QFileDialog.getExistingDirectory(self, "Select Prediction Directory")

        if self.image_dir and self.mask_dir and self.pred_dir:
            # Get list of patient files from one directory (assuming all have the same structure)
            self.patient_files = sorted(os.listdir(self.image_dir))
            self.current_patient_index = 0
            if self.patient_files:
                self.load_patient_data()

    def load_patient_data(self):
        # Get current patient file name
        current_patient = self.patient_files[self.current_patient_index]

        # Load corresponding NIfTI files
        image_path = os.path.join(self.image_dir, current_patient)
        mask_path = os.path.join(self.mask_dir, current_patient)
        pred_path = os.path.join(self.pred_dir, current_patient)

        try:
            image_nii = nib.load(image_path)
            mask_nii = nib.load(mask_path)
            pred_nii = nib.load(pred_path)

            self.image_data = image_nii.get_fdata()
            self.mask_data = mask_nii.get_fdata()
            self.pred_data = pred_nii.get_fdata()

            # Check if prediction, mask, and image are 3D
            if len(self.pred_data.shape) != 3 or len(self.mask_data.shape) != 3 or len(self.image_data.shape) != 3:
                raise ValueError("The NIfTI files must be 3D volumes.")

            # Resize image and mask to match the prediction
            self.mask_data_resized = zoom(self.mask_data, np.array(self.pred_data.shape) / np.array(self.mask_data.shape), order=0)  # Nearest interpolation for Mask
            self.image_data_resized = zoom(self.image_data, np.array(self.pred_data.shape) / np.array(self.image_data.shape), order=3)  # Cubic interpolation for Image

            # Ensure mask and prediction data have the same shape
            if self.mask_data_resized.shape != self.pred_data.shape:
                raise ValueError(f"Shape mismatch after resizing. Mask shape: {self.mask_data_resized.shape}, Prediction shape: {self.pred_data.shape}")

            # Create TP, FN, FP volume
            self.create_tp_fn_fp_volume()

            # Set the slider range based on the axial dimension of the data
            self.slider.setMaximum(self.pred_data.shape[2] - 1)

            # Set data loaded flag to True
            self.data_loaded = True

            # Reset rotation angle
            self.rotation_angle = 0

            # Update the slice view
            self.update_slice()

        except Exception as e:
            print(f"Error loading patient data: {e}")

    def create_tp_fn_fp_volume(self):
        # Create a volume of the same shape as the prediction, initialized to 0 (background)
        self.tp_fn_fp_volume = np.zeros(self.pred_data.shape, dtype=np.int8)

        # True Positive (TP): Prediction matches Mask (set to 1)
        tp = (self.pred_data == 1) & (self.mask_data_resized == 1)
        self.tp_fn_fp_volume[tp] = 1  # TP -> 1

        # False Negative (FN): Mask has 1 but Prediction has 0 (set to 2)
        fn = (self.pred_data == 0) & (self.mask_data_resized == 1)
        self.tp_fn_fp_volume[fn] = 2  # FN -> 2

        # False Positive (FP): Prediction has 1 but Mask has 0 (set to 3)
        fp = (self.pred_data == 1) & (self.mask_data_resized == 0)
        self.tp_fn_fp_volume[fp] = 3  # FP -> 3

    def update_slice(self):
        if not self.data_loaded:
            return

        # Get current slice index from slider
        current_slice = self.slider.value()

        # Clear previous images
        for ax in self.axs:
            ax.clear()

        # Plot the four volumes at the current slice
        self.axs[0].imshow(rotate(self.image_data_resized[:, :, current_slice], self.rotation_angle), cmap='gray')
        self.axs[0].set_title('Image')

        self.axs[1].imshow(rotate(self.mask_data_resized[:, :, current_slice], self.rotation_angle), cmap='gray')
        self.axs[1].set_title('Mask')

        self.axs[2].imshow(rotate(self.pred_data[:, :, current_slice], self.rotation_angle), cmap='gray')
        self.axs[2].set_title('Prediction')

        # Color mapping: TP (1) -> Green, FN (2) -> Red, FP (3) -> Cyan
        color_map = np.zeros((*self.tp_fn_fp_volume.shape, 3), dtype=np.uint8)
        color_map[self.tp_fn_fp_volume == 1] = [0, 255, 0]  # Green for TP
        color_map[self.tp_fn_fp_volume == 2] = [255, 0, 0]  # Red for FN
        color_map[self.tp_fn_fp_volume == 3] = [0, 255, 255]  # Cyan for FP

        self.axs[3].imshow(rotate(color_map[:, :, current_slice], self.rotation_angle))
        self.axs[3].set_title('TP/FP/FN')

        # Update canvas
        self.canvas.draw()

    def next_volume(self):
        if self.current_patient_index < len(self.patient_files) - 1:
            self.current_patient_index += 1
        else:
            self.current_patient_index = 0  # Cycle back to the first volume
        self.load_patient_data()

    def rotate_images(self):
        self.rotation_angle = (self.rotation_angle + 90) % 360
        self.update_slice()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Right:
            self.next_volume()
        elif event.key() == Qt.Key_Left and self.current_patient_index > 0:
            self.current_patient_index -= 1
            self.load_patient_data()

# Main application
if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = NiftiViewer()
    viewer.show()
    sys.exit(app.exec_())
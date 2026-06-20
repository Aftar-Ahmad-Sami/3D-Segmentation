import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QVBoxLayout, QWidget, QLabel, QSlider, QPushButton, QHBoxLayout, QLineEdit, QSizePolicy, QCheckBox, QComboBox
)
from PyQt5.QtCore import Qt
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class NiftiViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.initUI()

    def initUI(self):
        self.setWindowTitle("QUMLG NIfTI Viewer")
        self.setGeometry(100, 100, 1200, 800)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.top_layout = QHBoxLayout()
        self.openButton = QPushButton("Load NIfTI Image")
        self.openButton.clicked.connect(self.load_image_file)
        self.top_layout.addWidget(self.openButton)

        self.file_name_label = QLabel("No file loaded")
        self.file_name_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.top_layout.addWidget(self.file_name_label)

        self.layout.addLayout(self.top_layout)

        self.main_layout = QHBoxLayout()
        self.layout.addLayout(self.main_layout)

        self.figure, self.axes = plt.subplots(1, 2, figsize=(10, 5))
        self.figure.patch.set_facecolor('#3c3f41')  # Set figure background color to greyish
        for ax in self.axes:
            ax.set_facecolor('#3c3f41')  # Set axes background color to greyish
        self.canvas = FigureCanvas(self.figure)
        self.main_layout.addWidget(self.canvas)

        self.interp_layout = QVBoxLayout()
        self.interp_slider = QSlider(Qt.Vertical)
        self.interp_slider.setMinimum(400)
        self.interp_slider.setMaximum(800)
        self.interp_slider.setValue(800)
        self.interp_slider.setTickPosition(QSlider.TicksBothSides)
        self.interp_slider.setTickInterval(50)
        self.interp_slider.valueChanged.connect(self.update_interpolation_value)
        self.interp_value_label = QLabel("Interpolation: 800")
        self.interp_layout.addWidget(self.interp_value_label)
        self.interp_layout.addWidget(self.interp_slider)
        self.main_layout.addLayout(self.interp_layout)

        self.control_layout = QVBoxLayout()
        self.layout.addLayout(self.control_layout)

        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setTickPosition(QSlider.TicksBelow)
        self.slice_slider.setTickInterval(1)
        self.slice_slider.valueChanged.connect(self.update_slice)
        self.control_layout.addWidget(self.slice_slider)

        self.window_layout = QHBoxLayout()
        self.window_label = QLabel("Window:")
        self.window_input = QLineEdit("400")
        self.level_label = QLabel("Level:")
        self.level_input = QLineEdit("40")
        self.apply_button = QPushButton("Apply")
        self.apply_button.clicked.connect(self.apply_window_level)

        self.window_layout.addWidget(self.window_label)
        self.window_layout.addWidget(self.window_input)
        self.window_layout.addWidget(self.level_label)
        self.window_layout.addWidget(self.level_input)
        self.window_layout.addWidget(self.apply_button)
        self.control_layout.addLayout(self.window_layout)

        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Custom")
        self.preset_combo.addItem("Brain (Window: 80, Level: 40)")
        self.preset_combo.addItem("Subdural (Window: 130-300, Level: 50-100)")
        self.preset_combo.addItem("Stroke (Window: 40, Level: 40)")
        self.preset_combo.addItem("Temporal Bones (Window: 2800, Level: 600)")
        self.preset_combo.addItem("Soft Tissues (Window: 400, Level: 40)")
        self.preset_combo.addItem("Lungs (Window: 1500, Level: -600)")
        self.preset_combo.addItem("Mediastinum (Window: 350, Level: 50)")
        self.preset_combo.addItem("Abdomen Soft Tissues (Window: 400, Level: 50)")
        self.preset_combo.addItem("Liver (Window: 150, Level: 30)")
        self.preset_combo.addItem("Spine Soft Tissues (Window: 250, Level: 50)")
        self.preset_combo.addItem("Bone (Window: 1800, Level: 400)")

        self.preset_combo.currentIndexChanged.connect(self.select_preset)
        self.control_layout.addWidget(self.preset_combo)

        self.slice_layout = QHBoxLayout()
        self.slice_input = QLineEdit("0")
        self.slice_button = QPushButton("Go to Slice")
        self.slice_button.clicked.connect(self.go_to_slice)

        self.slice_layout.addWidget(QLabel("Slice:"))
        self.slice_layout.addWidget(self.slice_input)
        self.slice_layout.addWidget(self.slice_button)
        self.control_layout.addLayout(self.slice_layout)

        self.view_layout = QHBoxLayout()
        self.axial_button = QPushButton("Axial View")
        self.axial_button.clicked.connect(lambda: self.set_view('axial'))
        self.coronal_button = QPushButton("Coronal View")
        self.coronal_button.clicked.connect(lambda: self.set_view('coronal'))
        self.sagittal_button = QPushButton("Sagittal View")
        self.sagittal_button.clicked.connect(lambda: self.set_view('sagittal'))

        self.view_layout.addWidget(self.axial_button)
        self.view_layout.addWidget(self.coronal_button)
        self.view_layout.addWidget(self.sagittal_button)
        self.control_layout.addLayout(self.view_layout)

        self.option_layout = QHBoxLayout()
        self.overlay_checkbox = QCheckBox("Overlay Mask")
        self.overlay_checkbox.stateChanged.connect(self.update_slice)
        self.interpolate_checkbox = QCheckBox("Interpolate")
        self.interpolate_checkbox.stateChanged.connect(self.update_slice)

        self.option_layout.addWidget(self.overlay_checkbox)
        self.option_layout.addWidget(self.interpolate_checkbox)
        self.control_layout.addLayout(self.option_layout)

        self.opacity_layout = QHBoxLayout()
        self.opacity_label = QLabel("Opacity:")
        self.opacity_input = QLineEdit("0.4")
        self.set_opacity_button = QPushButton("Set Opacity")
        self.set_opacity_button.clicked.connect(self.update_slice)
        self.opacity_layout.addWidget(self.opacity_label)
        self.opacity_layout.addWidget(self.opacity_input)
        self.opacity_layout.addWidget(self.set_opacity_button)
        self.control_layout.addLayout(self.opacity_layout)

        self.image_data = None
        self.label_data = None
        self.window = 400
        self.level = 40
        self.current_view = 'axial'

    def load_image_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Load NIfTI Image", "", "NIfTI Files (*.nii *.nii.gz)", options=options)
        if file_path:
            nifti_image = nib.load(file_path)
            self.image_data = nifti_image.get_fdata()
            # self.header = nifti_image.header
            # self.slope = self.header.get('scl_slope', 1.0)
            # self.intercept = self.header.get('scl_inter', 0.0)

            # if self.slope != 1.0 or self.intercept != 0.0:
            #     self.image_data = self.image_data * self.slope + self.intercept

            self.window = nifti_image.dataobj.get_unscaled()[0].max()
            self.level = nifti_image.dataobj.get_unscaled()[0].mean()
            self.window_input.setText(str(self.window))
            self.level_input.setText(str(self.level))
            label_file_path = file_path.replace("images", "masks")
            self.label_data = nib.load(label_file_path).get_fdata()
            self.slice_slider.setMaximum(self.image_data.shape[2] - 1)
            self.update_slice(self.slice_slider.value())
            self.file_name_label.setText(f"Loaded file: {file_path.split('/')[-1]}")

    def apply_window_level(self):
        self.window = float(self.window_input.text())
        self.level = float(self.level_input.text())
        self.update_slice(self.slice_slider.value())

    def apply_window_level_to_image(self, image):
        min_intensity = self.level - (self.window / 2)
        max_intensity = self.level + (self.window / 2)
        windowed_image = np.clip(image, min_intensity, max_intensity)
        windowed_image = (windowed_image - min_intensity) / (max_intensity - min_intensity) * 255
        return windowed_image.astype(np.uint8)

    def go_to_slice(self):
        slice_number = int(self.slice_input.text())
        self.slice_slider.setValue(slice_number)
        self.update_slice(slice_number)

    def set_view(self, view):
        self.current_view = view
        if view == 'axial':
            self.slice_slider.setMaximum(self.image_data.shape[2] - 1)
        elif view == 'coronal':
            if self.interpolate_checkbox.isChecked():
                self.slice_slider.setMaximum(799)
            else:
                self.slice_slider.setMaximum(self.image_data.shape[1] - 1)
        elif view == 'sagittal':
            if self.interpolate_checkbox.isChecked():
                self.slice_slider.setMaximum(799)
            else:
                self.slice_slider.setMaximum(self.image_data.shape[0] - 1)
        self.update_slice(self.slice_slider.value())

    def interpolate(self, image, target_shape):
        zoom_factors = [t / s for t, s in zip(target_shape, image.shape)]
        return zoom(image, zoom_factors, order=1)

    def update_interpolation_value(self):
        interpolation_value = self.interp_slider.value()
        self.interp_value_label.setText(f"Interpolation: {interpolation_value}")
        self.update_slice(self.slice_slider.value())

    def update_slice(self, slice_number):
        if self.image_data is None or self.label_data is None:
            return

        self.slice_input.setText(str(slice_number))
        interpolation_height = self.interp_slider.value()

        if self.current_view == 'axial':
            image_slice = self.image_data[:, :, slice_number]
            label_slice = self.label_data[:, :, slice_number]
        elif self.current_view == 'coronal':
            if self.interpolate_checkbox.isChecked():
                target_shape = (self.image_data.shape[0], interpolation_height)
                image_slice = self.interpolate(self.image_data[:, slice_number, :], target_shape)
                label_slice = self.interpolate(self.label_data[:, slice_number, :], target_shape)
            else:
                image_slice = self.image_data[:, slice_number, :]
                label_slice = self.label_data[:, slice_number, :]
        elif self.current_view == 'sagittal':
            if self.interpolate_checkbox.isChecked():
                target_shape = (self.image_data.shape[1], interpolation_height)
                image_slice = self.interpolate(self.image_data[slice_number, :, :], target_shape)
                label_slice = self.interpolate(self.label_data[slice_number, :, :], target_shape)
            else:
                image_slice = self.image_data[slice_number, :, :]
                label_slice = self.label_data[slice_number, :, :]

        windowed_image_slice = self.apply_window_level_to_image(image_slice)

        label_rgb_image = np.zeros(label_slice.shape + (3,), dtype=np.uint8)
        class_colors = {
            1: [255, 0, 0],      # Red
            2: [0, 255, 0],      # Green
            3: [0, 0, 255],      # Blue
            4: [255, 255, 0],    # Yellow
            5: [255, 0, 255],    # Magenta
            6: [0, 255, 255],    # Cyan
            7: [128, 0, 0],      # Maroon
            8: [0, 128, 0],      # Dark Green
            9: [0, 0, 128],      # Navy
            10: [128, 128, 0],   # Olive
            11: [128, 0, 128],   # Purple
            12: [0, 128, 128],   # Teal
            13: [128, 128, 128], # Gray
            14: [255, 165, 0],   # Orange
            15: [0, 255, 127],   # Spring Green
        }
        
        for class_value, color in class_colors.items():
            label_rgb_image[label_slice == class_value] = color

        self.axes[0].cla()
        self.axes[0].imshow(np.rot90(windowed_image_slice, k=3), cmap='gray')
        self.axes[0].set_title(f'Image Slice number {slice_number}', color='white')
        self.axes[0].axis('off')

        self.axes[1].cla()
        if self.overlay_checkbox.isChecked():
            overlay_image = np.stack([windowed_image_slice] * 3, axis=-1)
            alpha = float(self.opacity_input.text())
            mask = (label_slice > 0)
            for class_value, color in class_colors.items():
                overlay_image[mask & (label_slice == class_value)] = (
                    alpha * np.array(color) + (1 - alpha) * overlay_image[mask & (label_slice == class_value)]
                )
            self.axes[1].imshow(np.rot90(overlay_image, k=3))
        else:
            self.axes[1].imshow(np.rot90(label_rgb_image, k=3))
        self.axes[1].set_title(f'Label Slice number {slice_number}', color='white')
        self.axes[1].axis('off')

        self.canvas.draw()

    def select_preset(self):
        preset = self.preset_combo.currentText()
        if preset == "Custom":
            return
        elif preset == "Brain (Window: 80, Level: 40)":
            self.window = 80
            self.level = 40
        elif preset == "Subdural (Window: 130-300, Level: 50-100)":
            self.window = 130  # using the lower end of the range for simplicity
            self.level = 50
        elif preset == "Stroke (Window: 40, Level: 40)":
            self.window = 40
            self.level = 40
        elif preset == "Temporal Bones (Window: 2800, Level: 600)":
            self.window = 2800
            self.level = 600
        elif preset == "Soft Tissues (Window: 400, Level: 40)":
            self.window = 400
            self.level = 40
        elif preset == "Lungs (Window: 1500, Level: -600)":
            self.window = 1500
            self.level = -600
        elif preset == "Mediastinum (Window: 350, Level: 50)":
            self.window = 350
            self.level = 50
        elif preset == "Abdomen Soft Tissues (Window: 400, Level: 50)":
            self.window = 400
            self.level = 50
        elif preset == "Liver (Window: 150, Level: 30)":
            self.window = 150
            self.level = 30
        elif preset == "Spine Soft Tissues (Window: 250, Level: 50)":
            self.window = 250
            self.level = 50
        elif preset == "Bone (Window: 1800, Level: 400)":
            self.window = 1800
            self.level = 400

        self.window_input.setText(str(self.window))
        self.level_input.setText(str(self.level))
        self.update_slice(self.slice_slider.value())


def main():
    app = QApplication(sys.argv)
    
    # Dark mode stylesheet
    dark_stylesheet = """
        QMainWindow {
            background-color: #2b2b2b;
            color: #ffffff;
        }
        QWidget {
            background-color: #2b2b2b;
            color: #ffffff;
        }
        QLineEdit, QSlider, QPushButton, QLabel, QComboBox {
            background-color: #3c3f41;
            color: #ffffff;
            border: 1px solid #3c3f41;
            border-radius: 3px;
            padding: 5px;
        }
        QPushButton {
            background-color: #4a4a4a;
            border: 1px solid #4a4a4a;
        }
        QPushButton:hover {
            background-color: #5a5a5a;
        }
    """
    app.setStyleSheet(dark_stylesheet)

    viewer = NiftiViewer()
    viewer.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()

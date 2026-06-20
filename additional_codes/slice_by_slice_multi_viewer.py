import sys
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, rotate
from PyQt5.QtWidgets import QApplication, QMainWindow, QSlider, QVBoxLayout, QWidget, QFileDialog, QPushButton, QHBoxLayout, QRadioButton, QButtonGroup, QSizePolicy, QLabel, QProgressDialog
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import ListedColormap

plt.style.use('dark_background')

class NiftiViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setStyleSheet("""
            QMainWindow { background-color: #2b2b2b; }
            QPushButton { background-color: #444444; color: white; border: none; padding: 8px; }
            QSlider::groove:horizontal { height: 8px; background: #555555; }
            QSlider::handle:horizontal { background: #888888; border: none; width: 18px; }
            QRadioButton { color: white; }
            QLabel { color: white; }
        """)

        self.image_dir = None
        self.mask_dir = None
        self.pred_dir = None
        self.patient_files = []
        self.current_patient_index = 0
        self.current_class = None
        self.rotation_angle = 0

        self.class_colors = {
            1: "red", 2: "blue", 3: "green", 4: "yellow", 5: "purple",
            6: "orange", 7: "cyan", 8: "magenta", 9: "brown", 10: "pink",
            11: "gray", 12: "lime", 13: "indigo", 14: "violet", 15: "gold"
        }

        self.class_names = {
            1: "Spleen",
            2: "Right Kidney",
            3: "Left Kidney",
            4: "Gallbladder",
            5: "Esophagus",
            6: "Liver",
            7: "Stomach",
            8: "Aorta",
            9: "Postcava (Inferior Vena Cava)",
            10: "Pancreas",
            11: "Right Adrenal Gland",
            12: "Left Adrenal Gland",
            13: "Duodenum",
            14: "Bladder",
            15: "Prostate/Uterus"
        }


        self.setWindowTitle('Multi-class NIfTI Viewer - Dark Mode')
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)

        button_layout = QHBoxLayout()
        self.load_button = QPushButton('Load Directories')
        self.load_button.clicked.connect(self.load_directories)
        button_layout.addWidget(self.load_button)

        self.next_button = QPushButton('Next File')
        self.next_button.clicked.connect(self.next_file)
        button_layout.addWidget(self.next_button)

        self.save_button = QPushButton('Save Plot')
        self.save_button.clicked.connect(self.save_plot)
        button_layout.addWidget(self.save_button)

        self.rotate_button = QPushButton('Rotate 90°')
        self.rotate_button.clicked.connect(self.rotate_images)
        button_layout.addWidget(self.rotate_button)

        main_layout.addLayout(button_layout)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.update_slice)
        main_layout.addWidget(self.slider)

        h_layout = QHBoxLayout()
        main_layout.addLayout(h_layout)

        self.fig, self.axs = plt.subplots(1, 4, figsize=(12, 4))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        h_layout.addWidget(self.canvas)

        self.radio_layout = QVBoxLayout()
        h_layout.addLayout(self.radio_layout)

        self.radio_group = QButtonGroup(self)
        self.radio_group.buttonClicked.connect(self.update_class)

        self.apply_dark_mode_to_figure()
        self.data_loaded = False

        self.loading_dialog = QProgressDialog("Loading data...", None, 0, 100, self)
        self.loading_dialog.setWindowModality(Qt.WindowModal)
        self.loading_dialog.setAutoClose(True)
        self.loading_dialog.setCancelButton(None)
        self.loading_dialog.setMinimumDuration(0)

    def apply_dark_mode_to_figure(self):
        self.fig.patch.set_facecolor('#2b2b2b')
        for ax in self.axs:
            ax.set_facecolor('#2b2b2b')
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
            ax.title.set_color('white')

    def load_directories(self):
        self.image_dir = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        self.mask_dir = QFileDialog.getExistingDirectory(self, "Select Mask Directory")
        self.pred_dir = QFileDialog.getExistingDirectory(self, "Select Prediction Directory")

        if self.image_dir and self.mask_dir and self.pred_dir:
            self.patient_files = sorted(os.listdir(self.image_dir))
            self.current_patient_index = 0
            if self.patient_files:
                self.load_patient_data()

    def load_patient_data(self):
        self.loading_dialog.show()
        QTimer.singleShot(100, self._load_patient_data)

    def _load_patient_data(self):
        current_patient = self.patient_files[self.current_patient_index]

        image_path = os.path.join(self.image_dir, current_patient)
        mask_path = os.path.join(self.mask_dir, current_patient)
        pred_path = os.path.join(self.pred_dir, current_patient)

        try:
            self.loading_dialog.setValue(10)
            self.image_data = nib.load(image_path).get_fdata()
            self.loading_dialog.setValue(30)
            self.mask_data = nib.load(mask_path).get_fdata()
            self.loading_dialog.setValue(50)
            self.pred_data = nib.load(pred_path).get_fdata()
            self.loading_dialog.setValue(70)

            if len(self.pred_data.shape) != 3 or len(self.mask_data.shape) != 3 or len(self.image_data.shape) != 3:
                raise ValueError("The NIfTI files must be 3D volumes.")

            self.mask_data_resized =  zoom(self.mask_data, np.array(self.pred_data.shape) / np.array(self.mask_data.shape), order=0)
            self.image_data_resized = zoom(self.image_data, np.array(self.pred_data.shape) / np.array(self.image_data.shape), order=3)

            if self.mask_data_resized.shape != self.pred_data.shape:
                raise ValueError(f"Shape mismatch after resizing. Mask shape: {self.mask_data_resized.shape}, Prediction shape: {self.pred_data.shape}")

            self.slider.setMaximum(self.pred_data.shape[2] - 1)
            self.data_loaded = True

            unique_classes = np.unique(self.mask_data_resized)
            unique_classes = unique_classes[unique_classes != 0]  # Remove background class

            for i in reversed(range(self.radio_layout.count())): 
                self.radio_layout.itemAt(i).widget().setParent(None)

            for class_val in unique_classes:
                class_name = self.class_names.get(int(class_val), f"Class {class_val}")
                class_color = self.class_colors.get(int(class_val), "white")
                radio = QRadioButton(class_name)
                radio.setStyleSheet(f"color: {class_color};")
                self.radio_layout.addWidget(radio)
                self.radio_group.addButton(radio, int(class_val))

            if self.radio_group.buttons():
                self.radio_group.buttons()[0].setChecked(True)
                self.current_class = int(unique_classes[0])

            self.loading_dialog.setValue(90)
            self.update_slice()
            self.loading_dialog.setValue(100)

        except Exception as e:
            print(f"Error loading patient data: {e}")
            self.loading_dialog.close()

    def update_class(self, button):
        self.current_class = self.radio_group.id(button)
        self.update_slice()

    def update_slice(self):
        if not self.data_loaded:
            return

        current_slice = self.slider.value()

        for ax in self.axs:
            ax.clear()

        image_slice = np.rot90(self.image_data_resized[:, :, current_slice], k=self.rotation_angle // 90)
        mask_slice = np.rot90(self.mask_data_resized[:, :, current_slice], k=self.rotation_angle // 90)
        pred_slice = np.rot90(self.pred_data[:, :, current_slice], k=self.rotation_angle // 90)

        self.axs[0].imshow(image_slice, cmap='gray')
        self.axs[0].set_title('Image')

        # Create color maps for mask and prediction
        mask_colors = [self.class_colors.get(i, 'white') for i in range(int(mask_slice.max()) + 1)]
        pred_colors = [self.class_colors.get(i, 'white') for i in range(int(pred_slice.max()) + 1)]
        mask_cmap = ListedColormap(['black'] + mask_colors)
        pred_cmap = ListedColormap(['black'] + pred_colors)

        self.axs[1].imshow(mask_slice, cmap=mask_cmap)
        self.axs[1].set_title('Mask')

        self.axs[2].imshow(pred_slice, cmap=pred_cmap)
        self.axs[2].set_title('Prediction')

        if self.current_class is not None:
            tp = (pred_slice == self.current_class) & (mask_slice == self.current_class)
            fn = (pred_slice != self.current_class) & (mask_slice == self.current_class)
            fp = (pred_slice == self.current_class) & (mask_slice != self.current_class)

            result = np.zeros((*mask_slice.shape, 3), dtype=np.uint8)
            result[tp] = [0, 255, 0]    # Green for TP
            result[fn] = [255, 0, 0]    # Red for FN
            result[fp] = [0, 255, 255]  # Cyan for FP

            self.axs[3].imshow(result)
            self.axs[3].set_title(f'{self.class_names.get(self.current_class, f"Class {self.current_class}")} TP/FP/FN')

        for ax in self.axs:
            ax.axis('off')

        self.canvas.draw()

    def next_file(self):
        if self.current_patient_index < len(self.patient_files) - 1:
            self.current_patient_index += 1
            self.load_patient_data()

    def save_plot(self):
        if not self.data_loaded:
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Save Plot", "", "PNG Files (*.png);;All Files (*)")
        if file_path:
            self.fig.savefig(file_path, dpi=300, bbox_inches='tight')

    def rotate_images(self):
        if not self.data_loaded:
            return
        self.rotation_angle = (self.rotation_angle + 90) % 360
        self.update_slice()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Right:
            self.next_file()
        elif event.key() == Qt.Key_Left and self.current_patient_index > 0:
            self.current_patient_index -= 1
            self.load_patient_data()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.canvas.draw()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = NiftiViewer()
    viewer.show()
    sys.exit(app.exec_())
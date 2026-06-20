from vedo import load, Volume, show

nifti_path = r'C:\Rusab\results\amos_0008.nii'
mesh = Volume(nifti_path)

show(mesh)

# from vedo import load, Volume, show
# import numpy as np
# import nibabel as nib

# # Load the NIfTI volume
# nifti_path = r'C:\Rusab\Data\Test\fold_1\masks/amos_0070.nii'
# nifti_img = nib.load(nifti_path)
# nifti_data = nifti_img.get_fdata()
# nifti_affine = nifti_img.affine  # Get the affine transformation matrix
# nifti_header = nifti_img.header  # Get the original header

# # Define the lung window (typically used for CT imaging)
# lung_window_min = -200
# lung_window_max = 300

# # Apply the lung window
# windowed_data = np.clip(nifti_data, lung_window_min, lung_window_max)

# # Normalize the data to the range [0, 255] only if needed for display purposes (comment out if not needed)
# # windowed_data = ((windowed_data - lung_window_min) / (lung_window_max - lung_window_min)) * 255
# # windowed_data = windowed_data.astype(np.uint8)

# # Create a new NIfTI image with the modified data, preserving the original affine and header
# new_nifti_img = nib.Nifti1Image(windowed_data, affine=nifti_affine, header=nifti_header)

# # Convert the new NIfTI image to a format that can be used by vedo
# volume = Volume(new_nifti_img.get_fdata(), spacing=nifti_header.get_zooms())

# # Show the volume, preserving the original aspect ratio
# show(volume, axes=1)

# import sys
# from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout
# from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
# from vedo import Plotter, Volume

# class NiftiViewer(QWidget):
#     def __init__(self, nifti_path1, nifti_path2):
#         super().__init__()
#         self.initUI(nifti_path1, nifti_path2)
        
#     def initUI(self, nifti_path1, nifti_path2):
#         layout = QVBoxLayout(self)
        
#         # Create the QVTKRenderWindowInteractor
#         self.vtkWidget = QVTKRenderWindowInteractor(self)
#         layout.addWidget(self.vtkWidget)
        
#         # Create the vedo Plotter with the QVTKRenderWindowInteractor
#         self.plotter = Plotter(offscreen=False)
#         self.plotter.set_interactor(self.vtkWidget)
        
#         # Load the NIfTI volumes
#         volume1 = Volume(nifti_path1)
#         volume2 = Volume(nifti_path2)
        
#         # Show the volumes with titles
#         self.plotter.show(volume1, at=0, title="GT", interactive=False, resetcam=True)
#         self.plotter.show(volume2, at=1, title="Pred", interactive=False)
        
#         # Start the interactor
#         self.vtkWidget.Initialize()
#         self.vtkWidget.Start()
        
#         # Set window title and size
#         self.setWindowTitle('NIfTI Viewer')
#         self.setGeometry(100, 100, 1200, 600)

# def main(nifti_path1, nifti_path2):
#     app = QApplication(sys.argv)
#     viewer = NiftiViewer(nifti_path1, nifti_path2)
#     viewer.show()
#     sys.exit(app.exec_())


# if __name__ == '__main__':
#     nifti_path1 = r'C:\Rusab\Other_datasets\CT_scans\Processed_nifti\Data\Test\fold_1\masks\LUNG1-341.nii.gz'
#     nifti_path2 = r'C:\Rusab\results\lung_shohan_resnet18_unet/LUNG1-341.nii.gz'
#     main(nifti_path1, nifti_path2)

# from vedo import load, Volume, show

# # Load the two NIfTI volumes
# nifti_path1 = r'C:\Rusab\Other_datasets\CT_scans\Processed_nifti\Data\Test\fold_1\masks\LUNG1-341.nii.gz'
# nifti_path2 = r'C:\Rusab\results\lung_shohan_resnet18_unet/LUNG1-341.nii.gz'

# volume1 = Volume(nifti_path1)
# volume2 = Volume(nifti_path2)

# # Show the two volumes side by side
# show([volume1, volume2], shape=(1, 2), size=(1200, 600), axes=4)

# from vedo import Volume, Plotter

# # Load the two NIfTI volumes
# nifti_path1 = r'C:\Rusab\Other_datasets\CT_scans\Processed_nifti\Data\Test\fold_1\masks\LUNG1-341.nii.gz'
# nifti_path2 = r'C:\Rusab\results\lung_shohan_resnet18_unet/LUNG1-341.nii.gz'

# volume1 = Volume(nifti_path1)
# volume2 = Volume(nifti_path2)

# # Create two separate Plotter instances for independent control
# plt1 = Plotter(shape=(1, 1), size=(600, 600), title="GT", axes=4, pos=(0, 100))
# plt2 = Plotter(shape=(1, 1), size=(600, 600), title="Pred", axes=4, pos=(650, 100))

# # Show the first volume in the first window
# plt1.show(volume1, interactive=False)

# # Show the second volume in the second window
# plt2.show(volume2, interactive=True)

# # Keep the windows open
# plt1.interactive()
# plt2.interactive()


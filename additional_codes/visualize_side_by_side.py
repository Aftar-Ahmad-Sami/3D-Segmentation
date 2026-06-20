from vedo import Volume, Plotter

# Load the two NIfTI volumes
nifti_path1 = r'D:\sumon\processnfti\Data\Test\fold_1\masks\volume-0.nii.nii.gz'
nifti_path2 = r'D:\sumon\results\new_resnet18_Unet_liverNew1\Generated_Mask\fold_1\volume-0.nii.nii.gz'
#381
volume1 = Volume(nifti_path1)
volume2 = Volume(nifti_path2)

# Create two separate Plotter instances for independent control
plt1 = Plotter(shape=(1, 1), size=(600, 600), title="GT", axes=4, pos=(0, 100))
plt2 = Plotter(shape=(1, 1), size=(600, 600), title="Pred", axes=4, pos=(650, 100))

# Show the first volume in the first window
plt1.show(volume1, interactive=False)

# Show the second volume in the second window
plt2.show(volume2, interactive=True)

# Keep the windows open
plt1.interactive()
plt2.interactive()
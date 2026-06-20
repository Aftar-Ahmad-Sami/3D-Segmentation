
import os

class Config:
    # Data
    DATA_DIR = r'C:/Users/User/Downloads/Processed_nifti2/Data'
    
    # Model
    MODEL_NAME = "densenet121*SelfONN_Unet"
    FOLDER_NAME = "new_densenet121_SelfONN_Unet_LiverSegmentation"
    ENCODER_WEIGHTS = "imagenet"  # Use None for random initialization or "imagenet" for pretrained weights
    ENCODER_DEPTH = 5
    DECODER_ATTENTION = None
    IN_CHANNELS = 1
    Q_ORDER = 3
    CLASSES = 2
    STRIDES = ((2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2))
    
    # Training
    BATCH_SIZE = 1
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.0001
    PATIENCE = 10
    IMAGE_SIZE = (96, 224, 224) #Every dimension must be divisible by 2^Depth
    LOSS = 'JaccardLoss'
    MODE = 'multiclass'
    FOLDS = [1, 5]
    
    # Paths
    SAVE_DIR = r'C:/Users/User/Downloads/Processed_nifti2/Results'

    SAVE_DIR = os.path.join(SAVE_DIR, FOLDER_NAME.replace('*', '_'))

config = Config()

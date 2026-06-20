import segmentation_models_pytorch_3d as smp
from config import config
import selfonn_decoders

def get_loss():
    loss_dict = {
        'DiceLoss': smp.losses.DiceLoss,
        'JaccardLoss': smp.losses.JaccardLoss,
        'FocalLoss': smp.losses.FocalLoss,
        'LovaszLoss': smp.losses.LovaszLoss,
        'SoftBCEWithLogitsLoss': smp.losses.SoftBCEWithLogitsLoss,
        'TverskyLoss': smp.losses.TverskyLoss,
        'SoftCrossEntropyLoss': smp.losses.SoftCrossEntropyLoss,
        'MCCLoss': smp.losses.MCCLoss,
    }

    loss = loss_dict[config.LOSS](config.MODE, classes = range(1, config.CLASSES))
    
    return loss



def get_model():
    encoder_name, decoder_name = config.MODEL_NAME.split('*')

    dec_dict = {
        'Unet': smp.Unet,
        'UnetPlusPlus' : smp.UnetPlusPlus,
        'MAnet' : smp.MAnet,
        'Linknet' : smp.Linknet,
        'FPN' : smp.FPN,
        'PSPNet' : smp.PSPNet,
        'PAN' : smp.PAN,
        'DeepLabV3' : smp.DeepLabV3,
        'DeepLabV3Plus' : smp.DeepLabV3Plus,
        'SelfONN_Unet': selfonn_decoders.SelfONN_Unet
        # 'Unet3Plus' : Unet3Plus_SMP.Unet3Plus,
        # 'SelfONN_Unet' : SelfONN_decoders.SelfONNUnet,
        # 'SelfONN_UnetPlusPlus' : SelfONN_decoders.SelfONNUnetPlusPlus,
        # 'SelfONN_ResUnet' : SelfONN_decoders.SelfONN_ResUnet,
        # 'SelfONN_FPN' : SelfONN_decoders.SelfONN_FPN,
        # 'SelfONN_DeepLabV3' : deeplabv3_selfonn_model.SelfONN_DeepLabV3,
        # 'SelfONN_DeepLabV3Plus' : deeplabv3_selfonn_model.SelfONN_DeepLabV3Plus,
        # 'SelfONN_CSCAUnet' : SelfONN_decoders.SelfONN_CSCAUnet,
        # 'CSCAUnet' : SMP_CSCAUNet.CSCAUnet,
    }

    print('Training with', config.MODEL_NAME,'\n')

    if 'Unet' in decoder_name:
        if 'SelfONN' in decoder_name:
            model = dec_dict[decoder_name](
            encoder_name=encoder_name,
            encoder_weights=config.ENCODER_WEIGHTS,
            encoder_depth=config.ENCODER_DEPTH,
            decoder_attention_type=config.DECODER_ATTENTION,
            in_channels=config.IN_CHANNELS,
            classes=config.CLASSES,
            strides=config.STRIDES,
            q_order = config.Q_ORDER
            )

        else:
            model = dec_dict[decoder_name](
            encoder_name=encoder_name,
            encoder_weights=config.ENCODER_WEIGHTS,
            encoder_depth=config.ENCODER_DEPTH,
            decoder_attention_type=config.DECODER_ATTENTION,
            in_channels=config.IN_CHANNELS,
            classes=config.CLASSES,
            strides=config.STRIDES,
            )
    else:
        if 'SelfONN' in decoder_name:
            model = dec_dict[decoder_name](
            encoder_name=encoder_name,
            encoder_weights=config.ENCODER_WEIGHTS,
            in_channels=config.IN_CHANNELS,
            classes=config.CLASSES,
            strides=config.STRIDES,
            q_order = config.Q_ORDER
            )

        else:
            model = dec_dict[decoder_name](
            encoder_name=encoder_name,
            encoder_weights=config.ENCODER_WEIGHTS,
            in_channels=config.IN_CHANNELS,
            classes=config.CLASSES,
            strides=config.STRIDES,
        )



    # model = smp.Unet(
    #     encoder_name=encoder_name,
    #     encoder_weights=config.ENCODER_WEIGHTS,
    #     in_channels=config.IN_CHANNELS,
    #     classes=config.CLASSES,
    #     strides=config.STRIDES,
    #     #activation= 'sigmoid' if config.MODE == 'binary' else None
    # )
    return model
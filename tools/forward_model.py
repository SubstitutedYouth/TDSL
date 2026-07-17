from imports import *


def forward_model(model: nn.Module, x_rgb, x_d, x_ir, modality):
    if modality == 'RGB':
        return model(x_rgb)
    if modality == 'D':
        return model(x_d)
    # if modality == 'IR':
    #     return model(x_ir)
    if modality == 'RGBD':
        return model(x_rgb, x_d)
    # if modality == 'RGBIR':
    #     return model(x_rgb)
    if modality == 'RGBIR':
        return model(x_rgb, x_ir)
    if modality == 'RGBDIR':
        # print(x_rgb, x_d, x_ir)
        # print(x_rgb.shape, x_d.shape, x_ir.shape)
        return model(x_rgb, x_d, x_ir)
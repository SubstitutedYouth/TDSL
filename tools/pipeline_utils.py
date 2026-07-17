import random

import cv2
import numpy as np
import torch


class Normalization(object):
    def __init__(self, keys=None):
        """
        Initialize the Normalization class with an optional list of keys to process.
        """
        self.keys = keys

    def __call__(self, sample):
        """
        Normalize images in the sample to the range [-1, 1] using the formula:
        image = (image - 127.5) / 128
        """
        for key, image in sample.items():
            # Check if a key list is provided and if the key is in the list, otherwise process all keys
            if self.keys is not None and key not in self.keys:
                continue
            if isinstance(image, np.ndarray) and image.ndim == 3:
                sample[key] = (image - 127.5) / 128
        return sample


class RandomHorizontalFlip(object):
    def __init__(self, keys=None):
        """
        Initialize the RandomHorizontalFlip class with an optional list of keys to process.
        """
        self.keys = keys

    def __call__(self, sample):
        """
        Horizontally flip the given Image randomly with a probability of 0.5.
        """
        new_sample = {}
        e = random.random()
        if e > 0.5:
            return sample
        for key, image in sample.items():
            # Check if a key list is provided and if the key is in the list, otherwise process all keys
            if self.keys is not None and key not in self.keys:
                new_sample[key] = image
                continue
            if isinstance(image, np.ndarray) and image.ndim == 3:
                new_image = cv2.flip(image, 1)
                new_sample[key] = new_image
            else:
                new_sample[key] = image
        return new_sample

class ToTensor(object):
    """
    Convert ndarrays in sample to Tensors.
    """

    def __call__(self, sample):
        # 创建一个新的字典来存储转换后的样本
        new_sample = {}

        # 遍历sample字典中的所有键
        for key, value in sample.items():
            # 检查值是否是numpy数组
            if isinstance(value, np.ndarray):
                # 将numpy数组转换为torch.Tensor
                # 如果是图像数据，还需要交换颜色通道的顺序
                if value.ndim == 3:  # 假设三维数组是图像数据
                    # 交换颜色通道，然后转换为Tensor
                    new_sample[key] = torch.from_numpy(value[:, :, ::-1].copy().transpose((2, 0, 1))).float()
                else:
                    # 对于非图像数据，直接转换为Tensor
                    new_sample[key] = torch.from_numpy(value).float()
            else:
                # 如果不是numpy数组，直接复制原始数据
                new_sample[key] = value

        return new_sample
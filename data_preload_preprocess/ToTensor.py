import torch
import numpy as np


class ToTensor(object):
    """
        Convert ndarrays in sample to Tensors.
        process only one batch every time
    """

    def __call__(self, sample):
        # image_x, image_x_depth, image_x_ir, \
        #     image_x_ir_HOG, image_x_ir_PLGF, \
        #     spoofing_label, map_x1, domain = sample['image_x'], \
        #     sample['image_x_depth'], \
        #     sample['image_x_ir'], \
        #     sample['image_x_ir_HOG'], \
        #     sample['image_x_ir_PLGF'], \
        #     sample['spoofing_label'], \
        #     sample['map_x1'], \
        #     sample['domain']
        image_x, image_x_depth, image_x_ir, \
            spoofing_label, map_x1, domain = sample['image_x'], \
            sample['image_x_depth'], \
            sample['image_x_ir'], \
            sample['spoofing_label'], \
            sample['map_x1'], \
            sample['domain']

        # swap color axis because
        # numpy image: (batch_size) x H x W x C
        # torch image: (batch_size) x C X H X W
        image_x = image_x[:, :, ::-1].transpose((2, 0, 1))
        image_x = np.array(image_x)

        image_x_depth = image_x_depth[:, :, ::-1].transpose((2, 0, 1))
        image_x_depth = np.array(image_x_depth)

        image_x_ir = image_x_ir[:, :, ::-1].transpose((2, 0, 1))
        image_x_ir = np.array(image_x_ir)


        map_x1 = np.array(map_x1)

        spoofing_label_np = np.array([0], dtype=np.longlong)
        spoofing_label_np[0] = spoofing_label

        return {'image_x': torch.from_numpy(image_x.astype(float)).float(),
                'image_x_depth': torch.from_numpy(image_x_depth.astype(float)).float(),
                'image_x_ir': torch.from_numpy(image_x_ir.astype(float)).float(),
                # 'image_x_ir_HOG': torch.from_numpy(image_x_ir_HOG.astype(float)).float(),
                # 'image_x_ir_PLGF': torch.from_numpy(image_x_ir_PLGF.astype(float)).float(),
                'spoofing_label': torch.from_numpy(spoofing_label_np.astype(np.int_)).long(),
                'map_x1': torch.from_numpy(map_x1.astype(float)).float(),
                'domain': torch.tensor(domain)}

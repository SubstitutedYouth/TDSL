import numpy as np
import random
import cv2


class RandomHorizontalFlip(object):
    """Horizontally flip the given Image randomly with a probability of 0.5."""

    def __call__(self, sample):
        # image_x, image_x_depth, image_x_ir, \
        #     image_x_ir_HOG, image_x_ir_PLGF, \
        #     spoofing_label, map_x1,domain = sample['image_x'], \
        #                                   sample['image_x_depth'], \
        #                                   sample['image_x_ir'], \
        #                                   sample[
        #                                       'image_x_ir_HOG'], \
        #                                   sample[
        #                                       'image_x_ir_PLGF'], \
        #                                   sample['spoofing_label'], \
        #                                   sample['map_x1'],\
        #                                 sample['domain']
        image_x, image_x_depth, image_x_ir, \
            spoofing_label, map_x1, domain = \
            sample['image_x'], \
            sample['image_x_depth'], \
            sample['image_x_ir'], \
            sample['spoofing_label'], \
            sample['map_x1'], \
            sample['domain']

        new_image_x = np.zeros((224, 224, 3))
        new_image_x_depth = np.zeros((224, 224, 3))
        new_image_x_ir = np.zeros((224, 224, 3))

        # new_image_x_ir_HOG = np.zeros((224, 224, 3))
        # new_image_x_ir_PLGF = np.zeros((224, 224, 3))

        p = random.random()
        if p < 0.5:
            # print('Flip')

            new_image_x = cv2.flip(image_x, 1)
            new_image_x_depth = cv2.flip(image_x_depth, 1)
            new_image_x_ir = cv2.flip(image_x_ir, 1)

            # new_image_x_ir_HOG = cv2.flip(image_x_ir_HOG, 1)
            # new_image_x_ir_PLGF = cv2.flip(image_x_ir_PLGF, 1)

            return {'image_x': new_image_x, 'image_x_depth': new_image_x_depth, 'image_x_ir': new_image_x_ir,
                    # 'image_x_ir_HOG': new_image_x_ir_HOG, 'image_x_ir_PLGF': new_image_x_ir_PLGF,
                    'spoofing_label': spoofing_label, 'map_x1': map_x1, 'domain': domain}
        else:
            # print('no Flip')
            return {'image_x': image_x, 'image_x_depth': image_x_depth, 'image_x_ir': image_x_ir,
                    # 'image_x_ir_HOG': image_x_ir_HOG, 'image_x_ir_PLGF': image_x_ir_PLGF,
                    'spoofing_label': spoofing_label, 'map_x1': map_x1, 'domain': domain}

class Normaliztion(object):
    """
        same as mxnet, normalize into [-1, 1]
        image = (image - 127.5)/128
    """

    def __call__(self, sample):
        # image_x, image_x_depth, image_x_ir, image_x_ir_HOG, image_x_ir_PLGF, spoofing_label, map_x1 = sample['image_x'], \
        #     sample['image_x_depth'], \
        #     sample['image_x_ir'], \
        #     sample['image_x_ir_HOG'], \
        #     sample['image_x_ir_PLGF'], \
        #     sample['spoofing_label'], \
        #     sample['map_x1']
        image_x, image_x_depth, image_x_ir, spoofing_label, map_x1, domain = sample['image_x'], \
            sample['image_x_depth'], \
            sample['image_x_ir'], \
            sample['spoofing_label'], \
            sample['map_x1'], \
            sample['domain']

        new_image_x = (image_x - 127.5) / 128  # [-1,1]
        new_image_x_depth = (image_x_depth - 127.5) / 128  # [-1,1]
        new_image_x_ir = (image_x_ir - 127.5) / 128  # [-1,1]

        # new_image_x_ir_HOG = (image_x_ir_HOG - 127.5) / 128  # [-1,1]
        # new_image_x_ir_PLGF = (image_x_ir_PLGF - 127.5) / 128  # [-1,1]

        return {'image_x': new_image_x, 'image_x_depth': new_image_x_depth, 'image_x_ir': new_image_x_ir,
                # 'image_x_ir_HOG': new_image_x_ir_HOG, 'image_x_ir_PLGF': new_image_x_ir_PLGF,
                'spoofing_label': spoofing_label, 'map_x1': map_x1, 'domain':domain}

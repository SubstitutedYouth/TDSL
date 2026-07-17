"""
This module is rewritten from torch.utils.data.dataset.
The function of this module is to read image from dataset
for test.
"""
import pandas as pd
import cv2
import numpy as np
from torch.utils.data import Dataset
import os
from data_preload_preprocess.dataset_dirs import root_dir_dict, info_dict_train, info_dict_val

class Flexible_Multi_Domain_Spoofing_valtest(Dataset):
    def __init__(self, data_list=['WMCA', 'USC', 'CeFA', 'SURF'], transform=None, missing_modal=None, get_type='all'):
        super(Flexible_Multi_Domain_Spoofing_valtest, self).__init__()
        self.get_type = get_type
        self.len = 0
        # print(self.landmarks_frame, len(self.landmarks_frame))
        self.root_dir_dict = root_dir_dict
        self.info_dict = info_dict_val
        self.transform = transform
        # print(len(self.landmarks_frame))
        self.dir_list = []
        """仿照single-side 每个domain的假是一类，所有true是一类"""
        self.domain_id = {
            "True": 0,
            "WMCA": 1,
            "CeFA": 2,
            "SURF": 3,
            "USC": 4
        }
        self.missing_modal = missing_modal
        if 'WMCA' in data_list:
            self.load_WMCA(self.info_dict['WMCA'])
        if 'SURF' in data_list:
            self.load_SURF(self.info_dict['SURF'])
        if 'CeFA' in data_list:
            self.load_CeFA(self.info_dict['CeFA'])
        if 'USC' in data_list:
            self.load_USC(self.info_dict['USC'])

    def __len__(self):
        return len(self.dir_list)

    def load_WMCA(self, info_list):
        landmarks_frame = pd.read_csv(info_list, delimiter=' ', header=None)
        for idx in range(len(landmarks_frame)):
            video_name = str(landmarks_frame.iloc[idx, 0])
            video_name = video_name.replace('WMCA-Image/R_CDIT/', '')

            rgb_path = video_name[:-14] + 'color/' + video_name[-8:]
            depth_path = video_name[:-14] + 'depth/' + video_name[-8:]
            ir_path = video_name[:-14] + 'ir/' + video_name[-8:]

            # HOG_ir_path = video_name[:-14] + 'HOG_ir/' + video_name[-8:]
            # PLGF_ir_path = video_name[:-14] + 'PLGF_ir/' + video_name[-8:]

            rgb_path = os.path.join(self.root_dir_dict['WMCA'], rgb_path)
            depth_path = os.path.join(self.root_dir_dict['WMCA'], depth_path)
            ir_path = os.path.join(self.root_dir_dict['WMCA'], ir_path)

            # HOG_ir_path = os.path.join(self.root_dir_dict['WMCA'], HOG_ir_path)
            # PLGF_ir_path = os.path.join(self.root_dir_dict['WMCA'], PLGF_ir_path)
            spoofing_label = landmarks_frame.iloc[idx, 3]
            if self.get_type == 'pos' and spoofing_label == 0:
                continue
            if self.get_type == 'neg' and spoofing_label == 1:
                continue
            if self.missing_modal is not None:
                if 'D' in self.missing_modal:
                    depth_path = None
                if 'IR' in self.missing_modal:
                    ir_path = None
                    HOG_ir_path = None
                    PLGF_ir_path = None

            """WMCA中spoofing_label为0的是假脸，为1的是真脸"""
            self.dir_list.append({
                "image_x": rgb_path,
                "image_x_depth": depth_path,
                "image_x_ir": ir_path,
                # "image_x_ir_HOG": HOG_ir_path,
                # "image_x_ir_PLGF": PLGF_ir_path,
                "spoofing_label": spoofing_label,
                "domain": 'WMCA'
            })
            # print(rgb_path)

    def load_CeFA(self, info_list):
        landmarks_frame = pd.read_csv(info_list, delimiter=' ', header=None)
        for idx in range(len(landmarks_frame)):
            video_name = str(landmarks_frame.iloc[idx, 0])
            video_name = self.root_dir_dict['CeFA'] + video_name

            # rgb_path = video_name
            # depth_path = video_name.replace('/color/', '/depth/')
            # ir_path = video_name.replace('/color/', '/ir/')
            #
            # HOG_ir_path = video_name.replace('/color/', '/HOG_ir/')
            # PLGF_ir_path = video_name.replace('/color/', '/PLGF_ir/')
            rgb_path = video_name
            depth_path = video_name.replace('/profile/', '/depth/')
            ir_path = video_name.replace('/profile/', '/ir/')

            # HOG_ir_path = video_name.replace('/profile/', '/HOG_ir/')
            # PLGF_ir_path = video_name.replace('/profile/', '/PLGF_ir/')
            if self.missing_modal is not None:
                if 'D' in self.missing_modal:
                    depth_path = None
                if 'IR' in self.missing_modal:
                    ir_path = None
                    HOG_ir_path = None
                    PLGF_ir_path = None

            spoofing_label = landmarks_frame.iloc[idx, 3]
            if self.get_type == 'pos' and spoofing_label == 0:
                continue
            if self.get_type == 'neg' and spoofing_label == 1:
                continue
            """WMCA中spoofing_label为0的是假脸，为1的是真脸"""
            self.dir_list.append({
                "image_x": rgb_path,
                "image_x_depth": depth_path,
                "image_x_ir": ir_path,
                # "image_x_ir_HOG": HOG_ir_path,
                # "image_x_ir_PLGF": PLGF_ir_path,
                "spoofing_label": spoofing_label,
                "domain": 'CeFA'
            })

    def load_SURF(self, info_list):
        """CASIA_SURF中spoofing_label为0的是假脸，为1的是真脸"""
        landmarks_frame = pd.read_csv(info_list, delimiter=' ', header=None)
        for idx in range(len(landmarks_frame)):
            video_name = str(landmarks_frame.iloc[idx, 0])
            video_name = video_name.replace('CASIA-SURF-CROP/', self.root_dir_dict['SURF'])

            rgb_path = video_name
            depth_path = video_name.replace('/color/', '/depth/')
            ir_path = video_name.replace('/color/', '/ir/')

            # HOG_ir_path = video_name.replace('/color/', '/HOG_ir/')
            # PLGF_ir_path = video_name.replace('/color/', '/PLGF_ir/')

            if self.missing_modal is not None:
                if 'D' in self.missing_modal:
                    depth_path = None
                if 'IR' in self.missing_modal:
                    ir_path = None
                    HOG_ir_path = None
                    PLGF_ir_path = None

            spoofing_label = landmarks_frame.iloc[idx, 3]
            if self.get_type == 'pos' and spoofing_label == 0:
                continue
            if self.get_type == 'neg' and spoofing_label == 1:
                continue
            """WMCA中spoofing_label为0的是假脸，为1的是真脸"""
            self.dir_list.append({
                "image_x": rgb_path,
                "image_x_depth": depth_path,
                "image_x_ir": ir_path,
                # "image_x_ir_HOG": HOG_ir_path,
                # "image_x_ir_PLGF": PLGF_ir_path,
                "spoofing_label": spoofing_label,
                "domain": 'SURF'
            })

    def load_USC(self, info_list):
        """USC中spoofing_label为0的是假脸，为1的是真脸"""
        landmarks_frame = pd.read_csv(info_list, delimiter='	', header=None)
        for idx in range(len(landmarks_frame)):
            video_name = str(landmarks_frame.iloc[idx, 0]).split('.npz')[0]

            rgb_path = video_name + '/color.jpg'
            depth_path = video_name + '/depth.jpg'
            ir_path = video_name + '/ir.jpg'

            # if not os.path.exists(rgb_path):
            #     continue

            # HOG_ir_path = video_name + '/HOG_ir.jpg'
            # PLGF_ir_path = video_name + '/PLGF_ir.jpg'

            rgb_path = os.path.join(self.root_dir_dict['USC'], rgb_path)
            depth_path = os.path.join(self.root_dir_dict['USC'], depth_path)
            ir_path = os.path.join(self.root_dir_dict['USC'], ir_path)

            # HOG_ir_path = os.path.join(self.root_dir_dict['USC'], HOG_ir_path)
            # PLGF_ir_path = os.path.join(self.root_dir_dict['USC'], PLGF_ir_path)
            spoofing_label = landmarks_frame.iloc[idx, 1]

            if self.missing_modal is not None:
                if 'D' in self.missing_modal:
                    depth_path = None
                if 'IR' in self.missing_modal:
                    ir_path = None
                    HOG_ir_path = None
                    PLGF_ir_path = None
            if self.get_type == 'pos' and spoofing_label == 0:
                continue
            if self.get_type == 'neg' and spoofing_label == 1:
                continue
            """WMCA中spoofing_label为0的是假脸，为1的是真脸"""
            self.dir_list.append({
                "image_x": rgb_path,
                "image_x_depth": depth_path,
                "image_x_ir": ir_path,
                # "image_x_ir_HOG": HOG_ir_path,
                # "image_x_ir_PLGF": PLGF_ir_path,
                "spoofing_label": spoofing_label,
                "domain": 'USC'
            })

    def __getitem__(self, idx):
        spoofing_label = self.dir_list[idx]['spoofing_label']
        image_x, map_x1 = self.get_single_image_x_RGB(self.dir_list[idx]['image_x'])
        image_x_depth = self.get_single_image_x(self.dir_list[idx]['image_x_depth'])
        image_x_ir = self.get_single_image_x(self.dir_list[idx]['image_x_ir'])
        # image_x_ir_HOG = self.get_single_image_x(self.dir_list[idx]['image_x_ir_HOG'])
        # image_x_ir_PLGF = self.get_single_image_x(self.dir_list[idx]['image_x_ir_PLGF'])

        if spoofing_label == 1:  # real
            spoofing_label = 1  # real
        else:  # fake
            spoofing_label = 0
            map_x1 = np.zeros((28, 28))

        sample = {'image_x': image_x, 'image_x_depth': image_x_depth, 'image_x_ir': image_x_ir,
                  # 'image_x_ir_HOG': image_x_ir_HOG, 'image_x_ir_PLGF': image_x_ir_PLGF,
                  'map_x1': map_x1, 'spoofing_label': spoofing_label, 'domain': self.domain_id[self.dir_list[idx]['domain']]}

        if self.transform:
            sample = self.transform(sample)

        sample['domain'] = self.domain_id[self.dir_list[idx]['domain']]
        return sample

    def get_single_image_x_RGB(self, image_path):

        image_x = np.zeros((224, 224, 3))
        binary_mask = np.zeros((28, 28))

        # RGB
        image_x_temp = cv2.imread(image_path)

        # cv2.imwrite('temp.jpg', image_x_temp)

        image_x = cv2.resize(image_x_temp, (224, 224))

        image_x_temp_gray = cv2.imread(image_path, 0)
        image_x_temp_gray = cv2.resize(image_x_temp_gray, (28, 28))
        for i in range(28):
            for j in range(28):
                if image_x_temp_gray[i, j] > 0:
                    binary_mask[i, j] = 1
                else:
                    binary_mask[i, j] = 0

        return image_x, binary_mask

    def get_single_image_x(self, image_path):
        if image_path is None:
            image_x = np.zeros((224, 224, 3))
        else:
            # RGB
            image_x_temp = cv2.imread(image_path)

            # cv2.imwrite('temp.jpg', image_x_temp)

            image_x = cv2.resize(image_x_temp, (224, 224))

        return image_x

from imports import *
from project_config2 import training_config as config
from data_preload_preprocess.train_dataset import Flexible_Multi_Domain_Spoofing_train
from data_preload_preprocess.test_dataset import Flexible_Multi_Domain_Spoofing_valtest
from data_preload_preprocess.RandomHorizontalFlip import RandomHorizontalFlip
from data_preload_preprocess.ToTensor import ToTensor
from data_preload_preprocess.normalization import Normaliztion


train_data_pos = Flexible_Multi_Domain_Spoofing_train(
    ['CeFA'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="pos"
)
train_data_neg = Flexible_Multi_Domain_Spoofing_train(
    ['CeFA'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="neg"
)
test_data_pos = Flexible_Multi_Domain_Spoofing_valtest(
    ['CeFA'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="pos"
)
test_data_neg = Flexible_Multi_Domain_Spoofing_valtest(
    ['CeFA'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="pos"
)
print("CeFA:", len(train_data_pos), "/", len(train_data_neg), "  ", len(test_data_pos), "/", len(test_data_neg))
train_data_pos = Flexible_Multi_Domain_Spoofing_train(
    ['WMCA'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="pos"
)
train_data_neg = Flexible_Multi_Domain_Spoofing_train(
    ['WMCA'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="neg"
)
test_data_pos = Flexible_Multi_Domain_Spoofing_valtest(
    ['WMCA'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="pos"
)
test_data_neg = Flexible_Multi_Domain_Spoofing_valtest(
    ['WMCA'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="neg"
)
print("WMCA:", len(train_data_pos), "/", len(train_data_neg), "  ", len(test_data_pos), "/", len(test_data_neg))

train_data_pos = Flexible_Multi_Domain_Spoofing_train(
    ['SURF'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="pos"
)
train_data_neg = Flexible_Multi_Domain_Spoofing_train(
    ['SURF'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="neg"
)
test_data_pos = Flexible_Multi_Domain_Spoofing_valtest(
    ['SURF'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="pos"
)
test_data_neg = Flexible_Multi_Domain_Spoofing_valtest(
    ['SURF'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="neg"
)
print("SURF:", len(train_data_pos), "/", len(train_data_neg), "  ", len(test_data_pos), "/", len(test_data_neg))

train_data_pos = Flexible_Multi_Domain_Spoofing_train(
    ['USC'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="pos"
)
train_data_neg = Flexible_Multi_Domain_Spoofing_train(
    ['USC'],
    transforms.Compose([RandomHorizontalFlip(),
                        ToTensor(), Normaliztion()]),
    get_type="neg"
)
test_data_pos = Flexible_Multi_Domain_Spoofing_valtest(
    ['USC'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="pos"
)
test_data_neg = Flexible_Multi_Domain_Spoofing_valtest(
    ['USC'],
    transforms.Compose([Normaliztion(), ToTensor()]),
    get_type="neg"
)
print("USC:", len(train_data_pos), "/", len(train_data_neg), "  ", len(test_data_pos), "/", len(test_data_neg))


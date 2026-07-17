"""
This file contains the configs for:
model
train(datasets learning rate...)
test.
"""
from imports import *

# model training config
class training_config:
    k = 3
    lr = 3e-6 * math.sqrt(k)            # learning rate
    total_batchsize = int(8 * k)
    accumulation_steps = 2
    batchsize = total_batchsize // accumulation_steps             # batch size
    test_batchsize = 32
    weight_decay = 0.00005                # adam weight decay
    # weight_decay = 0.001
    epochs = 300                        # training epochs
    log = "log"                         # log file name
    num_worker = 4              # dataloader workers
    test_num_worker = 4
    model = "v13"                        # model name
    seed = 42                           # global random seed
    label = "frozen_both"

    train = ["WMCA", "USC", "SURF"]       # training datasets
    test = ["CeFA"]                       # testing datasets
    # train = ["CeFA", "USC", "SURF"]       # training datasets
    # test = ["WMCA"]                       # testing datasets
    # train = ["CeFA", "WMCA", "SURF"]      # training datasets
    # test = ["USC"]  # testing datasets
    # train = ["CeFA", "USC", "WMCA"]       # training datasets
    # test = ["SURF"]                       # testing datasets
    desc = "preprocess_test1_3train1test"  # description of the model

    # train = ["CeFA", "WMCA"]              # training datasets
    # test = ["SURF", "USC"]                # testing datasets
    # train = ["SURF", "USC"]               # training datasets
    # test = ["CeFA", "WMCA"]               # testing datasets
    # desc = "preprocess_test3_2train2test"  # description of the model

    # train = ["WMCA_no_D", "USC_no_D", "SURF_no_D"]        # training datasets
    # test = ["CeFA"]                                       # testing datasets
    # train = ["CeFA_no_D", "USC_no_D", "SURF_no_D"]        # training datasets
    # test = ["WMCA"]                                       # testing datasets
    # train = ["CeFA_no_D", "WMCA_no_D", "SURF_no_D"]       # training datasets
    # test = ["USC"]                                        # testing datasets
    # train = ["CeFA_no_D", "USC_no_D", "WMCA_no_D"]        # training datasets
    # test = ["SURF"]                                       # testing datasets
    # desc = "preprocess_test1_missing_D"                   # description of the model

    # train = ["WMCA_no_IR", "USC_no_IR", "SURF_no_IR"]     # training datasets
    # test = ["CeFA"]                                       # testing datasets
    # train = ["CeFA_no_IR", "USC_no_IR", "SURF_no_IR"]     # training datasets
    # test = ["WMCA"]                                       # testing datasets
    # train = ["CeFA_no_IR", "WMCA_no_IR", "SURF_no_IR"]    # training datasets
    # test = ["USC"]                                        # testing datasets
    # train = ["CeFA_no_IR", "USC_no_IR", "WMCA_no_IR"]     # training datasets
    # test = ["SURF"]                                       # testing datasets
    # desc = "preprocess_test1_missing_IR"  # description of the model

    # train = ["WMCA_no_D_IR", "USC_no_D_IR", "SURF_no_D_IR"]     # training datasets
    # test = ["CeFA"]                                       # testing datasets
    # train = ["CeFA_no_D_IR", "USC_no_D_IR", "SURF_no_D_IR"]  # training datasets
    # test = ["WMCA"]  # testing datasets
    # train = ["CeFA_no_D_IR", "WMCA_no_D_IR", "SURF_no_D_IR"]    # training datasets
    # test = ["USC"]                                        # testing datasets
    # train = ["CeFA_no_D_IR", "USC_no_D_IR", "WMCA_no_D_IR"]     # training datasets
    # test = ["SURF"]                                       # testing datasets
    # desc = "preprocess_test1_missing_D_IR"  # description of the model

    # desc = "test1_2train2test"      # description of the model
    # desc = "test1_3train1test"  # description of the model

    gpu = [2]                  # gpu number to be used
    load = False                        # if load weights before training
    load_dir = "/data/chiqingyong/projects/project/logs_and_saves2/v13#preprocess_test1_3train1test#label-full_train#train-['CeFA', 'USC', 'WMCA']#test-['SURF']#/model.pth"
    ACER = None           # used if load=True
    AUC = None


# model testing config
class test_config:
    k = 8
    batchsize = int(8 * k)                   # batch size
    log = "log"                         # log file name
    num_worker = 32                       # dataloader workers
    model = "v1"                        # model name
    seed = 42                           # global random seed
    modality = "RGBDIR"                  # RGB/D/IR or their combination
    test = ["WMCA", "USC", "SURF"]      # test datasets
    desc = "test"                       # description of the model
    gpu = [0, 1, 2, 3]               # gpu number to be used


# model init config
class model_config:
    first_device = training_config.gpu[0]
    in_chans = 3
    drop_rate = 0.3
    attn_drop_rate = 0.3
    norm_layer = nn.LayerNorm
    # MoE
    n_experts = 16
    topK = 3
    n_layer = 7





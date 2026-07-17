from __future__ import print_function, division
import signal
import traceback
from imports import *
from tqdm import tqdm
from data_preload_preprocess.normalization import Normaliztion
from data_preload_preprocess.RandomHorizontalFlip import RandomHorizontalFlip
from data_preload_preprocess.ToTensor import ToTensor
from data_preload_preprocess.train_dataset import Flexible_Multi_Domain_Spoofing_train
from data_preload_preprocess.test_dataset import Flexible_Multi_Domain_Spoofing_valtest
from io_block import IO_block
from tools.utils_FAS_MultiModal import setup_seed
from project_config2 import training_config as config
from models2.get_model import get_model
logs_root = "/data/chiqingyong/projects/project/logs_and_saves2"


def train_one_epoch(model, optim, criterion, dataloader, epoch, io_block):
    model.train()
    total_loss = 0.0

    loop = tqdm(enumerate(dataloader), total=len(dataloader), position=0, dynamic_ncols=True)
    loop.set_description(f'Train Epoch [{epoch}/{config.epochs}]')
    for batch_index, sample in loop:
        ###########################################
        '''          get input data             '''
        ###########################################
        spoof_label = sample['spoofing_label'].cuda(config.gpu[0])  # [batch_size]
        spoof_label = spoof_label.squeeze(-1)

        inputs_rgb = sample['image_x']  # [batch_size,3,224,224]
        inputs_depth = sample['image_x_depth']  # [batch_size,3,224,224]
        inputs_ir = sample['image_x_ir']  # [batch_size,3,224,224]
        domain = sample["domain"]

        ###########################################
        '''          front forward              '''
        ###########################################
        if int(config.model[1:]) >= 9:
            logits = model(inputs_rgb, inputs_depth, inputs_ir, spoof_label, domain)
        else:
            logits = model(inputs_rgb, inputs_depth, inputs_ir, spoof_label)

        # loss_MIX = criterion(logits['MIX'], spoof_label)

        # loss = loss_MIX + torch.sum(logits['loss'])
        # additional loss
        loss = torch.sum(logits['loss']) / config.accumulation_steps

        total_loss += loss.item()

        loss.backward()

        # check if any parameter's grad is nan
        # check, parameters = check_parameters_grad_NAN(model)
        # if check:
        #     io_block.log(f'Train Epoch [{epoch}]: find NAN grad')
        #     io_block.log(parameters)
        #     exit(-1)
        if (batch_index + 1) % config.accumulation_steps == 0 or batch_index + 1 == len(dataloader):
            optim.step()
            optim.zero_grad()
        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader)
    io_block.write_to_tensorboard('train/loss', avg_loss, global_step=epoch)
    io_block.log(f'[TRAIN]epoch:{epoch}, loss:{avg_loss}')


def test_one_epoch(model: nn.Module, criterion, dataloader, epoch, io_block, tags: str, save_model=False):
    model.eval()
    all_map_scores = []
    all_model_judges = []
    total_loss = 0.0
    loop = tqdm(enumerate(dataloader), total=len(dataloader), position=0, dynamic_ncols=True)
    loop.set_description(f'{tags} Epoch [{epoch}/{config.epochs}]')
    for batch_index, sample in loop:
        ###########################################
        '''          get input data             '''
        ###########################################
        spoof_label = sample['spoofing_label'].cuda(config.gpu[0])
        spoof_label = spoof_label.squeeze(-1)

        inputs_rgb = sample['image_x']  # [batch_size,3,224,224]
        inputs_depth = sample['image_x_depth']  # [batch_size,3,224,224]
        inputs_ir = sample['image_x_ir']  # [batch_size,3,224,224]
        domain = sample["domain"]

        ###########################################
        '''          front forward              '''
        ###########################################
        with torch.no_grad():
            if int(config.model[1:]) >= 9:
                logits = model(inputs_rgb, inputs_depth, inputs_ir, domain=domain)
            else:
                logits = model(inputs_rgb, inputs_depth, inputs_ir)

            loss_MIX = criterion(logits['MIX'], spoof_label)

            loss = loss_MIX

            io_block.calculate_model_judge(logits, spoof_label)
            io_block.calculate_model_judge_other(logits, spoof_label)

            total_loss += loss.item()

        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader)
    io_block.write_to_tensorboard(f'{tags}/loss', avg_loss, global_step=epoch)
    # calculate model performance in this epoch, and save model
    io_block.calculate_model_performance(model.module, tags, epoch, save_model)
    io_block.calculate_model_performance_other(model.module, tags, epoch, save_model)


def train(io_block, hparams, model, dataloader_train, dataloader_test):

    ###########################################
    '''               init trainer          '''
    ###########################################
    # optim = AdaFactor(model.parameters(),lr=config.lr)
    optim = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss().cuda(config.gpu[0])
    for epoch in range(1, config.epochs + 1):  # loop over the dataset multiple times
        ###########################################
        '''            train                   '''
        ##########################################
        train_one_epoch(model, optim, criterion, dataloader_train, epoch, io_block)

        ################################################
        '''           test                           '''
        ###############################################
        test_one_epoch(model, criterion, dataloader_test, epoch, io_block, config.test,
                       save_model=True)

    io_block.add_split_line_to_file()
    io_block.log(f'train finished, model saved')
    io_block.save_model(model.module, "final_save")

    # visulize_model(model, [train_data, test  _data],
    #                [str(args.train), str(args.test)],
    #                800,
    #                io_block,
    #                expert2token=False)

    # io_block.add_hparams(hparams)


def setup_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def train_preparation():
    setup_seed(config.seed)

    ###########################################
    '''                init data            '''
    ###########################################
    train_data = Flexible_Multi_Domain_Spoofing_train(
        config.train,
        transforms.Compose([RandomHorizontalFlip(),
                            ToTensor(), Normaliztion()]),
        drop_modal_rate=0
    )
    test_data = Flexible_Multi_Domain_Spoofing_valtest(
        config.test,
        transforms.Compose([Normaliztion(), ToTensor()]),
    )
    dataloader_train = DataLoader(
        train_data,
        batch_size=config.batchsize,
        shuffle=True,
        num_workers=config.num_worker
    )
    dataloader_test = DataLoader(
        test_data,
        batch_size=config.test_batchsize,
        shuffle=False,
        num_workers=config.test_num_worker
    )

    ###########################################
    '''                hparams          '''
    ###########################################
    hparams = {
        'label': config.label,
        'train': config.train,
        'test': config.test,
    }
    run_name = config.model + "#" + config.desc + "#"
    for k, v in hparams.items():
        run_name += f"{k}-{v}#"

    ###########################################
    '''             init io_block          '''
    ###########################################
    io_block = IO_block(logs_root, run_name, config.log, model_tensorboard=True, model_save=True)
    # log hyper params
    io_block.log(f'lr={config.lr}')
    io_block.log(f'weight_decay={config.weight_decay}')
    io_block.log(f'batch_size={config.batchsize}')
    io_block.add_split_line_to_file()

    ###########################################
    '''                init model          '''
    ###########################################
    model = get_model(config.model).cuda(config.gpu[0])
    io_block.log(model.get_init_information())
    io_block.add_split_line_to_file()
    if config.load:
        # load weights and train
        io_block.load_model(model, config.load_dir, device=config.gpu[0])
        if config.ACER:  # != None
            io_block.add_metric('ACER', config.ACER)
        if config.AUC:
            io_block.add_metric('AUC', config.AUC)
    model = torch.nn.DataParallel(model, config.gpu)

    return io_block, hparams, model, dataloader_train, dataloader_test


def segfault_sig_process(signum, frame):
    print(f"get sig{signum}")
    print("trace back")
    traceback.print_exc(frame)
    exit(-1)


def usr1_sig_process(signum, frame, io_block, model):
    print(f"get sig {signum}")
    print(f"save model and exit")
    io_block.save_model(model.module)
    exit(1)


if __name__ == "__main__":
    io_block, hparams, model, dataloader_train, dataloader_test = train_preparation()
    ###########################################
    '''            signal process            '''
    ###########################################
    # signal.signal(signal.SIGSEGV, segfault_sig_process)
    usr1_sig_process_partial = partial(usr1_sig_process, io_block=io_block, model=model)
    signal.signal(signal.SIGUSR1, usr1_sig_process_partial)
    # faulthandler.enable()
    train(io_block, hparams, model, dataloader_train, dataloader_test)



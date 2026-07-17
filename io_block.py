"""
This block is to do some IO operations:
log，
model saving and loading,
tensorboard
"""
import os
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from tools.time_diff_str import time_diff_str
import torch.nn.functional as F
from tools.visualize_utils import embedding_tsne, plot_tsne
import shutil
from tools.performance import performances


class IO_block:
    def __init__(
            self,
            save_root: str = os.path.join(os.path.dirname(__file__), "logs_and_saves"),
            run_name: str = 'run',
            log_name: str = "log",
            model_name: str = "model",
            tensorboard_port: str = "6677",
            model_save: bool = False,
            model_tensorboard: bool = False
    ):
        """
        :param save_root: the root dir all file saved in
        :param run_name: the label to sign the different experiments, sub_dir in root
        :param log_name: log file name
        :param model_name: model file name
        :param tensorboard_port: the port tensorboard start on
        :param model_save: if save the model
        :param model_tensorboard: if written to tensorboard
        """
        self.save_root = save_root
        self.run_name = run_name
        self.model_save = model_save
        self.model_tensorboard = model_tensorboard
        self.save_dir = os.path.join(self.save_root, self.run_name)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        self.log_name = log_name if log_name.endswith(".txt") else (log_name + ".txt")
        if model_save:
            self.model_name = model_name if model_name.endswith(".pth") else (model_name + ".pth")

        # log file save path
        self.log_path = os.path.join(self.save_dir, self.log_name)
        self.log_file = open(self.log_path, 'w')

        # model save path
        if self.model_save:
            self.model_save_file = os.path.join(self.save_dir, self.model_name)

        # tensorboard
        if model_tensorboard:
            self.metrics = {
                'ACER': float('inf'),
                'AUC': float(0),
                'HTER': float(1.0)
            }
            self.tensorboard_log_path = os.path.join(self.save_dir, 'tensorboard')
            if not os.path.exists(self.tensorboard_log_path):
                os.makedirs(self.tensorboard_log_path)
            self.clear_directory(self.tensorboard_log_path)
            self.tensorboardWriter = SummaryWriter(log_dir=self.tensorboard_log_path)
            # for performances calculate
            self.all_map_scores = []
            self.all_model_judges = []
            self.all_map_scores_other = []
            self.all_model_judges_other = []

        # log title
        self.start_time = time.time()
        self.add_split_line_to_file()
        self.log(f'exp: {self.log_name}')
        self.log(f'run name: {run_name}')
        if model_tensorboard:
            self.log(
                f"tensorboard command: \ntensorboard --logdir=\"{self.tensorboard_log_path}\" --port={tensorboard_port} --bind_all")
        self.add_split_line_to_file()
        self.log_file.flush()
        # self.tsne_embedding_trained = []
        # self.tsne_y1 = []
        # self.tsne_y2 = []

    def __del__(self):
        self.log_file.close()

    def save_model(self, model, name=None):
        """
        save the model if model_save is True while initializing
        :param model: the model you want to save
        :param name: model save name, default: name given while initializing
        """
        if not self.model_save:
            print("This block is initialized not to save model")
            self.log("save fail: This IO_block is initialized not to save model!")
            return
        if name is None:
            torch.save(model.state_dict(), self.model_save_file)
            # log saving operation
            self.log(f'Model saved to {self.model_save_file}')
        else:
            torch.save(model.state_dict(), os.path.join(self.save_dir, f'{name}.pth'))
            self.log(f'Model saved to {os.path.join(self.save_dir, f'{name}.pth')}')

    def load_model(self, model, dir=None, device='cuda'):
        """
        load model from file
        :param model: model to load.
        :param dir: the path to load
        :param device: device to load model，"cpu" or (gpu id)(int).
        """
        # ensure the model is in device
        model.cuda(device)

        # load weights
        if dir is None:
            model.load_state_dict(torch.load(self.model_save_file, map_location="cuda:" + str(device)))
            # log loading operation
            self.log(f'Model loaded from {self.model_save_file}')
        else:
            model.load_state_dict(torch.load(dir, map_location="cuda:" + str(device)))
            self.log(f'Model loaded from {dir}')

        return model

    def log(self, content: str):
        nowTime_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
        diffTime_str = time_diff_str(self.start_time, time.time())
        log_content = '[{}] running time:{} | {}\n'.format(nowTime_str, diffTime_str, content)
        self.log_file.write(log_content)
        self.log_file.flush()

    def add_split_line_to_file(self):
        self.log_file.write('--------------------------------------------------------------------------------------\n')
        self.log_file.flush()

    ####################################################################################
    # --------------------------- tensorboard functions ------------------------------##
    ####################################################################################
    def write_to_tensorboard(self, tag: str, scalar_value, global_step: int = None, walltime: float = None,
                             new_style: bool = False, double_precision: bool = False):
        if not self.model_tensorboard:
            print("This block is initialized not to use tensorboard")
            self.log("save fail: This IO_block is initialized not to use tensorboard!")
            return
        self.tensorboardWriter.add_scalar(tag=tag,
                                          scalar_value=scalar_value,
                                          global_step=global_step,
                                          walltime=walltime,
                                          new_style=new_style,
                                          double_precision=double_precision)
        self.tensorboardWriter.flush()

    def add_hparams(self, hparam_dict):
        if not self.model_tensorboard:
            print("This block is initialized not to use tensorboard")
            self.log("save fail: This IO_block is initialized not to use tensorboard!")
            return
        self.tensorboardWriter.add_hparams(hparam_dict, self.metrics)
        self.tensorboardWriter.flush()

    def add_metric(self, tag: str, value: float):
        if not self.model_tensorboard:
            print("This block is initialized not to use tensorboard")
            self.log("save fail: This IO_block is initialized not to use tensorboard!")
            return
        self.metrics[tag] = value

    def add_figure(self, tag: str, figure, global_step: int = None, walltime: float = None, close: bool = True):
        if not self.model_tensorboard:
            print("This block is initialized not to use tensorboard")
            self.log("save fail: This IO_block is initialized not to use tensorboard!")
            return
        self.tensorboardWriter.add_figure(tag=tag,
                                          figure=figure,
                                          global_step=global_step,
                                          walltime=walltime,
                                          close=close)
        self.tensorboardWriter.flush()

    def calculate_model_judge(self, logits, label):
        model_judge = logits['MIX']  # [b, 2]
        for test_batch in range(model_judge.shape[0]):
            map_score = 0.0
            map_score += F.softmax(logits['MIX'])[test_batch][1]
            self.all_map_scores.append('{} {}\n'.format(map_score, label[test_batch]))
            self.all_model_judges.append(
                f"{logits['MIX'][test_batch][0]} {logits['MIX'][test_batch][1]} {map_score} {label[test_batch]}\n")

    def calculate_model_performance(self, model, tags, epoch, save_model=True):
        # save the model judge
        save_root = self.save_dir
        with open(os.path.join(save_root, 'cls_model_judge_score.txt'), 'w') as file:
            file.writelines(self.all_map_scores)
            self.all_map_scores = []
            file.flush()
        with open(os.path.join(save_root, 'cls_model_judge.txt'), 'w') as file:
            file.writelines(self.all_model_judges)
            self.all_model_judges = []
            file.flush()
        # load the model judge and calculate
        metrics = performances(os.path.join(save_root, 'cls_model_judge_score.txt'))

        # 记录性能指标到 TensorBoard
        for k, v in metrics.items():
            self.write_to_tensorboard(f'{tags}/{k}', v, global_step=epoch)

        if metrics["AUC"] > self.metrics['AUC']:
            for k, v in metrics.items():
                self.add_metric(k, v)
            if save_model:
                self.save_model(model)
            self.log(f'AUC:{metrics["AUC"]},HTER:{metrics["HTER"]}')

    def calculate_model_judge_other(self, logits, label):
        model_judge = logits['other_judge']  # [b, 2, n_layer]
        model_judge = model_judge.permute(2, 0, 1)  # [n_layer, b, 2]
        if len(self.all_map_scores_other) == 0:
            for i in range(model_judge.shape[0]):
                self.all_map_scores_other.append([])
                self.all_model_judges_other.append([])
        for test_layer in range(model_judge.shape[0]):
            all_map_scores = []
            all_model_judges = []
            judge_this_layer = model_judge[test_layer]
            for test_batch in range(model_judge.shape[1]):
                map_score = 0.0
                map_score += F.softmax(judge_this_layer)[test_batch][1]
                all_map_scores.append('{} {}\n'.format(map_score, label[test_batch]))
                all_model_judges.append(
                    f"{judge_this_layer[test_batch][0]} {judge_this_layer[test_batch][1]} {map_score} {label[test_batch]}\n")
            self.all_map_scores_other[test_layer].extend(all_map_scores)
            self.all_model_judges_other[test_layer].extend(all_model_judges)  # list[ list ]

    def calculate_model_performance_other(self, model, tags, epoch, save_model=True):
        # save the model judge
        save_root = os.path.join(self.save_dir, "judge_save")
        if not os.path.exists(save_root):
            os.makedirs(save_root)
        self.clear_directory(save_root)
        layers = len(self.all_model_judges_other)
        for layer_i in range(layers):
            with open(os.path.join(save_root, f'cls_model_judge_score_{layer_i}.txt'), 'w') as file:
                file.writelines(self.all_map_scores_other[layer_i])
                file.flush()
            with open(os.path.join(save_root, f'cls_model_judge_{layer_i}.txt'), 'w') as file:
                file.writelines(self.all_model_judges_other[layer_i])
                file.flush()
            # load the model judge and calculate
            metrics = performances(os.path.join(save_root, f'cls_model_judge_score_{layer_i}.txt'))

            # 记录性能指标到 TensorBoard
            for k, v in metrics.items():
                self.write_to_tensorboard(f'{tags}/layer{layer_i}/{k}', v, global_step=epoch)
        self.all_map_scores_other = []
        self.all_model_judges_other = []

    def clear_directory(self, path):
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f'Failed to delete {file_path}. Reason: {e}')
                self.log(f'Failed to delete {file_path}. Reason: {e}')

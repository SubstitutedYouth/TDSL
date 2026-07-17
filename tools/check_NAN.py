from imports import *
from models.v4.model import model


def check_parameters_NAN(model: nn.Module, path=None, load=False):
    if load:
        assert path is not None
        model.load_state_dict(torch.load(path, map_location=list(model.state_dict().values())[0].device))
    NAN_dict = {}
    for name, parameters in model.named_parameters():
        if torch.isnan(parameters).any():
            NAN_dict[name] = parameters

    if len(NAN_dict) != 0:
        return True, NAN_dict
    else:
        return False, None

def check_parameters_grad_NAN(model):
    NAN_list = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and torch.isnan(parameter.grad).any():
            NAN_list[name] = parameter.grad
    if len(NAN_list) != 0:
        return True, NAN_list
    else:
        return False, None

if __name__ == '__main__':
    path = "/data/chiqingyong/projects/project/logs_and_saves/v4#v4_test_cross_dataset#modality-RGBDIR#train-['WMCA', 'USC', 'SURF']#test-['CeFA']#/model.pth"
    model = model()
    check, dict = check_parameters_NAN(model, path, load=True)
    print(check)
    if check:
        print(dict)


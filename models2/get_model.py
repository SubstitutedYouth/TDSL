from models2.v1.model import model as model_v1
from models2.v2.model import model as model_v2
from models2.v3.model import model as model_v3
from models2.v4.model import model as model_v4
from models2.v5.model import model as model_v5
from models2.v6.model import model as model_v6
from models2.v7.model import model as model_v7
from models2.v8.model import model as model_v8
from models2.v9.model import model as model_v9
from models2.v10.model import model as model_v10
from models2.v11.model import model as model_v11
from models2.v12.model import model as model_v12
from models2.v13.model import model as model_v13
from models2.v14.model import model as model_v14


def get_model(name: str):
    if name == "v1":
        return model_v1()
    elif name == "v2":
        return model_v2()
    elif name == "v3":
        return model_v3()
    elif name == "v4":
        return model_v4()
    elif name == "v5":
        return model_v5()
    elif name == "v6":
        return model_v6()
    elif name == "v7":
        return model_v7()
    elif name == "v8":
        return model_v8()
    elif name == "v9":
        return model_v9()
    elif name == "v10":
        return model_v10()
    elif name == "v11":
        return model_v11()
    elif name == "v12":
        return model_v12()
    elif name == "v13":
        return model_v13()
    elif name == "v14":
        return model_v14()

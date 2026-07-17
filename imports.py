"""
Some libs this project may rely on
"""

# std libs
import math
import os
import numpy as np
import random
from typing import Callable, Any
from functools import partial

# torch
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Subset

# others
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from timm.layers import DropPath

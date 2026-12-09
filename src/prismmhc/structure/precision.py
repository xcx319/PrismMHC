from __future__ import annotations

import os

import numpy as np

import torch

def numerical_settings():
 os.environ['HF_HUB_OFFLINE']='1'
 torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 return dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
  torch_threads=torch.get_num_threads(),matmul_precision=torch.get_float32_matmul_precision(),
  cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)

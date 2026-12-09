from __future__ import annotations

import torch

from torch.utils._pytree import tree_map, tree_flatten

def sync():torch.cuda.synchronize()

class GraphCall:
 def __init__(self,fn,args):
  self.fn=fn;self.args=tree_map(lambda x:x.clone() if isinstance(x,torch.Tensor) else x,args)
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(2):self.outputs=fn(*self.args)
  torch.cuda.current_stream().wait_stream(stream);sync()
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph):self.outputs=fn(*self.args)
  sync()
 def __call__(self,*args):
  src,_=tree_flatten(args);dst,_=tree_flatten(self.args)
  for a,b in zip(src,dst):
   if isinstance(b,torch.Tensor):b.copy_(a)
  self.graph.replay();return self.outputs

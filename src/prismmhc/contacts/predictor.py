"""Six-channel contact probabilities from raw six-view features."""
import json,hashlib
import numpy as np
import torch
from prismmhc.resources import resource
from .model import ContactFusion

class ContactPredictor:
    def __init__(self,device='cpu'):
        self.device=torch.device(device);self.root=resource('contacts')
        self.spec=json.loads((self.root/'release.json').read_text())
        if not np.isclose(sum(self.spec['weights'].values()),1,atol=1e-12,rtol=0):raise ValueError('Invalid contact ensemble')
        self.models={};self.norm={}
        for name,item in self.spec['backbones'].items():
            path=self.root/item['normalization']['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['normalization']['sha256']:raise ValueError('Contact normalization checksum mismatch')
            with np.load(path) as values:self.norm[name]=(values['mean'].copy(),values['sd'].copy())
            group=[]
            for member in item['models']:
                path=self.root/member['path']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=member['sha256']:raise ValueError('Contact checkpoint checksum mismatch')
                saved=torch.load(path,map_location='cpu',weights_only=False)
                model=ContactFusion(item['attention_dim']);model.load_state_dict(saved['state'],strict=True)
                group.append(model.to(self.device).eval().requires_grad_(False))
            self.models[name]=group

    @torch.inference_mode()
    def predict(self,attention_by_member,shared_normalized,batch_size=16384):
        """Shared columns: normalized pretrained attention450, peptideAA20, MHCAA20, position6, chemistry16."""
        shared=np.asarray(shared_normalized,np.float32)
        if shared.ndim!=2 or shared.shape[1]!=512 or not np.isfinite(shared).all():raise ValueError('Expected finite [residue_pairs,512] shared features')
        if batch_size<1:raise ValueError('Positive batch size required')
        total=np.zeros((len(shared),6),np.float64)
        for name,models in self.models.items():
            raw=np.asarray(attention_by_member[name]);mean,sd=self.norm[name]
            if raw.shape!=(len(shared),len(mean)) or not np.isfinite(raw).all():raise ValueError(f'Invalid attention features: {name}')
            for lo in range(0,len(shared),batch_size):
                a=((raw[lo:lo+batch_size].astype(np.float64)-mean)/sd).astype(np.float32)
                x=torch.from_numpy(np.concatenate([a,shared[lo:lo+batch_size]],1)).to(self.device)
                member_predictions=[torch.sigmoid(m(x)).cpu().numpy().astype(np.float32) for m in models]
                group=np.mean(member_predictions,axis=0,dtype=np.float64).astype(np.float32)
                total[lo:lo+len(x)]+=self.spec['weights'][name]*group
        return total.astype(np.float32)

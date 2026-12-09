"""Final EL probability ensemble and transformed-affinity ensemble."""
import gc,json
import numpy as np
import torch
from prismmhc.resources import resource,project_root
from .model import BindingModel

AMINO_ACIDS=frozenset('ACDEFGHIKLMNPQRSTVWY')

def tokenize(peptides,alleles,sequences,tokenizer,family):
    if not peptides or len(peptides)!=len(alleles):raise ValueError('Aligned nonempty peptide and allele lists required')
    rows=[];pad=tokenizer.pad_token_id
    separator=tokenizer.eos_token_id if family=='esm2' else tokenizer.chain_break_token_id
    for peptide,allele in zip(peptides,alleles):
        if not 8<=len(peptide)<=15 or set(peptide)-AMINO_ACIDS:raise ValueError('Peptides must contain 8–15 canonical uppercase residues')
        if allele not in sequences:raise ValueError(f'Unsupported allele: {allele}')
        mhc=tokenizer.encode(sequences[allele][:346],add_special_tokens=False)
        mhc=mhc[:346]+[pad]*max(0,346-len(mhc))
        pep=tokenizer.encode(peptide,add_special_tokens=False)
        rows.append([tokenizer.cls_token_id]+mhc+[separator]+pep+[tokenizer.eos_token_id]+[pad]*(15-len(pep)))
    return torch.tensor(rows,dtype=torch.long)

class BindingPredictor:
    def __init__(self,device='cpu'):
        self.device=torch.device(device)
        self.members=json.loads((project_root()/'config/models.json').read_text())['binding']
        self.sequences=json.loads(resource('structure/sequences.json').read_text())
        for key in ['el_weight','ba_weight']:
            if not np.isclose(sum(x[key] for x in self.members),1,atol=1e-12,rtol=0):raise ValueError('Invalid ensemble weights')

    def load_member(self,member):
        saved=torch.load(resource(member['checkpoint']),map_location='cpu',weights_only=False)
        model=BindingModel(saved['config'])
        model.load_state_dict(saved['state_dict'],strict=True)
        return model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self,peptides,alleles,batch_size=16):
        if batch_size<1:raise ValueError('Positive batch size required')
        n=len(peptides)
        if n==0 or n!=len(alleles):raise ValueError('Aligned nonempty inputs required')
        result={'el_probability':np.zeros(n,np.float64),'ba_score':np.zeros(n,np.float64)}
        scores={}
        for member in self.members:
            model=self.load_member(member);el=[];ba=[]
            for start in range(0,n,batch_size):
                tokens=tokenize(peptides[start:start+batch_size],alleles[start:start+batch_size],self.sequences,model.tokenizer,member['family']).to(self.device)
                with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
                    features=model.extract_features(tokens)
                    el.append(torch.sigmoid(model.classifier(features)[:,0]).float().cpu().numpy())
                    ba.append(model.ba_head(features)[:,0].float().cpu().numpy())
            ep,bp=np.concatenate(el),np.concatenate(ba)
            scores[member['id']]={'el_probability':ep,'ba_score':bp}
            result['el_probability']+=member['el_weight']*ep
            result['ba_score']+=member['ba_weight']*bp
            del model;gc.collect()
            if self.device.type=='cuda':torch.cuda.empty_cache()
        if not all(np.isfinite(result[k]).all() for k in result):raise RuntimeError('Nonfinite binding output')
        return {**result,'members':scores}

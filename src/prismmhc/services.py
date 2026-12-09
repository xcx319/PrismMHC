"""Serialized model services for a website worker."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
import numpy as np
import torch
from .resources import resource

class PredictionService:
    """One instance per process; CUDA graph buffers are protected by a lock."""
    def __init__(self,device='cpu'):
        self.device=device;self._lock=RLock();self._binding=None
        self._structure=None;self._contacts=None;self._imm=None

    def binding(self,peptides,alleles):
        from .binding import BindingPredictor
        with self._lock:
            if self._binding is None:self._binding=BindingPredictor(self.device)
            return self._binding.predict(peptides,alleles)

    def structure(self,peptide,allele):
        if self.device!='cuda:0':raise ValueError('Structure inference requires cuda:0; select the physical GPU in the worker environment')
        from .structure.inputs import SequenceInputs
        from .structure.predictor import FastPredictor
        with self._lock:
            inputs=SequenceInputs([{'peptide':peptide,'allele':allele}])
            if self._structure is None:self._structure=FastPredictor()
            with TemporaryDirectory(prefix='prismmhc_') as temp:
                path=Path(temp)/'structure.pdb'
                result=self._structure.predict(inputs,0,path)
                return {'peptide':peptide,'allele':allele,'pdb':path.read_text(),
                        'peptide_atom14':result['export'].tolist(),
                        'chemical_mask':result['mask'][:len(peptide)].tolist(),
                        'source':'PrismMHC-AA','scaffold_source':'canonical_HLA_scaffold'}

    def contacts(self,attention_by_member,shared_normalized):
        from .contacts import ContactPredictor
        with self._lock:
            if self._contacts is None:self._contacts=ContactPredictor(self.device)
            return self._contacts.predict(attention_by_member,shared_normalized)

    def immunogenicity(self,batch):
        from .immunogenicity import load_members,score_features
        with self._lock:
            if self._imm is None:self._imm=load_members(resource('immunogenicity/ensemble.json'),self.device)
            spec,models=self._imm
            required={'edge','tokens','pa','ma','pm','views'}
            if set(batch)!=required:raise ValueError('Prepared IMM feature contract required')
            def move(value):
                if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
                tensor=torch.as_tensor(value,device=self.device)
                if not torch.isfinite(tensor).all():raise ValueError('Nonfinite IMM features')
                return tensor
            prepared=move(batch)
            score,logits=score_features(prepared,spec,models)
            if not np.isfinite(score).all():raise RuntimeError('Nonfinite IMM output')
            return {'score':score,'member_logits':logits}

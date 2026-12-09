from __future__ import annotations

import json

from pathlib import Path

import numpy as np

from prismmhc.resources import resource

from .chemistry import restype_order, restype_atom14_mask, restype_1to3, restype_name_to_atom14_names

def shifted_bank(bank,allele):
    raw=bank[allele+'__atom14'];mask=bank[allele+'__mask'].astype(bool)
    sc=np.zeros_like(raw,dtype=np.float32);sm=np.zeros_like(mask)
    sc[:-2]=raw[2:];sm[:-2]=mask[2:]
    if not np.array_equal(sm[:,1],np.arange(180)<int(sm[:,1].sum())):
        raise ValueError('Deployment requires contiguous MHC CA mask: '+allele)
    return sc,sm

class SequenceInputs:
    """Only online inputs. There is deliberately no target accessor or sidecar."""
    
    def __init__(self,rows):
        self.target_access_attempts=0
        self.rows=[dict(peptide=r['peptide'],allele=r['allele']) for r in rows]
        self.seq=json.loads(resource('structure/sequences.json').read_text());self.bank=dict(np.load(resource('structure/scaffold_bank.npz')))

        self.donors=json.loads(resource('structure/scaffold_donors.json').read_text())
        for row in self.rows:
            seq,allele=row['peptide'],row['allele']
            if not 8<=len(seq)<=15 or any(a not in restype_1to3 for a in seq):raise ValueError('Canonical peptide length8–15 required')
            if allele not in self.seq or allele+'__atom14' not in self.bank:raise ValueError('Allele lacks the frozen exact-allele scaffold')

    def __getattr__(self,key):
        if key=='targets':
            self.target_access_attempts+=1
            raise AssertionError('Serving prediction attempted native label access')
        raise AttributeError(key)
    def inputs(self,indices):
        rows=[self.rows[i] for i in indices];lengths=np.asarray([len(r['peptide']) for r in rows]);pm=np.arange(15)[None]<lengths[:,None]
        rt=np.full((len(rows),15),20,np.int64)
        for j,r in enumerate(rows):rt[j,:lengths[j]]=[restype_order[a] for a in r['peptide']]
        cm=np.asarray(restype_atom14_mask)[rt].astype(bool)&pm[...,None]
        values=[shifted_bank(self.bank,r['allele']) for r in rows];sc=np.stack([v[0] for v in values]);sm=np.stack([v[1] for v in values])
        return dict(t_mhc_ca=sc[:,:,1],pep_mask=pm,mhc_mask=sm[:,:,1],scaffold_atom14_mhc=sc,
                    scaffold_mask_mhc=sm,chemical_mask=cm,res_types_pep=rt)

def write_pdb(path,peptide,allele,coords,chemical_mask,online_inputs,query_index):
    structural=online_inputs.inputs([query_index]);sc=structural['scaffold_atom14_mhc'][0];sm=structural['scaffold_mask_mhc'][0]
    donor=online_inputs.donors[allele]
    lines=[f'REMARK 900 PEPTIDE PREDICTION CONDITIONED ON {allele}\n',
           'REMARK 900 CHAIN A IS THE FROZEN CANONICAL SCAFFOLD DONOR\n'];serial=1
    for chain,sequence,xyz,mask in [('A',donor['sequence'][2:][:len(sc)],sc,sm),('C',peptide,coords,chemical_mask)]:
        for i,aa in enumerate(sequence):
            names=restype_name_to_atom14_names[restype_1to3[aa]]
            for j,atom in enumerate(names):
                if not atom or not mask[i,j]:continue
                x,y,z=xyz[i,j]
                lines.append(f'ATOM  {serial:5d} {atom:>4s} {restype_1to3[aa]:3s} {chain}{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {atom[0]:>2s}\n');serial+=1
        lines.append('TER\n')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(lines)+'END\n')

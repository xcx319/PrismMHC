"""Fixed preprocessing of the shared contact feature views."""
import numpy as np
from prismmhc.resources import resource

def shared_features(pretrained_attention,peptide_identity,mhc_identity,positions,chemistry):
    raw=np.asarray(pretrained_attention,np.float64)
    if raw.ndim!=2 or raw.shape[1]!=450:raise ValueError('Expected 450 pretrained attention channels')
    with np.load(resource('contacts/shared_normalization.npz')) as norm:
        attention=((raw-norm['pretrained_mean'])/norm['pretrained_sd']).astype(np.float32)
    views=[attention]
    for value,width in [(peptide_identity,20),(mhc_identity,20),(positions,6),(chemistry,16)]:
        array=np.asarray(value,np.float32)
        if array.shape!=(len(raw),width):raise ValueError('Invalid contact view shape')
        views.append(array)
    result=np.concatenate(views,axis=1)
    if not np.isfinite(result).all():raise ValueError('Nonfinite contact features')
    return result

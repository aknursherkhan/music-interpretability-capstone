"""Portable float32 inference; same standard/TopK/ReLU math as SAE Lens 5.3.2."""
import json
from pathlib import Path
import torch
from .common import sha, REQUESTED, ACTUAL, STEPS

SHAPES = {'W_enc': (1024,4096), 'W_dec': (4096,1024), 'b_enc': (4096,), 'b_dec': (1024,)}

def validate_weights(weights):
    if set(weights) != set(SHAPES): raise ValueError('Unexpected model tensor keys')
    for k, shape in SHAPES.items():
        x = weights[k]
        if tuple(x.shape) != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError('Invalid weights: '+k)

class SAE(torch.nn.Module):
    def __init__(self, weights, device='cpu'):
        super().__init__()
        validate_weights(weights)
        for k,v in weights.items(): self.register_buffer(k, v.to(device))
        self.eval()
    @torch.inference_mode()
    def sparse(self, x):
        x = x.to(device=self.W_enc.device, dtype=torch.float32)
        pre = (x-self.b_dec) @ self.W_enc + self.b_enc
        if not torch.isfinite(pre).all(): raise ValueError('Nonfinite preactivations')
        top = torch.topk(pre, k=32, dim=-1)
        return top.indices, top.values.relu()
    @torch.inference_mode()
    def encode(self, x):
        i,v = self.sparse(x)
        return torch.zeros((len(x),4096),device=v.device).scatter_(-1,i,v)

def load(root, device='cpu'):
    root=Path(root); meta=json.loads((root/'artifact.json').read_text())
    expected={'architecture':'standard','d_in':1024,'d_sae':4096,'activation_fn':'topk',
              'activation_fn_kwargs':{'k':32},'apply_b_dec_to_input':True,
              'normalize_activations':'none','dtype':'float32','layer':6}
    if meta['schema'] != 1 or meta['config'] != expected:
        raise ValueError('Unsupported inference configuration')
    if meta['counter'] != dict(requested_vectors=REQUESTED,actual_vectors=ACTUAL,optimizer_steps=STEPS):
        raise ValueError('Not the completed frozen model')
    if sha(root/'weights.pt') != meta['weights_sha256']: raise ValueError('Weights checksum mismatch')
    w=torch.load(root/'weights.pt',map_location='cpu',weights_only=True)
    return SAE(w,device),meta

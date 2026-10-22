"""Direct released config and runner; no custom optimization implementation."""
import bootstrap
import random
from types import SimpleNamespace
import numpy as np
import torch
from omegaconf import OmegaConf
from sae_components.musicgen_saeconfig import MusicGenSAERunnerConfig
from sae_components.musicgen_sae_training_runner import MusicGenSAETrainingRunner
from sae_lens.training.sae_trainer import SAETrainer

UPSTREAM_VECTORS = 7926 * 1501
FMA_VECTORS = 29791797
SMOKE_VECTORS = 3200


def configure_runtime(device):
    if torch.__version__.split('+')[0] != '2.3.0':
        raise RuntimeError('Require PyTorch 2.3.0 (authors and v1 pin)')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; refusing CPU fallback')
    torch.set_num_threads(1)
    # Extension: upstream stores seed=42 but never seeds global model/store RNGs.
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    # 2.3.0 lacks the API used by SAE Lens 5.3.2. Only disabled AMP is supported.
    if not hasattr(torch.amp, 'GradScaler'):
        def disabled_scaler(device='cuda', enabled=False, **kwargs):
            if enabled: raise ValueError('AMP is not part of the released recipe')
            return torch.cuda.amp.GradScaler(enabled=False, **kwargs)
        torch.amp.GradScaler = disabled_scaler


def config(device='cpu', vectors=SMOKE_VECTORS, d_in=1024, context=1497,
           expansion=4, k=32, layer=6, checkpoint_path='checkpoints'):
    root = bootstrap.ROOT / 'reference/authors'
    tree = OmegaConf.create({
        'model': {'path': 'facebook/musicgen-small', 'd_model': d_in},
        'dataset': {'dataset_path':'fixed-HF-FMA-medium-official-training',
                    'streaming':False, 'context_size':context, 'duration':30},
        'system': {'seed':42},
        'saeconfig': OmegaConf.load(root / 'conf/saeconfig/musicgen-main.yaml')})
    c = tree.saeconfig
    c.hook_layer = layer - 1; c.training_tokens = vectors
    c.device = device; c.act_store_device = device
    c.expansion_factor = expansion; c.activation_fn_kwargs.k = k
    c.log_to_wandb = False; c.checkpoint_path = str(checkpoint_path)
    # Keep verbose=True: released __post_init__ otherwise references an unbound local.
    values = OmegaConf.to_container(c, resolve=True); values.pop('_target_')
    return MusicGenSAERunnerConfig(**values)


def runner(cfg, store):
    # Non-extracting model placeholder only supplies device; never forward-called.
    placeholder = SimpleNamespace(cfg=SimpleNamespace(device=torch.device(cfg.device)))
    return MusicGenSAETrainingRunner(cfg, override_model=placeholder,
                                    override_activationsstore=store)


def trainer(run):
    return SAETrainer(model=run.model, sae=run.sae,
                      activation_store=run.activations_store,
                      save_checkpoint_fn=run.save_checkpoint, cfg=run.cfg)

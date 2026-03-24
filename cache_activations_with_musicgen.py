# Copyright (c) 2025
# Manuel Cherep <mcherep@mit.edu>
# Nikhil Singh <nsingh1@mit.edu>

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import logging
import hydra
from sae_components.musicgen_activationsstore import MusicGenActivationsStore
from sae_components.fma_dataset_from_hf import FMADataset
from sae_components.musicset_dataset_from_hf import MusicSetDataset
from sae_components.musicgen_hooked import HookedMusicGen
from sae_components.musicgen_cache_activations_runner import MusicGenCacheActivationsRunner


@hydra.main(config_path="conf", config_name="config")
def main(cfg):
    cache_dir = os.path.expanduser(cfg.general.cache_dir)

    sae_config = hydra.utils.instantiate(
        cfg.saeconfig,
        training_tokens=cfg.dataset.n_samples * cfg.saeconfig.context_size
    )

    cache_config = hydra.utils.instantiate(
        cfg.cacheconfig,
        training_tokens=cfg.dataset.n_samples * cfg.saeconfig.context_size
    )

    model = HookedMusicGen(
        model_name=cfg.model.path,
        device=cfg.system.device
    )

    Dataset = FMADataset

    if "MusicSet" in cfg.dataset.dataset_path:
        logging.info("Using MusicSetDataset")
        Dataset = MusicSetDataset

    dataset = Dataset(
        path=cfg.dataset.dataset_path,
        sr=model.model.cfg["sample_rate"],
        cache_dir=cache_dir
    )

    cache = MusicGenCacheActivationsRunner(
        cfg=cache_config,
        activations_store=MusicGenActivationsStore.from_config(
            model,
            sae_config,
            override_dataset=dataset
        ),
        model=model
    ).run()
    print(cache)


if __name__ == "__main__":
    main()

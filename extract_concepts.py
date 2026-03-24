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
import json
import glob
import logging
import torch
torch.set_grad_enabled(False)
import hydra
from tqdm.auto import tqdm
from sae_lens import SAE
from sae_components.fma_dataset_from_hf import FMADataset
from sae_components.musicset_dataset_from_hf import MusicSetDataset
from sae_components.musicgen_hooked import HookedMusicGen


@hydra.main(config_path="conf", config_name="config")
def main(cfg):
    cache_dir = os.path.expanduser(cfg.general.cache_dir)
    split = cfg.evaluation.split

    cfg_files = glob.glob(
        os.path.join(
            cfg.evaluation.checkpoints_dir,
            "**",
            "cfg.json"
        ),
        recursive=True
    )

    Dataset = FMADataset

    if "MusicSet" in cfg.dataset.dataset_path:
        logging.info("Using MusicSetDataset")
        Dataset = MusicSetDataset


    for cfg_file in tqdm(cfg_files):
        model_name = "/".join(cfg_file.split("/")[-3:-1])

        with open(cfg_file) as json_file:
            model_cfg = json.load(json_file)

        output_path = os.path.join(
            os.path.dirname(cfg_file),
            "%s-features.pt" % split
        )

        model = HookedMusicGen(
            model_name=model_cfg["model_name"],
            device=cfg.system.device
        )

        sae = SAE.load_from_pretrained(
            os.path.dirname(cfg_file),
            device=cfg.system.device
        )

        dataset = Dataset(
            path=cfg.dataset.dataset_path,
            sr=model.model.cfg["sample_rate"],
            cache_dir=cache_dir,
            split=split
        )

        dl = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.evaluation.batch_size,
            shuffle=False,
            num_workers=cfg.evaluation.num_workers
        )

        features = []

        for _, batch in tqdm(enumerate(dl), total=len(dl), desc=split, leave=False):
            _, cache = model.run_with_cache(
                batch.to(cfg.system.device),
                names_filter=[sae.cfg.hook_name]
            )
            sae_in = cache[sae.cfg.hook_name]
            feature_acts = sae.encode(sae_in)
            features.append(feature_acts.mean(dim=1).cpu())
            del cache
            del sae_in
            del feature_acts
            if cfg.system.device == "cuda":
                torch.cuda.empty_cache()

        features = torch.cat(features, dim=0)

        torch.save(features, output_path)


if __name__ == "__main__":
    main()

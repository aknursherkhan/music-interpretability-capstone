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
import json
import torch
import wandb
from transformer_lens.hook_points import HookedRootModule
from omegaconf import OmegaConf
from safetensors.torch import save_file
from sae_lens.config import HfDataset, LanguageModelSAERunnerConfig
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.sae import SAE_WEIGHTS_FILENAME, SAE_CFG_FILENAME
from sae_lens.sae_training_runner import SAETrainingRunner
from sae_lens.training.training_sae import TrainingSAE, TrainingSAEConfig
from sae_lens.load_model import load_model
from sae_lens.training.sae_trainer import SAETrainer
from sae_lens.training.training_sae import TrainingSAEConfig, SAE_WEIGHTS_PATH, SAE_CFG_PATH, SPARSITY_PATH


class MusicGenSAETrainingRunner(SAETrainingRunner):
    activations_store: ActivationsStore

    def __init__(
        self,
        cfg: LanguageModelSAERunnerConfig,
        override_dataset: HfDataset | None = None,
        override_model: HookedRootModule | None = None,
        override_activationsstore: ActivationsStore | None = None
    ):
        """Variant of SAETrainingRunner which adds support for a custom activations store.

        Args:
            cfg (LanguageModelSAERunnerConfig): Same as in SAETrainingRunner.
            override_dataset (HfDataset | None, optional): Same as in SAETrainingRunner.
            override_model (HookedRootModule | None, optional): Same as in SAETrainingRunner.
            override_activationsstore (ActivationsStore | None, optional): If provided, this will be used as the activations store instead of creating a new one.
        """
        if override_dataset is not None:
            logging.warning(
                f"You just passed in a dataset which will override the one specified in your configuration: {cfg.dataset_path}. As a consequence this run will not be reproducible via configuration alone."
            )
        if override_model is not None:
            logging.warning(
                f"You just passed in a model which will override the one specified in your configuration: {cfg.model_name}. As a consequence this run will not be reproducible via configuration alone."
            )

        self.cfg = cfg

        if override_model is None:
            self.model = load_model(
                self.cfg.model_class_name,
                self.cfg.model_name,
                device=self.cfg.device,
                model_from_pretrained_kwargs=self.cfg.model_from_pretrained_kwargs,
            )
        else:
            self.model = override_model

        self.activations_store = ActivationsStore.from_config(
            self.model,
            self.cfg,
            override_dataset=override_dataset,
        ) if override_activationsstore is None else override_activationsstore

        if self.cfg.from_pretrained_path is not None:
            self.sae = TrainingSAE.load_from_pretrained(
                self.cfg.from_pretrained_path, self.cfg.device
            )
        else:
            self.sae = TrainingSAE(
                TrainingSAEConfig.from_dict(
                    self.cfg.get_training_sae_cfg_dict(),
                )
            )
            self._init_sae_group_b_decs()

    def save_checkpoint(
        self,
        trainer: SAETrainer,
        checkpoint_name: int | str,
        wandb_aliases: list[str] | None = None,
    ) -> str:
        checkpoint_path = f"{trainer.cfg.checkpoint_path}/{checkpoint_name}"
        path = f"{checkpoint_path}"

        os.makedirs(checkpoint_path, exist_ok=True)
        os.makedirs(path, exist_ok=True)

        if self.sae.cfg.normalize_sae_decoder:
            self.sae.W_dec.data /= torch.norm(self.sae.W_dec.data, dim=1, keepdim=True).clamp(min=1e-8)

        # Save the SAE weights
        # generate the weights
        state_dict = self.sae.state_dict()
        self.sae.process_state_dict_for_saving(state_dict)
        model_weights_path = os.path.join(path, SAE_WEIGHTS_FILENAME)
        save_file(state_dict, model_weights_path)

        # save the config
        config = self.sae.cfg.to_dict()

        cfg_path = os.path.join(path, SAE_CFG_FILENAME)
        with open(cfg_path, "w") as f:
            json.dump(config, f, default=OmegaConf.to_container)

        config = trainer.cfg.to_dict()

        # Save the config
        with open(f"{path}/cfg.json", "w") as f:
            json.dump(config, f, default=OmegaConf.to_container)

        # Handle sparsity logging
        log_feature_sparsities = {"sparsity": trainer.log_feature_sparsity}
        log_feature_sparsity_path = f"{path}/{SPARSITY_PATH}"
        save_file(log_feature_sparsities, log_feature_sparsity_path)


        # Convert the configs to JSON-serializable format
        def convert_to_serializable(obj):
            from omegaconf import DictConfig, ListConfig
            if isinstance(obj, (DictConfig, ListConfig)):
                return OmegaConf.to_container(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            return obj

        # Handle wandb logging if enabled
        if trainer.cfg.log_to_wandb and os.path.exists(log_feature_sparsity_path):
            sae_name = self.sae.get_name().replace("/", "__")

            model_artifact = wandb.Artifact(
                sae_name,
                type="model",
                metadata=convert_to_serializable(dict(trainer.cfg.__dict__)),
            )

            model_artifact.add_file(f"{path}/{SAE_WEIGHTS_PATH}")
            model_artifact.add_file(f"{path}/{SAE_CFG_PATH}")
            wandb.log_artifact(model_artifact, aliases=wandb_aliases)

            sparsity_artifact = wandb.Artifact(
                f"{sae_name}_log_feature_sparsity",
                type="log_feature_sparsity",
                metadata=convert_to_serializable(dict(trainer.cfg.__dict__)),
            )
            sparsity_artifact.add_file(log_feature_sparsity_path)
            wandb.log_artifact(sparsity_artifact)

        return checkpoint_path

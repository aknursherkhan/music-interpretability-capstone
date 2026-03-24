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

import functools
import torch
import torch.nn.functional as F
import audiocraft
from transformer_lens.hook_points import HookPoint, HookedRootModule
from transformer_lens.ActivationCache import ActivationCache
from jaxtyping import Float
from audiocraft.modules.transformer import create_sin_embedding
from audiocraft.data.audio_utils import convert_audio
from audiocraft.modules.conditioners import ConditioningAttributes
from audiocraft.modules.conditioners import ClassifierFreeGuidanceDropout, ConditioningAttributes, ConditionType
from audiocraft.modules.streaming import State
from audiocraft.utils import utils
from typing import Union, Optional, Callable


ConditionTensors = dict[str, ConditionType]
CFGConditions = Union[ConditionTensors, tuple[ConditionTensors, ConditionTensors]]


class HookedMusicGen(HookedRootModule):
    def __init__(
        self,
        model_name: str,
        device: str = "cuda"
    ) -> None:
        """Hooked version of the MusicGen model.
        Much code is taken from audiocraft and sae_lens.

        Args:
            model_name (str): Name of the model to load, e.g. "facebook/musicgen-small".
            device (str, optional): Defaults to "cuda".
        """
        super().__init__()

        self.device = device
        self.model = self.get_model(model_name, device)
        self.lm = self.model.lm

        self.hook_embed = HookPoint()

        self.hook_layers = torch.nn.ModuleList([
            HookPoint() for _ in range(len(self.lm.transformer.layers))
        ])

        self.setup()

    def setup(self):
        self.mod_dict = {}
        self.hook_dict = {}
        for name, module in self.named_modules():
            if name == "":
                continue
            module.name = name
            self.mod_dict[name] = module
            # TODO: is the bottom line the same as "if "HookPoint" in str(type(module)):"
            if isinstance(module, HookPoint):
                self.hook_dict[name] = module

    def get_model(self, model_name: str, device: str) -> audiocraft.models.MusicGen:
        return audiocraft.models.MusicGen.get_pretrained(
            name=model_name,
            device=device
        )

    def run_with_cache(
        self, *model_args, return_cache_object=True, remove_batch_dim=False, **kwargs
    ) -> tuple[
        Float[torch.Tensor, "batch codebook d_vocab"],
        Union[ActivationCache, dict[str, torch.Tensor]]
    ]:
        out, cache_dict = super().run_with_cache(
            *model_args, remove_batch_dim=remove_batch_dim, **kwargs
        )
        if return_cache_object:
            cache = ActivationCache(cache_dict, self, has_batch_dim=not remove_batch_dim)
            return out, cache
        else:
            return out, cache_dict

    def forward(
        self,
        input: Float[torch.Tensor, "batch samples"],
        lm_only: bool = False,
        condition_tensors: Optional[ConditionTensors] = None,
        *args,
        **kwargs
    ) -> Float[torch.Tensor, "batch codebook d_vocab"]:

        attributes, _ = self.model._prepare_tokens_and_attributes([None] * input.shape[0], None)

        if lm_only:
            sequence_codes = input
        else:
            z, _ = self.model.compression_model.encode(input[:, None, :])

            B, K, T = z.shape
            codes = z.contiguous()
            # map codes [B, K, T] into pattern sequence [B, K, S] using special_token_id for masked tokens
            pattern = self.lm.pattern_provider.get_pattern(T)
            sequence_codes, sequence_indexes, sequence_mask = pattern.build_pattern_sequence(
                codes,
                self.lm.special_token_id,
                keep_only_valid_steps=True
            )

        with torch.amp.autocast("cuda"):
            # logits = self.model.lm(z, attributes)
            # We replicate the forward pass, adding hook points

            B, K, S = sequence_codes.shape
            input_ = sum([self.lm.emb[k](sequence_codes[:, k]) for k in range(K)])

            input_ = self.hook_embed(input_)

            if condition_tensors is None:
                attributes = self.lm.cfg_dropout(attributes)
                attributes = self.lm.att_dropout(attributes)

                tokenized = self.lm.condition_provider.tokenize(attributes)
                # encode conditions and fuse, both have a streaming cache to not recompute when generating.
                condition_tensors = self.lm.condition_provider(tokenized)

            input_, cross_attention_input = self.lm.fuser(input_, condition_tensors)

            out = input_

            Bt, Tt, Ct = out.shape
            if "offsets" in self.lm.transformer._streaming_state:
                offsets = self.lm.transformer._streaming_state['offsets']
            else:
                offsets = torch.zeros(B, dtype=torch.long, device=out.device)

            if self.lm.transformer.positional_embedding in ["sin", "sin_rope"]:
                positions = torch.arange(Tt, device=out.device).view(1, -1, 1)
                positions = positions + offsets.view(-1, 1, 1)
                pos_emb = create_sin_embedding(positions, Ct, max_period=self.lm.transformer.max_period, dtype=out.dtype)
                out = out + self.lm.transformer.positional_scale * pos_emb

            for i, layer in enumerate(self.lm.transformer.layers):
                out = self.lm.transformer._apply_layer(
                    layer,
                    out,
                    cross_attention_src=cross_attention_input,
                    src_mask=None
                )
                out = self.hook_layers[i](out)

            if self.lm.out_norm:
                out = self.lm.out_norm(out)
            logits = torch.stack([self.lm.linears[k](out) for k in range(K)], dim=1)  # [B, K, S, card]

            if self.lm.transformer._is_streaming:
                self.lm.transformer._streaming_state["offsets"] = offsets + Tt

            # remove the prefix from the model outputs
            if len(self.lm.fuser.fuse2cond["prepend"]) > 0:
                logits = logits[:, :, -S:]

            if lm_only:
                return logits

            # Back to compute_predictions logic
            logits = logits.permute(0, 3, 1, 2)  # [B, card, K, S]
            # note: we use nans as special token to make it obvious if we feed unexpected logits
            logits, logits_indexes, logits_mask = pattern.revert_pattern_logits(
                logits,
                float("nan"),
                keep_only_valid_steps=True
            )
            logits = logits.permute(0, 2, 3, 1)  # [B, K, T, card]
            logits_mask = logits_mask[None, :, :].expand(B, -1, -1)  # [K, T] -> [B, K, T]

            mask = torch.ones_like(z, dtype=torch.bool, device=z.device) & logits_mask

            ce, _ = self._compute_cross_entropy(
                logits,
                z,
                mask
            )

            return logits, ce

    def generate_unconditional(
        self,
        num_samples: int,
        progress: bool = False,
        return_tokens: bool = False
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Generate samples in an unconditional manner.

        Args:
            num_samples (int): Number of samples to be generated.
            progress (bool, optional): Flag to display progress of the generation process. Defaults to False.
        """
        descriptions: list[Optional[str]] = [None] * num_samples
        attributes, prompt_tokens = self.model._prepare_tokens_and_attributes(descriptions, None)
        tokens = self._generate_tokens(attributes, prompt_tokens, progress)
        if return_tokens:
            return self.model.generate_audio(tokens), tokens
        return self.model.generate_audio(tokens)

    def generate(
        self,
        descriptions: list[str],
        progress: bool = False,
        return_tokens: bool = False
        ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Generate samples conditioned on text.

        Args:
            descriptions (list of str): A list of strings used as text conditioning.
            progress (bool, optional): Flag to display progress of the generation process. Defaults to False.
        """
        attributes, prompt_tokens = self.model._prepare_tokens_and_attributes(descriptions, None)
        assert prompt_tokens is None
        tokens = self._generate_tokens(attributes, prompt_tokens, progress)
        if return_tokens:
            return self.model.generate_audio(tokens), tokens
        return self.model.generate_audio(tokens)

    def generate_continuation(
        self,
        prompt: torch.Tensor,
        prompt_sample_rate: int,
        descriptions: Optional[list[Optional[str]]] = None,
        progress: bool = False,
        return_tokens: bool = False
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Generate samples conditioned on audio prompts and an optional text description.

        Args:
            prompt (torch.Tensor): A batch of waveforms used for continuation.
                Prompt should be [B, C, T], or [C, T] if only one sample is generated.
            prompt_sample_rate (int): Sampling rate of the given audio waveforms.
            descriptions (list of str, optional): A list of strings used as text conditioning. Defaults to None.
            progress (bool, optional): Flag to display progress of the generation process. Defaults to False.
        """
        if prompt.dim() == 2:
            prompt = prompt[None]
        if prompt.dim() != 3:
            raise ValueError("prompt should have 3 dimensions: [B, C, T] (C = 1).")
        prompt = convert_audio(prompt, prompt_sample_rate, self.model.sample_rate, self.model.audio_channels)
        if descriptions is None:
            descriptions = [None] * len(prompt)
        attributes, prompt_tokens = self.model._prepare_tokens_and_attributes(descriptions, prompt)
        assert prompt_tokens is not None
        tokens = self._generate_tokens(attributes, prompt_tokens, progress)
        if return_tokens:
            return self.model.generate_audio(tokens), tokens
        return self.model.generate_audio(tokens)

    def _generate_tokens(
        self,
        attributes: list[ConditioningAttributes],
        prompt_tokens: Optional[torch.Tensor],
        progress: bool = False
    ) -> torch.Tensor:
        """Generate discrete audio tokens given audio prompt and/or conditions.

        Args:
            attributes (list of ConditioningAttributes): Conditions used for generation (here text).
            prompt_tokens (torch.Tensor, optional): Audio prompt used for continuation.
            progress (bool, optional): Flag to display progress of the generation process. Defaults to False.
        Returns:
            torch.Tensor: Generated audio, of shape [B, C, T], T is defined by the generation params.
        """
        total_gen_len = int(self.model.duration * self.model.frame_rate)
        max_prompt_len = int(min(self.model.duration, self.model.max_duration) * self.model.frame_rate)
        current_gen_offset: int = 0

        def _progress_callback(generated_tokens: int, tokens_to_generate: int):
            generated_tokens += current_gen_offset
            if self.model._progress_callback is not None:
                # Note that total_gen_len might be quite wrong depending on the
                # codebook pattern used, but with delay it is almost accurate.
                self.model._progress_callback(generated_tokens, tokens_to_generate)
            else:
                print(f'{generated_tokens: 6d} / {tokens_to_generate: 6d}', end='\r')

        if prompt_tokens is not None:
            assert max_prompt_len >= prompt_tokens.shape[-1], \
                "Prompt is longer than audio to generate"

        callback = None
        if progress:
            callback = _progress_callback

        if self.model.duration <= self.model.max_duration:
            # generate by sampling from LM, simple case.
            with self.model.autocast:
                gen_tokens = self.lm_generate(
                    prompt_tokens,
                    attributes,
                    callback=callback,
                    max_gen_len=total_gen_len,
                    **self.model.generation_params
                )

        else:
            assert self.model.extend_stride is not None, "Stride should be defined to generate beyond max_duration"
            assert self.model.extend_stride < self.model.max_duration, "Cannot stride by more than max generation duration."
            all_tokens = []
            if prompt_tokens is None:
                prompt_length = 0
            else:
                all_tokens.append(prompt_tokens)
                prompt_length = prompt_tokens.shape[-1]

            stride_tokens = int(self.model.frame_rate * self.model.extend_stride)
            while current_gen_offset + prompt_length < total_gen_len:
                time_offset = current_gen_offset / self.model.frame_rate
                chunk_duration = min(self.model.duration - time_offset, self.model.max_duration)
                max_gen_len = int(chunk_duration * self.model.frame_rate)
                with self.model.autocast:
                    gen_tokens = self.lm_generate(
                        prompt_tokens,
                        attributes,
                        callback=callback,
                        max_gen_len=max_gen_len,
                        **self.model.generation_params
                    )
                if prompt_tokens is None:
                    all_tokens.append(gen_tokens)
                else:
                    all_tokens.append(gen_tokens[:, :, prompt_tokens.shape[-1]:])
                prompt_tokens = gen_tokens[:, :, stride_tokens:]
                prompt_length = prompt_tokens.shape[-1]
                current_gen_offset += stride_tokens

            gen_tokens = torch.cat(all_tokens, dim=-1)
        return gen_tokens

    @torch.inference_mode()
    def lm_generate(
        self,
        prompt: Optional[torch.Tensor] = None,
        conditions: list[ConditioningAttributes] = [],
        num_samples: Optional[int] = None,
        max_gen_len: int = 256,
        use_sampling: bool = True,
        temp: float = 1.0,
        top_k: int = 250,
        top_p: float = 0.0,
        cfg_coef: Optional[float] = None,
        two_step_cfg: Optional[bool] = None,
        remove_prompts: bool = False,
        check: bool = False,
        callback: Optional[Callable[[int, int], None]] = None,
        **kwargs
    ) -> torch.Tensor:
        """Generate tokens sampling from the model given a prompt or unconditionally. Generation can
        be performed in a greedy fashion or using sampling with top K and top P strategies.

        Args:
            prompt (torch.Tensor, optional): Prompt tokens of shape [B, K, T].
            conditions_tensors (list of ConditioningAttributes, optional): List of conditions.
            num_samples (int, optional): Number of samples to generate when no prompt and no conditions are given.
            max_gen_len (int): Maximum generation length.
            use_sampling (bool): Whether to use a sampling strategy or not.
            temp (float): Sampling temperature.
            top_k (int): K for "top-k" sampling.
            top_p (float): P for "top-p" sampling.
            cfg_coeff (float, optional): Classifier-free guidance coefficient.
            two_step_cfg (bool, optional): Whether to perform classifier-free guidance with two steps generation.
            remove_prompts (bool): Whether to remove prompts from generation or not.
            check (bool): Whether to apply further checks on generated sequence.
            callback (Callback, optional): Callback function to report generation progress.
        Returns:
            torch.Tensor: Generated tokens.
        """
        assert not self.model.lm.training, "generation shouldn't be used in training mode."
        first_param = next(iter(self.model.lm.parameters()))
        device = first_param.device

        # Checking all input shapes are consistent.
        possible_num_samples = []
        if num_samples is not None:
            possible_num_samples.append(num_samples)
        elif prompt is not None:
            possible_num_samples.append(prompt.shape[0])
        elif conditions:
            possible_num_samples.append(len(conditions))
        else:
            possible_num_samples.append(1)

        # Note: this is [sic] from audiocraft, but it should probably be wrapped in all()
        assert [x == possible_num_samples[0] for x in possible_num_samples], "Inconsistent inputs shapes"
        num_samples = possible_num_samples[0]

        # below we create set of conditions: one conditional and one unconditional
        # to do that we merge the regular condition together with the null condition
        # we then do 1 forward pass instead of 2.
        # the reason for that is two-fold:
        # 1. it is about x2 faster than doing 2 forward passes
        # 2. avoid the streaming API treating the 2 passes as part of different time steps
        # We also support doing two different passes, in particular to ensure that
        # the padding structure is exactly the same between train and test.
        # With a batch size of 1, this can be slower though.
        cfg_conditions: CFGConditions
        two_step_cfg = self.model.lm.two_step_cfg if two_step_cfg is None else two_step_cfg
        if conditions:
            null_conditions = ClassifierFreeGuidanceDropout(p=1.0)(conditions)
            if two_step_cfg:
                cfg_conditions = (
                    self.model.lm.condition_provider(self.model.lm.condition_provider.tokenize(conditions)),
                    self.model.lm.condition_provider(self.model.lm.condition_provider.tokenize(null_conditions)),
                )
            else:
                conditions = conditions + null_conditions
                tokenized = self.model.lm.condition_provider.tokenize(conditions)
                cfg_conditions = self.model.lm.condition_provider(tokenized)
        else:
            cfg_conditions = {}

        if prompt is None:
            assert num_samples > 0
            prompt = torch.zeros((num_samples, self.model.lm.num_codebooks, 0), dtype=torch.long, device=device)

        B, K, T = prompt.shape
        start_offset = T
        assert start_offset < max_gen_len

        pattern = self.model.lm.pattern_provider.get_pattern(max_gen_len)
        # this token is used as default value for codes that are not generated yet
        unknown_token = -1

        # we generate codes up to the max_gen_len that will be mapped to the pattern sequence
        gen_codes = torch.full((B, K, max_gen_len), unknown_token, dtype=torch.long, device=device)
        # filling the gen_codes with the prompt if needed
        gen_codes[..., :start_offset] = prompt
        # create the gen_sequence with proper interleaving from the pattern: [B, K, S]
        gen_sequence, indexes, mask = pattern.build_pattern_sequence(gen_codes, self.model.lm.special_token_id)
        # retrieve the start_offset in the sequence:
        # it is the first sequence step that contains the `start_offset` timestep
        start_offset_sequence = pattern.get_first_step_with_timesteps(start_offset)
        assert start_offset_sequence is not None

        with self.model.lm.streaming():
            unconditional_state = self.model.lm.get_streaming_state()
            prev_offset = 0
            gen_sequence_len = gen_sequence.shape[-1]  # gen_sequence shape is [B, K, S]
            for offset in range(start_offset_sequence, gen_sequence_len):
                # get current sequence (note that the streaming API is providing the caching over previous offsets)
                curr_sequence = gen_sequence[..., prev_offset:offset]
                curr_mask = mask[None, ..., prev_offset:offset].expand(B, -1, -1)
                if check:
                    # check coherence between mask and sequence
                    assert (curr_sequence == torch.where(curr_mask, curr_sequence, self.model.lm.special_token_id)).all()
                    # should never happen as gen_sequence is filled progressively
                    assert not (curr_sequence == unknown_token).any()
                # sample next token from the model, next token shape is [B, K, 1]
                next_token = self._sample_next_token(
                    curr_sequence, cfg_conditions, unconditional_state, use_sampling, temp, top_k, top_p,
                    cfg_coef=cfg_coef, two_step_cfg=two_step_cfg)
                # ensure the tokens that should be masked are properly set to special_token_id
                # as the model never output special_token_id
                valid_mask = mask[..., offset:offset+1].expand(B, -1, -1)
                next_token[~valid_mask] = self.model.lm.special_token_id
                # ensure we don't overwrite prompt tokens, we only write over unknown tokens
                # (then mask tokens should be left as is as well, which is correct)
                gen_sequence[..., offset:offset+1] = torch.where(
                    gen_sequence[..., offset:offset+1] == unknown_token,
                    next_token, gen_sequence[..., offset:offset+1]
                )
                prev_offset = offset
                if callback is not None:
                    callback(1 + offset - start_offset_sequence, gen_sequence_len - start_offset_sequence)
        unconditional_state.clear()

        # ensure sequence has been entirely filled
        assert not (gen_sequence == unknown_token).any()
        # ensure gen_sequence pattern and mask are matching
        # which means the gen_sequence is valid according to the pattern
        assert (
            gen_sequence == torch.where(mask[None, ...].expand(B, -1, -1), gen_sequence, self.model.lm.special_token_id)
        ).all()
        # get back the codes, trimming the prompt if needed and cutting potentially incomplete timesteps
        out_codes, out_indexes, out_mask = pattern.revert_pattern_sequence(gen_sequence, special_token=unknown_token)

        # sanity checks over the returned codes and corresponding masks
        assert (out_codes[..., :max_gen_len] != unknown_token).all()
        assert (out_mask[..., :max_gen_len] == 1).all()

        out_start_offset = start_offset if remove_prompts else 0
        out_codes = out_codes[..., out_start_offset:max_gen_len]

        # ensure the returned codes are all valid
        assert (out_codes >= 0).all() and (out_codes <= self.model.lm.card).all()
        return out_codes

    def _sample_next_token(
        self,
        sequence: torch.Tensor,
        cfg_conditions: CFGConditions,
        unconditional_state: State,
        use_sampling: bool = False,
        temp: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        cfg_coef: Optional[float] = None,
        two_step_cfg: Optional[bool] = None
    ) -> torch.Tensor:
        """Sample next token from the model given a sequence and a set of conditions. The model supports
        multiple sampling strategies (greedy sampling, softmax, top-k, top-p...).

        Args:
            sequence (torch.Tensor): Current sequence of shape [B, K, S]
                with K corresponding to the number of codebooks and S the number of sequence steps.
                S = 1 in streaming mode, except for the first step that contains a bigger prompt.
            condition_tensors (dict[str, ConditionType): Set of conditions. If CFG is used,
                should be twice the batch size, being the concatenation of the conditions + null conditions.
            use_sampling (bool): Whether to use a sampling strategy or not.
            temp (float): Sampling temperature.
            top_k (int): K for "top-k" sampling.
            top_p (float): P for "top-p" sampling.
            cfg_coef (float, optional): classifier free guidance coefficient
        Returns:
            next_token (torch.Tensor): Next token tensor of shape [B, K, 1].
        """
        B = sequence.shape[0]
        cfg_coef = self.model.lm.cfg_coef if cfg_coef is None else cfg_coef
        model = functools.partial(self, lm_only=True) if self.model.lm._fsdp is None else self.model.lm._fsdp
        two_step_cfg = self.model.lm.two_step_cfg if two_step_cfg is None else two_step_cfg
        if two_step_cfg and cfg_conditions != {}:
            assert isinstance(cfg_conditions, tuple), type(cfg_conditions)
            condition_tensors, null_condition_tensors = cfg_conditions
            cond_logits = model(sequence, conditions=[], condition_tensors=condition_tensors)
            state = self.model.lm.get_streaming_state()
            self.model.lm.set_streaming_state(unconditional_state)
            uncond_logits = model(sequence, conditions=[], condition_tensors=null_condition_tensors)
            unconditional_state.update(self.model.lm.get_streaming_state())
            self.model.lm.set_streaming_state(state)
            logits = uncond_logits + (cond_logits - uncond_logits) * cfg_coef
        else:
            assert isinstance(cfg_conditions, dict)
            condition_tensors = cfg_conditions
            if condition_tensors:
                # Preparing for CFG, predicting both conditional and unconditional logits.
                sequence = torch.cat([sequence, sequence], dim=0)
            all_logits = model(
                sequence,
                conditions=[], condition_tensors=condition_tensors)
            if condition_tensors:
                cond_logits, uncond_logits = all_logits.split(B, dim=0)  # [B, K, T, card]
                logits = uncond_logits + (cond_logits - uncond_logits) * cfg_coef
            else:
                logits = all_logits

        logits = logits.permute(0, 1, 3, 2)  # [B, K, card, T]
        logits = logits[..., -1]  # [B x K x card]

        # Apply softmax for sampling if temp > 0. Else, do greedy sampling to avoid zero division error.
        if use_sampling and temp > 0.0:
            probs = torch.softmax(logits / temp, dim=-1)
            if top_p > 0.0:
                next_token = utils.sample_top_p(probs, p=top_p)
            elif top_k > 0:
                next_token = utils.sample_top_k(probs, k=top_k)
            else:
                next_token = utils.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

        return next_token

    def _compute_cross_entropy(
        self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Compute cross entropy between multi-codebook targets and model's logits.
        The cross entropy is computed per codebook to provide codebook-level cross entropy.
        Valid timesteps for each of the codebook are pulled from the mask, where invalid
        timesteps are set to 0.

        Args:
            logits (torch.Tensor): Model's logits of shape [B, K, T, card].
            targets (torch.Tensor): Target codes, of shape [B, K, T].
            mask (torch.Tensor): Mask for valid target codes, of shape [B, K, T].
        Returns:
            ce (torch.Tensor): Cross entropy averaged over the codebooks
            ce_per_codebook (list of torch.Tensor): Cross entropy per codebook (detached).
        """
        B, K, T = targets.shape
        assert logits.shape[:-1] == targets.shape  # logits: [B, K, T, card]
        assert mask.shape == targets.shape
        ce = torch.zeros(B, T, device=targets.device) #Initialize ce as zeros [B, T]
        ce_per_codebook: list[torch.Tensor] = []
        for k in range(K):
            logits_k = logits[:, k, :, :]  # [B, T, card]
            targets_k = targets[:, k, :]   # [B, T]
            mask_k = mask[:, k, :].bool()  # [B, T] Ensure mask_k is boolean
            # Move class dimension to dim=1 for F.cross_entropy
            logits_k = logits_k.permute(0, 2, 1)  # [B, card, T]
            # Compute per-token cross-entropy loss
            q_ce = F.cross_entropy(
                logits_k,            # [B, card, T]
                targets_k,           # [B, T]
                reduction="none"
            )  # Output shape: [B, T]
            q_ce = q_ce * mask_k  # Zero out losses where mask is False
            ce += q_ce            # Accumulate per-token losses across codebooks
            ce_per_codebook.append(q_ce.detach())  # Store per-token losses per codebook
        ce = ce / K  # Average losses over codebooks
        return ce, ce_per_codebook

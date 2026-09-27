"""CPU EnCodec; verified delayed MusicGen residual hooks on CPU or Apple MPS."""

import time
import numpy as np
import torch
from transformers import MusicgenForConditionalGeneration


def load_model():
    torch.set_num_threads(4)
    return MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small",
        revision="4c8334b02c6ec4e8664a91979669a501ec497792",
        local_files_only=True,
    ).eval()


@torch.inference_mode()
def encode(model, y):
    cfg = model.config.decoder
    codes = model.audio_encoder.encode(torch.from_numpy(y).reshape(1, 1, -1)).audio_codes[0]
    prompt = torch.cat([torch.full_like(codes[:, :, :1], cfg.bos_token_id), codes], -1).reshape(
        4, -1
    )
    _, pattern = model.decoder.build_delay_pattern_mask(
        prompt, cfg.pad_token_id, max_length=codes.shape[-1] + 4
    )
    assert (pattern >= 0).all()
    # Explicitly verify each codebook's real-token sequence and delay.
    for q in range(4):
        assert torch.equal(pattern[q, q + 1 : q + 1 + codes.shape[-1]], codes[0, q])
    keep = (pattern < cfg.vocab_size).all(0)
    assert keep.sum() == codes.shape[-1] - 3
    return pattern, keep


@torch.inference_mode()
def hidden(model, pattern, keep, device):
    decoder = model.decoder.model.decoder
    capture = {}
    handles = [
        decoder.layers[l - 1].register_forward_hook(
            lambda m, a, o, l=l: capture.__setitem__(l, o[0].detach())
        )
        for l in [6, 12]
    ]
    try:
        decoder(
            input_ids=pattern.to(device),
            encoder_hidden_states=torch.zeros(1, 1, 1024, device=device),
            encoder_attention_mask=torch.zeros(1, 1, dtype=torch.long, device=device),
            use_cache=False,
            return_dict=True,
        )
        return {
            f"layer{l}": capture[l][0, keep.to(device)].float().cpu().numpy().copy()
            for l in [6, 12]
        }
    finally:
        for h in handles:
            h.remove()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()

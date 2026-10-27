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
def hidden(model, pattern, keep, device, layers=(6, 12), mapping_checks=None):
    decoder = model.decoder.model.decoder
    # Intermediate block outputs equal hidden_states[layer]; the final entry
    # has an additional decoder layer norm, so it is not this residual site.
    if not layers or len(set(layers)) != len(layers) or any(
        not isinstance(l, int) or not 1 <= l <= len(decoder.layers) for l in layers
    ):
        raise ValueError("Layers must be distinct valid decoder layer numbers")
    if mapping_checks is not None and len(decoder.layers) in layers:
        raise ValueError("Final block output differs from final normalized HF hidden state")
    capture = {}
    handles = [
        decoder.layers[l - 1].register_forward_hook(
            lambda m, a, o, l=l: capture.__setitem__(l, o[0].detach())
        )
        for l in layers
    ]
    try:
        result = decoder(
            input_ids=pattern.to(device),
            encoder_hidden_states=torch.zeros(1, 1, model.config.decoder.hidden_size, device=device),
            encoder_attention_mask=torch.zeros(1, 1, dtype=torch.long, device=device),
            output_hidden_states=mapping_checks is not None,
            use_cache=False,
            return_dict=True,
        )
        if mapping_checks is not None:
            for l in layers:
                observed, expected = capture[l], result.hidden_states[l]
                if observed.shape != expected.shape or not torch.isfinite(observed).all():
                    raise ValueError(f"Invalid hidden state for layer {l}")
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
                mapping_checks[str(l)] = {
                    "block_index": l - 1, "hidden_state_index": l,
                    "shape": list(observed.shape), "dtype": str(observed.dtype),
                    "max_absolute_error": float((observed - expected).abs().max()),
                }
        return {
            f"layer{l}": capture[l][0, keep.to(device)].float().cpu().numpy().copy()
            for l in layers
        }
    finally:
        for h in handles:
            h.remove()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()

"""Verify cached HF MusicGen and residual-state indexing on an existing WAV."""

import json, time, sys, inspect
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly
from transformers import MusicgenForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.musicgen.modeling_musicgen import MusicgenDecoder

OUT = Path("outputs/hf_sae_pilot/20260923_core")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
t0 = time.perf_counter()
print("Loading cached model", flush=True)
model = MusicgenForConditionalGeneration.from_pretrained(
    "facebook/musicgen-small", local_files_only=True
).eval()
print("Loaded", time.perf_counter() - t0, flush=True)
y, sr = sf.read("musicgen_test.wav", dtype="float32", always_2d=True)
y = y.mean(axis=1)[: sr * 4]
import math

g = math.gcd(sr, 32000)
y = resample_poly(y, 32000 // g, sr // g)
with torch.inference_mode():
    codes = model.audio_encoder.encode(torch.from_numpy(y).reshape(1, 1, -1)).audio_codes[0]
    # Prepend BOS and apply the trained codebook delay convention. Keep only positions
    # with real codes in every codebook, excluding BOS and the trailing delay padding.
    prompt = torch.cat(
        [torch.full_like(codes[:, :, :1], model.config.decoder.bos_token_id), codes], dim=-1
    ).reshape(4, -1)
    _, pattern = model.decoder.build_delay_pattern_mask(
        prompt, model.config.decoder.pad_token_id, max_length=codes.shape[-1] + 4
    )
    assert (pattern >= 0).all()
    capture = {}

    def hook(module, args, output):
        capture["block6"] = output[0].detach()

    handle = model.decoder.model.decoder.layers[5].register_forward_hook(hook)
    empty = BaseModelOutput(
        last_hidden_state=torch.zeros(1, 1, model.text_encoder.config.hidden_size)
    )
    out = model(
        encoder_outputs=empty,
        attention_mask=torch.zeros(1, 1, dtype=torch.long),
        decoder_input_ids=pattern,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    handle.remove()
    states = out.decoder_hidden_states
    assert torch.equal(states[6], capture["block6"])
    keep = (pattern < model.config.decoder.vocab_size).all(dim=0)
    h = states[6][0, keep].float().numpy()
    assert h.shape[1] == model.config.decoder.hidden_size and np.isfinite(h).all()
    np.save(OUT / "smoke_layer6.npy", h)
    info = {
        "python": sys.executable,
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "device": "cpu",
        "decoder_layers": len(model.decoder.model.decoder.layers),
        "hidden_dim": model.config.decoder.hidden_size,
        "hidden_state_tuple_length": len(states),
        "full_layer6_shape": list(states[6].shape),
        "retained_layer6_shape": list(h.shape),
        "code_shape": list(codes.shape),
        "layer6_equals_block_index5_output": True,
        "index_semantics": "index 0: token+position embeddings; indices 1..23: after that many blocks; index 24: after block 24 and final layer norm",
        "runtime_s": time.perf_counter() - t0,
        "wav": "musicgen_test.wav",
        "wav_origin": "existing generated-audio smoke only; excluded from FMA training",
        "sample_rate": 32000,
        "seconds": len(y) / 32000,
    }
    (OUT / "smoke.json").write_text(json.dumps(info, indent=2))
    (OUT / "installed_decoder_forward.py.txt").write_text(
        inspect.getsource(MusicgenDecoder.forward)
    )
    print(json.dumps(info, indent=2), flush=True)

# Copyright (c) 2026
# Nikhil Singh <nsingh1@mit.edu>
# Manuel Cherep <mcherep@mit.edu>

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
import argparse
import glob
import functools
import torch
import torchaudio
from sae_components.musicgen_hooked import HookedMusicGen
from sae_lens import SAE
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_PROMPTS = ["Classical piano", "Jazz saxophone", "Guitar strumming", "Simple melody"]
DEFAULT_STRENGTHS = [1.0]
DEFAULT_DURATION = 10
DEFAULT_SEED = 42

def steering(
        activations,
        hook,
        steering_strength=1.0,
        steering_vector=None,
        max_act=1.0
):
    return activations + max_act * steering_strength * steering_vector


def generate_with_steering(
        model,
        sae,
        prompts,
        feature,
        max_act,
        strength=1.0,
        random_direction=False
):
    steering_vector = sae.W_dec[feature].to(DEVICE)

    if random_direction:
        rand_vec = torch.randn_like(steering_vector)
        steering_vector = rand_vec / torch.norm(rand_vec) * torch.norm(steering_vector)

    hook = functools.partial(
        steering,
        steering_vector=steering_vector,
        steering_strength=strength,
        max_act=max_act
    )

    with model.hooks(fwd_hooks=[(sae.cfg.hook_name, hook)]):
        return model.generate(prompts, progress=True)


def feature_audios(feature_num, files_dir, max_files=10, sr=32000, duration=10):
    files_subdir = os.path.join(files_dir, str(feature_num))
    files = glob.glob(os.path.join(files_subdir, "*.opus")) + glob.glob(os.path.join(files_subdir, "*.wav"))
    audios = [
        torchaudio.functional.resample(*torchaudio.load(f), sr)
        for f in files[:max_files]
    ]
    audios = [
        torch.nn.functional.pad(a, (0, int(duration * sr) - a.shape[-1]))
        for a in audios
    ]
    return audios


def load_top_feature_ids(features_file, sae_name):
    """Return set of int feature IDs for the given SAE, or None if no filter file provided."""
    if features_file is None:
        return None
    with open(features_file) as f:
        data = json.load(f)
    return {int(feat["feature_id"]) for feat in data["top_features"] if feat["sae"] == sae_name}


def process_sae(
        model,
        sae,
        sae_name,
        checkpoint,
        dataset_dir,
        output_dir,
        prompts,
        strengths,
        random_direction,
        duration,
        top_feature_ids
):
    model_name = checkpoint.split("/")[-2]

    files_dir = os.path.join(
        dataset_dir,
        sae_name,
        "facebook",
        model_name,
        "validation-features-selective"
    )

    available_feats = sorted(map(int, list(os.walk(files_dir))[0][1]))
    os.makedirs(output_dir, exist_ok=True)

    # Generate and save baselines
    model.model.set_generation_params(duration=duration)
    baselines = model.generate(prompts, progress=True)
    for idx, aud in enumerate(baselines):
        torchaudio.save(os.path.join(output_dir, f"baseline_{idx}.wav"), aud.cpu(), 32000)

    # Steer each feature
    for feature in tqdm(available_feats, desc=sae_name):
        if top_feature_ids is not None and feature not in top_feature_ids:
            continue

        audios = feature_audios(feature, files_dir)
        acts = []

        def set_maxact(activations, hook, feature_index=int(feature)):
            with torch.no_grad():
                sae_latents = sae.cpu().encode(activations[0].cpu())
                acts.append(sae_latents[:, feature_index].max().item())
            return activations

        with model.hooks(fwd_hooks=[(sae.cfg.hook_name, set_maxact)]):
            for audio in audios:
                output = model(audio.to(DEVICE))
                del output
            max_act = max(acts)

        for strength in strengths:
            steered = generate_with_steering(
                model, sae, prompts, feature, max_act,
                strength=strength,
                random_direction=random_direction
            )

            for idx, aud in enumerate(steered):
                fname = f"steered_feature_{feature}_{idx}_strength_{strength:.2f}.wav"
                torchaudio.save(os.path.join(output_dir, fname), aud.cpu(), 32000)

def run(
        checkpoint,
        dataset_dir,
        output_dir,
        features_file,
        prompts,
        strengths,
        random_direction,
        duration,
        seed
):
    torch.manual_seed(seed)

    multi_sae = "PLACEHOLDER" in checkpoint

    if multi_sae:
        if features_file is not None:
            with open(features_file) as f:
                data = json.load(f)
            sae_names = sorted({feat["sae"] for feat in data["top_features"]})
        else:
            placeholder_parent = checkpoint[:checkpoint.index("PLACEHOLDER")].rstrip("/")
            sae_names = sorted(os.listdir(placeholder_parent))

        for sae_name in sae_names:
            print(f"\nLoading {sae_name}...")
            resolved = checkpoint.replace("PLACEHOLDER", sae_name)
            model = HookedMusicGen(model_name="facebook/" + resolved.split("/")[-2], device=DEVICE)
            sae = SAE.load_from_pretrained(os.path.dirname(resolved), device=DEVICE)
            top_feature_ids = load_top_feature_ids(features_file, sae_name)
            model_name = resolved.split("/")[-2]
            process_sae(
                model,
                sae,
                sae_name,
                resolved,
                dataset_dir,
                os.path.join(output_dir, model_name, sae_name),
                prompts,
                strengths,
                random_direction,
                duration,
                top_feature_ids
            )
    else:
        sae_name = checkpoint.split("/")[-4]
        model = HookedMusicGen(model_name="facebook/" + checkpoint.split("/")[-2], device=DEVICE)
        sae = SAE.load_from_pretrained(os.path.dirname(checkpoint), device=DEVICE)
        top_feature_ids = load_top_feature_ids(features_file, sae_name)
        model_name = checkpoint.split("/")[-2]
        process_sae(
            model, sae, sae_name, checkpoint, dataset_dir,
            os.path.join(output_dir, model_name, sae_name),
            prompts, strengths, random_direction, duration, top_feature_ids
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to SAE cfg.json. Use PLACEHOLDER for multi-SAE mode, e.g. /path/PLACEHOLDER/facebook/musicgen-large/cfg.json"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to concepts_validation-features directory."
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory."
    )
    parser.add_argument(
        "--features",
        type=str,
        default=None,
        help="Path to top_steerable_features.json. If omitted, steers all available features."
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=DEFAULT_PROMPTS,
        help="Text prompts for generation."
    )
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=DEFAULT_STRENGTHS,
        help="Steering strength(s)."
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Random steering."
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=DEFAULT_DURATION
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )
    args = parser.parse_args()

    run(
        args.checkpoint,
        args.dataset,
        args.output,
        args.features,
        args.prompts,
        args.strengths,
        args.random,
        args.duration,
        args.seed
    )


if __name__ == "__main__":
    main()

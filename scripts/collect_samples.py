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

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import json
import argparse
import logging
logging.basicConfig(level=logging.INFO)
import torch
import torchaudio
import pandas as pd
import glob
from sae_components.fma_dataset_from_hf import FMADataset
from sae_components.musicset_dataset_from_hf import MusicSetDataset
from tqdm.auto import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=str, required=True)
    parser.add_argument("--features-file", type=str, default="validation-features.pt")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--selective_lb", type=float, default=0.01)
    parser.add_argument("--selective_ub", type=float, default=0.25)
    parser.add_argument("--multiply_pct", action="store_true")
    parser.add_argument("--n-features", type=str, default=100)
    parser.add_argument("--dataset", type=str, default="benjamin-paine/free-music-archive-small")
    parser.add_argument("--split", type=str, default="validation")
    args = parser.parse_args()

    # Load data
    df = load_features(args.features_dir, args.features_file)
    dataset_cls = resolve_dataset_cls(args.dataset)
    ds = dataset_cls(
        path=args.dataset,
        split=args.split
    ).ds

    for i, row in tqdm(df.iterrows(), total=len(df)):
        features_stacked = torch.load(row.path, weights_only=True)

        dir_name = os.path.join(*os.path.dirname(row.path).split("/")[-3:])
        base_name = os.path.splitext(os.path.basename(row.path))[0]
        dir_samples = os.path.join(dir_name, base_name)
        dir_samples += "-selective" # Legacy requirement (for now)

        dir_processedsampled = os.path.join(
            "concepts_%s" % os.path.splitext(args.features_file)[0],
            dir_samples
        )
        print(dir_processedsampled)

        if os.path.isdir(dir_processedsampled) and len(os.listdir(dir_processedsampled)) > 0:
            logging.warning("Already processed %s, will skip" % row.path)
            continue
        elif os.path.isdir(dir_processedsampled):
            logging.warning("Empty directory found: %s." % dir_processedsampled)
        else:
            logging.info("Processing %s" % row.path)

        if args.multiply_pct:
            features_stackedpct = torch.load(row.path.replace(".pt", "_pct.pt"), weights_only=True)
            features_stacked = features_stacked * features_stackedpct

        feature_prevalences = (features_stacked > 0).float().mean(dim=0)
        feature_prevalences_within_bounds = (feature_prevalences > args.selective_lb) & (feature_prevalences < args.selective_ub)
        topk_feats = feature_prevalences_within_bounds.nonzero().squeeze()

        if len(topk_feats) == 1:
            topk_feats = topk_feats.unsqueeze(0)

        if not topk_feats.dim() == 0:
            logging.info("Will use %d of %d features." % (len(topk_feats), features_stacked.size(1)))
        else:
            logging.warning("\nNo features within bounds for model %s, k=%d, expansion_factor=%d, layer=%d.\n" % (row.model, row.k, row.expansion_factor, row.layer))
            continue

        # Save audio files for top-k files in defined number of features
        for feat_idx in tqdm(topk_feats, desc="Iterating over features.", leave=False):
            examples = features_stacked[:, feat_idx].topk(args.topk).indices.tolist()

            dir_feat = os.path.join(
                dir_processedsampled,
                str(feat_idx.item())
            )

            os.makedirs(dir_feat, exist_ok=True)

            for j in tqdm(examples, desc="Writing samples.", leave=False):
                sample = ds[j]
                path, audio, sr = extract_audio_sample(sample, j)

                try:
                    # Save audio
                    torchaudio.save(
                        "%s/%s.wav" % (dir_feat, path),
                        audio,
                        sr
                    )
                except Exception as error:
                    logging.warning("Error saving file for %s/%s: %s" % (dir_feat, path, error))

        logging.info("Saved samples for %s" % row.path)


def resolve_dataset_cls(dataset_path: str):
    if "MusicSet" in dataset_path:
        logging.info("Using MusicSetDataset")
        return MusicSetDataset

    logging.info("Using FMADataset")
    return FMADataset


def extract_audio_sample(sample: dict, index: int) -> tuple[str, torch.Tensor, int]:
    if "audio" in sample:
        audio_info = sample["audio"]
        sample_path = audio_info.get("path") or str(index)
    elif "flac" in sample:
        audio_info = sample["flac"]
        sample_path = audio_info.get("path") or sample.get("id") or str(index)
    else:
        raise KeyError("Unsupported audio sample schema: expected 'audio' or 'flac'.")

    audio = torch.tensor(audio_info["array"]).unsqueeze(0)
    sr = audio_info["sampling_rate"]

    return str(sample_path), audio, sr


def load_features(
    checkpoint_dir: str,
    filename: str = "validation-features.pt"
) -> pd.DataFrame:
    """Load features from a checkpoint directory and return a DataFrame with"""
    files = glob.glob(
        os.path.join(
            checkpoint_dir,
            "**",
            filename
        ),
        recursive=True
    )
    df = pd.DataFrame()
    df["path"] = files

    def load_cfg(path: str) -> dict:
        cfg_path = os.path.join(
            os.path.dirname(path),
            "cfg.json"
        )
        with open(cfg_path) as json_file:
            cfg = json.load(json_file)
        return cfg

    df["cfg"] = df.path.map(load_cfg)

    df["k"] = df.cfg.map(lambda cfg : cfg["activation_fn_kwargs"]["k"])
    df["expansion_factor"] = df.cfg.map(lambda cfg : cfg["expansion_factor"])
    df["layer"] = df.cfg.map(lambda cfg : int(cfg["hook_layer"]))
    df["model"] = df.cfg.map(lambda cfg : cfg["model_name"].split("/")[-1]) # Just take the model name, not full path
    df["split"] = df.cfg.map(lambda cfg : cfg["dataset_path"].split("/")[-1]) # Just take the dataset name, not full path

    df = df.drop("cfg", axis=1)

    df = df.sort_values(by=["split", "model", "k", "expansion_factor", "layer"])

    return df


if __name__ == "__main__":
    main()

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
import shutil
from tqdm import tqdm

def collect_audio_files(top_features_data, results_dir, output_dir, strength):
    """Collect baseline and steered audio files in flat directory"""
    baseline_idx = top_features_data["baseline_index"]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Copy baseline audio once (it's the same for all features)
    baseline_copied = False

    for i, feature_data in enumerate(tqdm(top_features_data["top_features"], desc="Collecting audio")):
        sae = feature_data["sae"]
        feature_id = feature_data["feature_id"]

        # Copy baseline audio only once
        if not baseline_copied:
            baseline_file = os.path.join(results_dir, sae, f"baseline_{baseline_idx}.wav")
            shutil.copy2(baseline_file, os.path.join(output_dir, f"baseline_{baseline_idx}.wav"))
            baseline_copied = True

        # Copy steered audio with descriptive filename
        steered_file = os.path.join(results_dir, sae, f"steered_feature_{feature_id}_{baseline_idx}_strength_{strength:.2f}.wav")
        output_filename = f"rank_{i+1:02d}_{sae}_feature_{feature_id}_steered.wav"
        shutil.copy2(steered_file, os.path.join(output_dir, output_filename))

def run(features_file, results_dir, output_dir, strength):
    with open(features_file, "r") as f:
        top_features_data = json.load(f)

    print(f"Collecting audio for top {len(top_features_data['top_features'])} features...")
    print(f"Using baseline index: {top_features_data['baseline_index']}")
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")

    collect_audio_files(top_features_data, results_dir, output_dir, strength)

def main():
    parser = argparse.ArgumentParser(description="Collect audio files for top steerable features")
    parser.add_argument(
        "--features",
        type=str,
        required=True,
        help="Path to top_steerable_features.json file"
    )
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to results directory (contains SAE subdirectories with audio files)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for collected audio files"
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Steering strength used during generation (default: 1.0)"
    )

    args = parser.parse_args()
    run(args.features, args.results, args.output, args.strength)

if __name__ == "__main__":
    main()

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
import glob
import argparse
import torch
import torchaudio
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def feature_audios(
    feature_num: int,
    files_dir: str = "concepts_validation-features",
    max_files: int = 10,
    sr: int = 32000,
    duration: float = 10
):
    files_subdir = os.path.join(files_dir, str(feature_num))
    files = glob.glob(os.path.join(files_subdir, "*.opus")) + glob.glob(os.path.join(files_subdir, "*.wav"))
    audios = [
        torchaudio.functional.resample(
            *torchaudio.load(file),
            sr
        ) for file in files[:max_files]
    ]
    audios = [
        torch.nn.functional.pad(audio, (0, int(duration * sr) - audio.shape[-1]))
        for audio in audios
    ]
    return audios

def process_feature(feature, data_dir, output_dir, max_files, model_name):
    """
    Process a single feature: load audio files and save them.

    Args:
        feature: Feature dictionary from JSON
        data_dir: Data directory containing the feature audio files
        output_dir: Output directory for collected audio files
        max_files: Number of top activating files to collect per feature
        model_name: Model name used to locate feature audio files

    Returns:
        Tuple of (sae_name, feature_id, num_files) or None if error
    """
    sae_name = feature['sae']
    feature_id = feature['feature_id']

    try:
        # Full path to feature audio files directory
        files_dir = os.path.join(
            data_dir,
            sae_name,
            "facebook",
            model_name,
            "validation-features-selective"
        )

        # Load audio files using feature_audios function
        audios = feature_audios(
            feature_num=int(feature_id),
            files_dir=files_dir,
            max_files=max_files
        )

        # Create output directory structure
        output_feature_dir = os.path.join(output_dir, sae_name, feature_id)
        os.makedirs(output_feature_dir, exist_ok=True)

        # Save audio files
        for i, audio in enumerate(audios):
            output_path = os.path.join(output_feature_dir, f"{i+1}.wav")
            torchaudio.save(output_path, audio.cpu(), 32000)

        return (sae_name, feature_id, len(audios))

    except Exception as e:
        return None

def collect_features_audio(
    json_path: str = "top_steerable_features.json",
    data_dir: str = "concepts_validation-features",
    output_dir: str = "collected_concepts",
    max_files: int = 3,
    num_workers: int = 8,
    model_name: str = "musicgen-large"
):
    """
    Collects the top max activating audio files for each feature in the JSON.

    Args:
        json_path: Path to the top_steerable_features.json file
        data_dir: Data directory containing the feature audio files
        output_dir: Output directory for collected audio files
        max_files: Number of top activating files to collect per feature
        num_workers: Number of parallel workers
    """

    # Load the JSON file
    with open(json_path, 'r') as f:
        data = json.load(f)

    features = data['top_features']

    print(f"Processing {len(features)} features with {num_workers} workers...")

    # Process features in parallel
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(process_feature, feature, data_dir, output_dir, max_files, model_name): feature
            for feature in features
        }

        # Process completed tasks with progress bar
        for future in tqdm(as_completed(futures), total=len(features), desc="Processing features"):
            result = future.result()
            if result is None:
                feature = futures[future]
                tqdm.write(f"Error processing {feature['sae']} - Feature {feature['feature_id']}")

    print(f"\nDone! Audio files collected in: {output_dir}")

def main():
    parser = argparse.ArgumentParser(
        description="Collect top activating audio files for steerable features."
    )
    parser.add_argument(
        "--json",
        type=str,
        default="top_steerable_features.json",
        help="Path to the top_steerable_features.json file"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="concepts_validation-features",
        help="Data directory containing feature audio files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="collected_concepts",
        help="Output directory for collected audio files"
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=3,
        help="Number of top activating files to collect per feature"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Number of parallel workers"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="musicgen-large",
        help="Model name used to locate feature audio files"
    )

    args = parser.parse_args()

    collect_features_audio(
        json_path=args.json,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_files=args.max_files,
        num_workers=args.max_workers,
        model_name=args.model_name
    )

if __name__ == "__main__":
    main()

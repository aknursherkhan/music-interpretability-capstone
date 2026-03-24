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
import argparse
import glob
import json
import multiprocessing
import librosa
import torch
import transformers
from tqdm.auto import tqdm


fe = transformers.AutoFeatureExtractor.from_pretrained("laion/larger_clap_music")
model = transformers.ClapModel.from_pretrained("laion/larger_clap_music").cuda()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="concepts_validation-features", help="Directory containing audio files")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel processes to use.")
    args = parser.parse_args()

    if os.path.isfile("feature_dirs.json"):
        print("Loading feature directory list from file")
        with open("feature_dirs.json") as json_file:
            feature_dirs = json.load(json_file)
    else:
        files = glob.glob(os.path.join(args.input_dir, "**", "*.wav"), recursive=True)
        feature_dirs = set(os.path.dirname(f) for f in files)

        with open("feature_dirs.json", "w") as json_file:
            json.dump(list(feature_dirs), json_file)


    features = sorted(feature_dirs)
    
    mp_ctx = multiprocessing.get_context("spawn")
    with mp_ctx.Pool(args.num_workers) as pool:
        list(tqdm(
            pool.imap_unordered(get_embeddings, features),
            total=len(features)
        ))


@torch.inference_mode()
def get_embeddings(example: str) -> tuple[str, dict]:
    embeddings_path = os.path.join(example, "embeddings.pt")

    if os.path.isfile(embeddings_path):
        return

    audio_clips = glob.glob(os.path.join(example, "*.wav"))
    embeddings = [
        model.get_audio_features(
            **{
                k:v.cuda() for k, v in fe(
                    torch.from_numpy(librosa.load(audio_clip, sr=48000)[0]),
                    sampling_rate=48000,
                    return_tensors="pt"
                ).items()
            }
        ).cpu() for audio_clip in audio_clips
    ]

    torch.save(
        torch.cat(embeddings, dim=0),
        embeddings_path
    )


if __name__ == "__main__":
    main()

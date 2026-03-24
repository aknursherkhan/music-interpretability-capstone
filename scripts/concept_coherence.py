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
import sklearn.metrics
import pandas
import torch
from tqdm.auto import tqdm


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

    outfile = "concept_coherence.parquet"

    features = sorted(feature_dirs)

    with multiprocessing.Pool(args.num_workers) as pool:
        df = pandas.DataFrame(
            list(tqdm(
                pool.imap_unordered(compute_coherence, features),
                total=len(features)
            ))
        )

    df["concept_distinctiveness"] = sklearn.metrics.pairwise.cosine_distances(df["concept_centroid"].tolist()).mean(axis=0)

    df.to_parquet(outfile)


def compute_coherence(example: str) -> dict:
    embeddings_path = os.path.join(example, "embeddings.pt")
    embeddings = torch.load(embeddings_path).numpy()

    coherence_cosine = sklearn.metrics.pairwise.cosine_similarity(embeddings).mean()
    concept_centroid = embeddings.mean(axis=0)
    coherence_centroidal = sklearn.metrics.pairwise.cosine_similarity(embeddings, concept_centroid.reshape(1, -1)).mean()

    return {
        "example": example,
        "coherence_cosine": coherence_cosine,
        "concept_centroid": concept_centroid,
        "coherence_centroidal": coherence_centroidal
    }



if __name__ == "__main__":
    main()

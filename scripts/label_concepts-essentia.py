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
import multiprocessing
import json
import numpy as np
import pandas
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" # Suppress verbose TensorFlow logging from Essentia
import essentia
essentia.log.infoActive = False
essentia.log.warningActive = False
import essentia.standard as es
from tqdm.auto import tqdm
from typing import NamedTuple, Any, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "ess_tens")
EMBEDDING_MODELS = {}
PREDICTION_MODELS = {}


# Define model definition structure
ModelDef = NamedTuple(
    "ModelDef",
    [
        ("name", str),
        ("path", str),
        ("estimator", Any),
        ("kwargs", dict[str, Any]),
        ("topk", Optional[int]),
        ("preprocess", Optional[str])
    ]
)

# Define Essentia model configurations
MODELS = {
    "embedding": {
        "vggish": ModelDef(
            "VGGish",
            os.path.join(MODEL_DIR, "audioset-vggish-3.pb"),
            es.TensorflowPredictVGGish,
            {"output": "model/vggish/embeddings"},
            None,
            None
        ),
        "effnet": ModelDef(
            "EffNet",
            os.path.join(MODEL_DIR, "discogs-effnet-bs64-1.pb"),
            es.TensorflowPredictEffnetDiscogs,
            {"output": "PartitionedCall:1"},
            None,
            None
        ),
        "musiccnn": ModelDef(
            "MusicCNN",
            os.path.join(MODEL_DIR, "msd-musicnn-1.pb"),
            es.TensorflowPredictMusiCNN,
            {"output": "model/dense/BiasAdd"},
            None,
            None
        )

    },
    "prediction": {
        "genre_discogs400": ModelDef(
            "Genre-Discogs400",
            os.path.join(MODEL_DIR, "genre_discogs400-discogs-effnet-1.pb"),
            es.TensorflowPredict2D,
            {"input": "serving_default_model_Placeholder", "output": "PartitionedCall:0"},
            3,
            "effnet"
        ),
        "mood_jamendo": ModelDef(
            "Mood-Jamendo",
            os.path.join(MODEL_DIR, "mtg_jamendo_moodtheme-discogs-effnet-1.pb"),
            es.TensorflowPredict2D,
            {},
            3,
            "effnet"
        ),
        "instrument_jamendo": ModelDef(
            "Instrument-Jamendo",
            os.path.join(MODEL_DIR, "mtg_jamendo_instrument-discogs-effnet-1.pb"),
            es.TensorflowPredict2D,
            {},
            4,
            "effnet"
        ),
        "tags_jamendo": ModelDef(
            "Tags-Jamendo",
            os.path.join(MODEL_DIR, "mtg_jamendo_top50tags-discogs-effnet-1.pb"),
            es.TensorflowPredict2D,
            {},
            3,
            "effnet"
        ),
        "tags_msd": ModelDef(
            "Tags-MSD",
            os.path.join(MODEL_DIR, "msd-msd-musicnn-1.pb"),
            es.TensorflowPredict2D,
            {"input": "serving_default_model_Placeholder", "output": "PartitionedCall"},
            3,
            "musiccnn"
        ),
        "moods_audioset": ModelDef(
            "Moods-Audioset",
            os.path.join(MODEL_DIR, "moods_mirex-audioset-vggish-1.pb"),
            es.TensorflowPredict2D,
            {"input": "serving_default_model_Placeholder", "output": "PartitionedCall"},
            2,
            "vggish"
        )
    }
}

# Quick check that ALL the files are present at the start, so we don't have to worry about missing files during multiprocessing
for family, definitions in MODELS.items():
    for model_name, model_def in definitions.items():
        if not os.path.isfile(model_def.path):
            raise FileNotFoundError(f"Model file not found: {model_def.path}")


def refresh_model_paths(model_dir: str) -> None:
    """Rebuild model paths when --model_dir overrides the default location."""
    global MODELS

    model_dir = os.path.abspath(model_dir)

    MODELS = {
        family: {
            model_name: model_def._replace(
                path=os.path.join(model_dir, os.path.basename(model_def.path))
            )
            for model_name, model_def in definitions.items()
        }
        for family, definitions in MODELS.items()
    }


def main():
    global MODEL_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="concepts_validation-features", help="Dir containing audio files and features.")
    parser.add_argument("--set", type=str, default="validation-features_pct-selective", help="Set of features to process (e.g., validation-features_pct-selective).")
    parser.add_argument("--n_workers", type=int, default=16, help="Number of parallel workers to use for processing.")
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR, help="Directory where TensorFlow models are stored")
    parser.add_argument("--output_file", type=str, default="labels_essentia.jsonl", help="Output file to store the results.")
    args = parser.parse_args()

    MODEL_DIR = os.path.abspath(args.model_dir)
    refresh_model_paths(MODEL_DIR)

    # Caching logic, so we don't have to re-compute the feature dir list every time
    if os.path.isfile("feature_dirs.json"):
        print("Loading feature directory list from file")
        with open("feature_dirs.json") as json_file:
            feature_dirs = json.load(json_file)
    else:
        files = glob.glob(os.path.join(args.input_dir, "**", "*.wav"), recursive=True)
        feature_dirs = set(os.path.dirname(f) for f in files)

        with open("feature_dirs.json", "w") as json_file:
            json.dump(list(feature_dirs), json_file)

    # Load any existing results from the output file
    if os.path.exists(args.output_file):
        with open(args.output_file) as json_file:
            caption_d = {}
            for line in json_file:
                data = json.loads(line)
                caption_d[data["example"]] = data
    else:
        caption_d = {}

    features = [f for f in sorted(feature_dirs) if f not in caption_d]

    # Run analysis
    mp_ctx = multiprocessing.get_context("spawn")
    with mp_ctx.Pool(args.n_workers, initializer=init_worker, initargs=(MODEL_DIR,)) as pool:
        with open(args.output_file, "a") as f:
            for example, result in tqdm(
                pool.imap_unordered(process_example, features),
                total=len(features)
            ):
                if result is not None:
                    result["example"] = example
                    f.write(json.dumps(result) + "\n")


def init_worker(model_dir: str):
    """This is called once per worker (loads models into global caches to avoid re-initializing them on every call)."""
    global EMBEDDING_MODELS, PREDICTION_MODELS

    refresh_model_paths(model_dir)

    for emb_name, emb_def in MODELS["embedding"].items():
        EMBEDDING_MODELS[emb_name] = emb_def.estimator(
            graphFilename=emb_def.path,
            **emb_def.kwargs
        )

    for pred_name, pred_def in MODELS["prediction"].items():
        PREDICTION_MODELS[pred_name] = pred_def.estimator(
            graphFilename=pred_def.path,
            **pred_def.kwargs
        )


def process_example(example: str) -> tuple[str, dict[str, list[tuple[str, float]]]]:
    audio = load_and_concatenate_audio(example)
    features = analyze_audio_with_models(audio, list(MODELS["prediction"].keys()))

    return example, features


def load_and_concatenate_audio(
    folder_path: str,
    sample_rate: int = 16000
) -> np.ndarray:
    """Load all audio files in the specified folder, concatenate them, and return the combined audio signal."""
    audio_files = glob.glob(os.path.join(folder_path, "*.wav"))
    if not audio_files:
        raise ValueError("No audio files found in the specified folder.")

    concatenated_audio = np.array([], dtype=np.float32)

    for file in audio_files:
        loader = es.MonoLoader(filename=file, sampleRate=sample_rate, resampleQuality=4)
        audio = loader()
        concatenated_audio = np.concatenate((concatenated_audio, audio))

    return concatenated_audio


def analyze_audio_with_models(
    audio: np.ndarray,
    models: list[str],
    sample_rate: int = 16000
) -> dict[str, list[tuple[str, float]]]:
    """Analyze the audio signal using the (already-loaded) TensorFlow models."""
    if sample_rate != 16000:
        resampler = es.Resample(inputSampleRate=sample_rate, outputSampleRate=16000)
        audio = resampler(audio)

    features_all = {}
    for model in models:
        model_def = MODELS["prediction"][model]

        if model_def.preprocess: # if a preprocessor embedding is required, use globally loaded embedding
            preproc = EMBEDDING_MODELS[model_def.preprocess]
            audio_emb = preproc(audio)
        else:
            audio_emb = audio

        # Run final prediction model (already loaded in init_worker)
        estimator = PREDICTION_MODELS[model]
        features = estimator(audio_emb)

        features_avg = features.mean(axis=0)

        # Get top-k strongest feature indices first
        if model_def.topk:
            f_indices = np.argsort(features_avg)[::-1][:model_def.topk]
        else:
            f_indices = np.arange(len(features_avg))

        with open(MODELS["prediction"][model].path.replace(".pb", ".json")) as json_file:
            metadata = json.load(json_file)
            classes = metadata["classes"]

        features_all[model] = [
            {
                "description": classes[i],
                "score": round(float(features_avg[i]), 2)
            } for i in f_indices
        ]

    return features_all


if __name__ == "__main__":
    main()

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
import tempfile
import logging
import multiprocessing
import numpy as np
import librosa
import soundfile
from pathlib import Path
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError
from tqdm.auto import tqdm
from typing import Optional, Any


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(processName)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Concept(BaseModel):
    """Represents a single identified musical concept."""
    name: str = Field(..., description="Concise name for the musical concept.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0.0 to 1.0).")
    description: str = Field(..., description="Brief description of the concept.")

class ConceptLabels(BaseModel):
    """Represents the overall analysis result for a set of audio clips."""
    concepts: list[Concept] = Field(..., description="List of specific concepts identified.")
    overall_summary: str = Field(..., description="Overall description of the shared musical concept [no full sentences, concise summary of underlying concept, ignore snippets].")
    overall_name: str = Field(..., description="Concise name for the overall shared concept.")
    overall_confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score (0.0 to 1.0).")


def main():
    cfg = ScriptConfig()

    parser = argparse.ArgumentParser()
    parser.add_argument("--features_path", type=str, default=cfg.FEATURES_PATH, help="Base directory containing feature audio subdirectories.")
    parser.add_argument("--output_file", type=str, default=cfg.OUTPUT_FILE, help="Output JSON Lines file.")
    parser.add_argument("--dir_cache_file", type=str, default=cfg.DIR_CACHE_FILE, help="Cache file for directory list.")
    parser.add_argument("--sr", type=int, default=cfg.TARGET_SR, help="Target sample rate for audio.")
    parser.add_argument("--model", type=str, default=cfg.MODEL_NAME, help="Gemini model name (e.g. gemini-2.0-flash).")
    parser.add_argument("--jobs", "-j", type=int, default=cfg.N_JOBS, help="Number of parallel processes.")
    parser.add_argument("--mp_start_method", type=str, default=cfg.MP_START_METHOD, choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method.")
    parser.add_argument("--temperature", type=float, default=cfg.TEMPERATURE, help="Gemini sampling temperature (0.0-1.0).")
    args = parser.parse_args()

    # Update the config with command-line arguments
    cfg.FEATURES_PATH = args.features_path
    cfg.OUTPUT_FILE = args.output_file
    cfg.DIR_CACHE_FILE = args.dir_cache_file
    cfg.TARGET_SR = args.sr
    cfg.MODEL_NAME = args.model
    cfg.N_JOBS = args.jobs
    cfg.MP_START_METHOD = args.mp_start_method
    cfg.TEMPERATURE = args.temperature

    logger.info("Using configuration: %s" % json.dumps(vars(cfg), indent=2))

    multiprocessing.set_start_method(cfg.MP_START_METHOD, force=True)

    all_feature_dirs = find_feature_dirs(
        cfg.FEATURES_PATH,
        cfg.DIR_CACHE_FILE,
        cfg.AUDIO_EXT
    )

    if not all_feature_dirs:
        logger.info("No feature dirs found or specified. Exiting.")
        return

    processed_examples = load_processed_examples(cfg.OUTPUT_FILE)

    dirs_to_process = [d for d in all_feature_dirs if d not in processed_examples]

    if not dirs_to_process:
        logger.info("All examples already processed.")
        exit()

    logger.info("Found %d total examples to process." % len(all_feature_dirs))
    logger.info("Need to process %d new examples." % len(dirs_to_process))

    # Pass config as dict to avoid pickle issues
    config_dict = vars(cfg)

    with multiprocessing.Pool(
        processes=cfg.N_JOBS,
        initializer=initialize_worker,
        initargs=(config_dict,)
    ) as pool:
        # Open the output file in append mode *before* starting the processing loop
        with open(cfg.OUTPUT_FILE, "a") as f_out:
            results_iterator = pool.imap_unordered(
                process_example_worker,
                dirs_to_process
            )

            progress_bar = tqdm(results_iterator, total=len(dirs_to_process), desc="Processing examples")

            processed_count = 0
            error_count = 0
            for result in progress_bar:
                if result is not None:
                    example_dir, analysis_data = result
                    if analysis_data is not None:
                        # Add example identifier to result dict
                        analysis_data["example"] = example_dir
                        try:
                            f_out.write(json.dumps(analysis_data) + "\n")

                            # Flush occasionally to make sure that data is written during long runs
                            if processed_count % 10 == 0:
                                    f_out.flush()

                            processed_count += 1

                        except Exception as error:
                            logger.error("Error with %s: %s" % (example_dir, error))
                            error_count += 1
                    else:
                        logger.warning("Processing failed for %s" % example_dir)
                        error_count += 1
                else:
                        logger.error("Received None from worker.")
                        error_count += 1

                progress_bar.set_postfix({"success": processed_count, "errors": error_count})


    logger.info("Successfully processed %d examples." % processed_count)
    if error_count > 0:
        logger.warning("Encountered %s error, check the logs for details." % error_count)


# =============================================================================
# === Configuration ===========================================================
# =============================================================================

class ScriptConfig:
    # Base directory containing feature audio files in subdirectories
    FEATURES_PATH: str = os.path.abspath("concepts_validation-features")
    # Output file (JSONL format)
    OUTPUT_FILE: str = "concepts_gemini.jsonl"
    # Cache file for storing the list of directories to process
    DIR_CACHE_FILE: str = "feature_dirs_cache.json"
    # Target sample rate for audio files
    TARGET_SR: int = 44100
    # Audio file extension to look for
    AUDIO_EXT: str = "*.wav"
    # MP3 encoding bitrate mode ('CONSTANT' or 'VARIABLE')
    MP3_BITRATE_MODE: str = "CONSTANT"
    # Gemini model
    MODEL_NAME: str = "gemini-2.0-flash"
    # Sampling temperature for Gemini
    TEMPERATURE: float = 0.2
    # Task instructions
    PROMPT: str = """Listen very carefully to this set of audio clips, which consists of song snippets concatenated in random order.
You need to discover common musical patterns across the whole set, to identify what musical feature is shared across all clips. You will need to listen carefully.
For each potential concept you identify, output a name, a confidence score between 0 and 1 (where 1 is highest confidence), and a concise description of the concept.
At a higher level, describe the overall concept shared across the set, give it a suitable name, and provide an overall confidence score (0 to 1).
Describe the *underlying concepts* not the specific audio snippets (e.g. your description could say "the concept" but not "the audio snippets"). However, try to avoid such verbiage altogether and concisely describe the musical concept's main attributes.
Include NO FILLER text.
Focus on being specific. Concepts could relate to genre (e.g., hip-hop, salsa, reggaeton, balkan), instruments (e.g., piano, cello, guitar, flute), recording/production techniques (e.g., reverberation, drones, noise, DJ scratching, beatboxing, drum machine, hi-hat patterns, fingerpicking, live recording artifacts, low-pass filtering), or more nuanced musical ideas (e.g., drum solo, chill dance rhythm, serene woodwinds arrangement). These are illustrative examples, NOT a fixed list to choose from.\n"""
    # Number of parallel processes
    N_JOBS: int = 32
    # Start method ('fork', 'spawn', 'forkserver')
    MP_START_METHOD: str = "fork"


# Global var for client in each worker process
worker_gemini_client = None
worker_config = None

def initialize_worker(config_dict: dict):
    global worker_gemini_client, worker_config

    # Recreate the config obj
    worker_config = ScriptConfig()
    for key, value in config_dict.items():
        if hasattr(worker_config, key):
            setattr(worker_config, key, value)

    worker_gemini_client = genai.Client()


def process_example_worker(example_dir: str) -> Optional[tuple[str, dict]]:
    """Worker function executed by each process in pool."""
    if worker_gemini_client is None or worker_config is None:
        logger.error("Worker %d not initialized correctly." % os.getpid())
        return None

    # Load and prep audio
    audio_array = load_and_prepare_audio(
        example_dir,
        worker_config.TARGET_SR,
        worker_config.AUDIO_EXT
    )

    if audio_array is None:
        logger.error("Failed to load/prepare audio for %s. Skipping." % example_dir)
        return (example_dir, None) # Return identifier

    # Run analysis
    analysis_result = analyze_audio_with_gemini(
        audio_array,
        worker_config,
        worker_gemini_client
    )

    if analysis_result is None:
        logger.error("Failed to get analysis for %s. Skipping." % example_dir)
        return (example_dir, None) # Return identifier

    return (example_dir, analysis_result)


def find_feature_dirs(base_path: str, cache_file: str, audio_ext: str) -> list[str]:
    """Finds all unique directories containing audio files within the base path. Uses a cache file to speed up subsequent runs."""
    feature_dirs = None
    if os.path.isfile(cache_file):
        logger.info("Loading feature directory list from %s" % cache_file)
        try:
            with open(cache_file, "r") as json_file:
                feature_dirs = json.load(json_file)

            # Verify the cache content
            if not isinstance(feature_dirs, list) or not all(isinstance(d, str) for d in feature_dirs):
                logger.warning("Cache file format error. Re-scanning directories.")
                feature_dirs = None

        except Exception as error:
            logger.warning("Error reading cache file %s: %s. Re-scanning directories." % (cache_file, error))
            feature_dirs = None

    if feature_dirs is None:
        p = Path(base_path)
        files = list(p.rglob(f"**/{audio_ext}"))

        if not files:
            logger.warning("No %s files found in %s or its subdirectories." % (audio_ext, base_path))
            return []

        feature_dirs_set = set(str(f.parent) for f in files)
        feature_dirs = sorted(list(feature_dirs_set))

        logger.info("Found %d unique directories. Caching list to %s" % (len(feature_dirs), cache_file))

        with open(cache_file, "w") as json_file:
            json.dump(feature_dirs, json_file, indent=4)

    return feature_dirs


def load_processed_examples(output_file: str) -> dict[str, dict]:
    """Loads previously processed examples from the JSON Lines output file."""
    processed_examples = {}
    if os.path.exists(output_file):
        logger.info("Loading previously processed examples from %s" % output_file)

        with open(output_file) as jsonl_file:
            for i, line in enumerate(jsonl_file):
                data = json.loads(line)
                assert "example" in data, "Missing 'example' key in JSON line %d" % (i + 1)

                processed_examples[data["example"]] = data
    if len(processed_examples) == 0:
        logger.info("No processed examples found.")
    else:
        logger.info("Found %d previously processed examples." % len(processed_examples))
    return processed_examples


def load_and_prepare_audio(
    directory: str,
    target_sr: int,
    audio_ext: str
) -> Optional[np.ndarray]:
    """Loads, resamples (if needed), and concatenates audio files from directory."""
    audio_files = glob.glob(os.path.join(directory, audio_ext))
    if not audio_files:
        logger.warning("No %s files found in %s" % (audio_ext, directory))
        return None

    audio_segments = []
    for audio_file in sorted(audio_files): # Deterministic audio concatenation order
        y, sr = soundfile.read(audio_file)

        # Ensure mono
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        # Resample audio if needed
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

        audio_segments.append(y)

    # Concatenate loaded audio segments
    concatenated_audio = np.concatenate(audio_segments)
    return concatenated_audio


def analyze_audio_with_gemini(
    audio_array: np.ndarray,
    config: ScriptConfig,
    client: genai.Client
) -> Optional[dict[str, Any]]:
    """Encodes audio, uploads it, and calls Gemini API for analysis."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as temp_audio_file:
        soundfile.write(
            temp_audio_file.name,
            audio_array,
            config.TARGET_SR,
            bitrate_mode=config.MP3_BITRATE_MODE
        )

        temp_audio_file.flush()
        os.fsync(temp_audio_file.fileno())

        uploaded_file = client.files.upload(file=temp_audio_file.name)

        response = client.models.generate_content(
            model=config.MODEL_NAME,
            contents=[config.PROMPT, uploaded_file],
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ConceptLabels,
                temperature=config.TEMPERATURE
            )
        )

        response_text = response.text
        try:
            result_data = ConceptLabels.model_validate_json(response_text)
            return result_data.model_dump()
        except ValidationError as error:
            logger.warning("API response %s is invalid: %s" % (response_text, error))
            return json.loads(response_text)
        except json.JSONDecodeError as error:
            logger.error("Error decoding JSON response: %s" % error)
            return None


if __name__ == "__main__":
    main()

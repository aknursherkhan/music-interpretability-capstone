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
import glob
import json
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
from aquarel import load_theme
from pyfonts import load_font
from tqdm.auto import tqdm


def traverse_directory(root_dir: str) -> list[str]:
    """
    Finds all unique directories containing .wav files within root directory.
    """
    wav_files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    directories = set(map(os.path.dirname, wav_files))
    return sorted(list(directories))


def parse_feature_path(path: str) -> dict:
    """
    Parses a feature directory path to extract metadata.

    Args:
        path: The directory path string.

    Returns:
        A dictionary containing extracted metadata:
        'feature_number', 'set', 'model', 'expf', 'k', 'layer'.
    """
    parts = path.split("/")
    # Example path structure assumed: .../expX_kY_layerZ/model/set/feature_number
    feature_number = int(parts[-1])
    set_name = parts[-2]
    model = parts[-3]
    exp_parts = parts[-5].split("_") # e.g., exp-4_32_0
    expf = int(exp_parts[0].split("-")[-1])
    k = int(exp_parts[-2])
    layer = int(exp_parts[-1]) # Layer index is 0-based in path

    return {
        "feature_number": feature_number,
        "set": set_name,
        "model": model,
        "expf": expf,
        "k": k,
        "layer_index": layer # Keep original 0-based index
    }


def save_labels(output_dir: str, labels: dict, filename: str, format: str = "yaml"):
    """
    Saves labels to a file in JSON or YAML format.
    """
    output_path = os.path.join(output_dir, f"{filename}.{format}")
    if format == "json":
        with open(output_path, "w") as f:
            json.dump(labels, f, indent=4)
    elif format == "yaml":
        with open(output_path, "w") as f:
            yaml.dump(labels, f, default_flow_style=False)
    else:
        raise ValueError("Unsupported format. Use 'json' or 'yaml'.")


def load_features(
    checkpoint_dir: str,
    filename: str = "validation-features.pt"
) -> pd.DataFrame:
    """
    Scans the checkpoint directory for feature files and creates a DataFrame
    with metadata extracted from the file paths.

    Args:
        checkpoint_dir: The root directory containing model checkpoints and features.
        filename: The specific feature file name to look for (e.g., "validation-features.pt").

    Returns:
        A pandas DataFrame containing paths and extracted metadata (k, expansion_factor, layer, model, split).
    """
    search_pattern = os.path.join(checkpoint_dir, "**", filename)
    files = glob.glob(search_pattern, recursive=True)

    if not files:
        print(f"Warning: No files found matching pattern: {search_pattern}")
        return pd.DataFrame(columns=["path", "k", "expansion_factor", "layer", "model", "split"])

    df = pd.DataFrame()
    df["path"] = files

    # Extract metadata using robust string splitting
    df["k"] = df.path.map(lambda x: int(x.split("/")[-4].split("-")[-1].split("_")[-2]))
    df["expansion_factor"] = df.path.map(lambda x: int(x.split("/")[-4].split("-")[-1].split("_")[0]))
    df["layer"] = df.path.map(lambda x: int(x.split("/")[-4].split("-")[-1].split("_")[-1]))
    df["model"] = df.path.map(lambda x: x.split("/")[-2])
    df["split"] = df.path.map(lambda x: os.path.splitext(os.path.basename(x))[0].split("-")[0])

    df = df.sort_values(by=["split", "model", "k", "expansion_factor", "layer"]).reset_index(drop=True)
    return df


def load_tensor(filename: str, device: str = "cpu") -> torch.Tensor:
    """Loads a PyTorch tensor from a file."""
    tensor = torch.load(filename, map_location=device)
    return tensor


def clear_zerofeatures(X: torch.Tensor) -> torch.Tensor:
    """Removes features (columns) that are all zero across all samples."""
    active_feature_mask = X.abs().sum(dim=0) > 1e-8
    if not torch.any(active_feature_mask):
        print("Warning: All features seem to be zero or near-zero.")
        return X
    return X[:, active_feature_mask] # (N_samples, N_active_features)


def compute_feature_activation_frequencies(
    X: np.ndarray,
    threshold: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the prevalence (frequency) and average strength of activated features.

    Args:
        X: Feature tensor of shape (n_samples, n_features).
        threshold: Value above which a feature is considered "activated".

    Returns:
        A tuple containing:
            - prevalences: Tensor of shape (n_features,) with the fraction of samples where each feature was activated.
            - activation_strengths: Tensor of shape (n_features,) with the average value of each feature across all samples.
    """
    activated_mask = X > threshold  # shape (n_samples, n_features)
    prevalences = activated_mask.astype(float).mean(axis=0)  # shape (n_features,)
    activation_strengths = X.mean(axis=0) # shape (n_features,) - Average value across all samples

    return prevalences, activation_strengths


def get_features_for_plotting(
    df: pd.DataFrame,
    device: str = "cpu"
) -> list[torch.Tensor]:
    """Loads and preprocesses (clears zero features) tensors listed in a DataFrame."""
    features_list = []
    print(f"Loading {len(df)} feature tensors.")
    for path in tqdm(df.path):
        tensor = load_tensor(path, device=device)
        cleaned_tensor = clear_zerofeatures(tensor)
        features_list.append(cleaned_tensor)

    # Filter out potential empty tensors if skipping was used
    features_list = [f.cpu().numpy() for f in features_list if f.numel() > 0 and f.shape[1] > 0]
    return features_list


def setup_theme():
    # Plotting Setup
    theme = load_theme("boxy_light")
    theme.apply()

    # Load font (EB Garamond)
    font = load_font("https://github.com/google/fonts/blob/584a63c06d2122591f5aa9c84710373732911463/ofl/ebgaramond/EBGaramond%5Bwght%5D.ttf?raw=true")
    font_file = font.get_file()
    font_manager.fontManager.addfont(font_file)
    plt.rcParams["font.family"] = font.get_name()
    plt.rcParams["text.usetex"] = False
    plt.rcParams["figure.dpi"] = 300

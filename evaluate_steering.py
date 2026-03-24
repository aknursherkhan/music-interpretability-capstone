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
import argparse
import glob
import re
import json
import torch
import torchaudio
import laion_clap
from collections import defaultdict
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def parse_sae_dir(dir_name):
    m = re.match(r"sae-(\d+)_k_(\d+)_(\d+)", dir_name)
    if not m:
        return None
    return {"EF": int(m.group(1)), "k": int(m.group(2)), "L": int(m.group(3))}

def parse_nested_filename(filename):
    """Parse baseline_{idx}.wav or steered_feature_{N}_{idx}_strength_{s}.wav"""
    m = re.match(r"baseline_(\d+)\.wav", filename)
    if m:
        return {"type": "baseline", "idx": int(m.group(1))}

    m = re.match(r"steered_feature_(\d+)_(\d+)_strength_([0-9.]+)\.wav", filename)
    if m:
        return {
            "type": "steered",
            "feature_id": int(m.group(1)),
            "idx": int(m.group(2)),
            "strength": float(m.group(3))
        }
    return None

def parse_flat_filename(filename):
    """Parse rank_NN_sae-EF_k_K_L_feature_N_steered[_strength_S].wav"""
    m = re.match(r"rank_(\d+)_sae-(\d+)_k_(\d+)_(\d+)_feature_(\d+)_steered(?:_strength_([0-9.]+))?\.wav", filename)
    if not m:
        return None
    return {
        "type": "steered",
        "rank": int(m.group(1)),
        "EF": int(m.group(2)),
        "k": int(m.group(3)),
        "L": int(m.group(4)),
        "feature_id": int(m.group(5)),
        "strength": float(m.group(6)) if m.group(6) else None,
        "sae_name": f"sae-{m.group(2)}_k_{m.group(3)}_{m.group(4)}"
    }

def load_nested_results(results_dir):
    """
    Load WAVs from nested structure: results_dir/sae_name/*.wav
    Returns: {sae_name: {"params": {...}, "baselines": {idx: tensor}, "steered": {feature_id: {strength: {idx: tensor}}}}}
    """
    sae_subdirs = [
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]

    data = {}
    for sae_name in sae_subdirs:
        sae_path = os.path.join(results_dir, sae_name)
        baselines = {}
        steered = {}

        for wav_file in glob.glob(os.path.join(sae_path, "*.wav")):
            parsed = parse_nested_filename(os.path.basename(wav_file))
            if parsed is None:
                continue
            audio, _ = torchaudio.load(wav_file)
            audio = audio.to(DEVICE)
            if parsed["type"] == "baseline":
                baselines[parsed["idx"]] = audio
            else:
                steered.setdefault(parsed["feature_id"], {}).setdefault(parsed["strength"], {})[parsed["idx"]] = audio

        data[sae_name] = {
            "params": parse_sae_dir(sae_name),
            "baselines": baselines,
            "steered": steered
        }

    return data

def load_flat_results(results_dir, baseline_path):
    """
    Load WAVs from flat structure: results_dir/rank_NN_sae-XX_feature_YY_steered.wav
    Baseline is a single explicit file. All steered files share baseline idx=0.
    Returns same structure as load_nested_results.
    """
    baseline_audio, _ = torchaudio.load(baseline_path)
    baseline_audio = baseline_audio.to(DEVICE)

    data = defaultdict(lambda: {"params": None, "baselines": {0: baseline_audio}, "steered": {}})

    for wav_file in glob.glob(os.path.join(results_dir, "*.wav")):
        parsed = parse_flat_filename(os.path.basename(wav_file))
        if parsed is None:
            continue
        sae_name = parsed["sae_name"]
        data[sae_name]["params"] = {"EF": parsed["EF"], "k": parsed["k"], "L": parsed["L"]}
        audio, _ = torchaudio.load(wav_file)
        data[sae_name]["steered"].setdefault(parsed["feature_id"], {}).setdefault(parsed["strength"], {})[0] = audio.to(DEVICE)

    return dict(data)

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

def embed_batch(audio_list, clap_model):
    audio_batch = torch.stack(audio_list).squeeze(1)
    with torch.no_grad():
        return clap_model.get_audio_embedding_from_data(x=audio_batch, use_tensor=True)

def cosine_sim(a, b):
    return torch.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

def evaluate(results_data, dataset_dir, model_name):
    clap_model = laion_clap.CLAP_Module(enable_fusion=False, device=DEVICE)
    clap_model.load_ckpt()

    all_results = {}
    # global accumulators keyed by strength
    global_acc = defaultdict(lambda: {"bs": [], "stf": [], "btf": []})

    for sae_name, sae_data in tqdm(results_data.items(), desc="Processing SAEs"):
        files_dir = os.path.join(
            dataset_dir,
            sae_name,
            "facebook",
            model_name,
            "validation-features-selective"
        )

        sae_results = {"params": sae_data["params"], "comparisons": {}, "stats": {}}
        # per-SAE accumulators keyed by strength
        sae_acc = defaultdict(lambda: {"bs": [], "stf": [], "btf": []})

        for baseline_idx, baseline_audio in tqdm(sae_data["baselines"].items(), desc=sae_name, leave=False):
            baseline_emb = embed_batch([baseline_audio], clap_model)[0]
            baseline_comps = {}

            for feature_id, steered_by_strength in sae_data["steered"].items():
                examples = feature_audios(feature_id, files_dir)
                # Compute feature embeddings once, shared across all strengths
                feat_embs = embed_batch([a.to(DEVICE) for a in examples], clap_model)
                btf = sum(cosine_sim(baseline_emb, e) for e in feat_embs) / len(feat_embs)

                feature_comps = {}
                for strength, steered_by_idx in steered_by_strength.items():
                    steered_emb = embed_batch([steered_by_idx[baseline_idx]], clap_model)[0]
                    bs = cosine_sim(baseline_emb, steered_emb)
                    stf = sum(cosine_sim(steered_emb, e) for e in feat_embs) / len(feat_embs)

                    feature_comps[strength] = {
                        "baseline_similarity": bs,
                        "steered_to_feature_similarity": stf,
                        "baseline_to_feature_similarity": btf
                    }

                    sae_acc[strength]["bs"].append(bs)
                    sae_acc[strength]["stf"].append(stf)
                    sae_acc[strength]["btf"].append(btf)
                    global_acc[strength]["bs"].append(bs)
                    global_acc[strength]["stf"].append(stf)
                    global_acc[strength]["btf"].append(btf)

                baseline_comps[feature_id] = feature_comps

            sae_results["comparisons"][baseline_idx] = baseline_comps

        sae_results["stats"] = {
            s: {
                "mean_baseline_similarity": sum(acc["bs"]) / len(acc["bs"]),
                "mean_steered_to_feature_similarity": sum(acc["stf"]) / len(acc["stf"]),
                "mean_baseline_to_feature_similarity": sum(acc["btf"]) / len(acc["btf"]),
                "num_comparisons": len(acc["stf"])
            }
            for s, acc in sae_acc.items() if acc["stf"]
        }

        all_results[sae_name] = sae_results

    all_results["overall_stats"] = {
        s: {
            "mean_baseline_similarity": sum(acc["bs"]) / len(acc["bs"]),
            "mean_steered_to_feature_similarity": sum(acc["stf"]) / len(acc["stf"]),
            "mean_baseline_to_feature_similarity": sum(acc["btf"]) / len(acc["btf"]),
            "num_comparisons": len(acc["stf"])
        }
        for s, acc in global_acc.items() if acc["stf"]
    }

    return all_results

def run(
        results_dir,
        fmt,
        baseline_path,
        model_name,
        dataset_dir,
        output_file
):
    if fmt == "nested":
        results_data = load_nested_results(results_dir)
    else:
        if not baseline_path:
            raise ValueError("--baseline is required when --format flat")
        results_data = load_flat_results(results_dir, baseline_path)

    all_results = evaluate(results_data, dataset_dir, model_name)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate steered audio using CLAP embeddings.")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Directory containing generated audio. Expects SAE subdirectories for --format nested."
    )
    parser.add_argument(
        "--format",
        type=str,
        default="nested",
        choices=["nested", "flat"],
        help="Input format: 'nested' (SAE subdirs, output of steering_concepts.py) or 'flat' (rank_NN filenames)."
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Path to baseline WAV file. Required when --format flat."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="musicgen-large",
        help="Model name (e.g. musicgen-large)."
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
        default=None,
        help="Output JSON path. Defaults to evaluation_results.json inside --results."
    )
    args = parser.parse_args()

    output_file = args.output or os.path.join(args.results, "evaluation_results.json")
    run(
        args.results,
        args.format,
        args.baseline,
        args.model_name,
        args.dataset,
        output_file
    )


if __name__ == "__main__":
    main()

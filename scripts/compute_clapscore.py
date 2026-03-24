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
import logging
import argparse
import glob
import json
import torch
import laion_clap
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="concepts_validation-features", help="Directory containing audio files")
    parser.add_argument("--essentia_file", type=str, default="data/labels_essentia.jsonl", help="JSONL file with the Essentia features")
    parser.add_argument("--gemini_file", type=str, default="data/concepts_gemini_flash1.5.jsonl", help="JSONL file with the Gemini concepts")
    parser.add_argument("--outfile", type=str, default=None, help="Output file as JSON")
    parser.add_argument("--clap_ckpt", type=str, default="data/music_audioset_epoch_15_esc_90.14.pt", help="Checkpoint file for the CLAP model")
    args = parser.parse_args()

    if args.outfile is None:
        os.makedirs("data", exist_ok=True)
        args.outfile = os.path.join(
            "data",
            "scores_clap_%s.json" % os.path.splitext(args.gemini_file.split("_")[-1])[0]
        )
        logging.info("Will write output to %s because no path was provided." % args.outfile)

    # Load the JSONL files
    essentia_data = load_jsonl(args.essentia_file)
    gemini_data = load_jsonl(args.gemini_file)

    concept_info = {}
    for item in gemini_data:
        example = "/".join(item["example"].split("/")[-5:])
        concept_info[example] = {"gemini": item}

    for item in essentia_data:
        example = "/".join(item["example"].split("/")[-5:])
        assert example in concept_info, example
        concept_info[example]["essentia"] = item

    audio_files = glob.glob(
        os.path.join(
            args.input_dir,
            "**",
            "*.wav"
        ),
        recursive=True
    )

    audio_files_by_example = {}
    for audio_file in audio_files:
        example = "/".join(os.path.dirname(audio_file).split("/")[-5:])
        assert example in concept_info, example
        audio_files_by_example.setdefault(example, [])
        audio_files_by_example[example].append(audio_file)

    # Load the CLAP model
    model = laion_clap.CLAP_Module(
        enable_fusion=False,
        device="cuda",
        amodel="HTSAT-base",
        tmodel="roberta"
    )
    model.load_ckpt(args.clap_ckpt)

    if os.path.isfile(args.outfile):
        with open(args.outfile) as json_file:
            concept_info = {
                **concept_info,
                **json.load(json_file)
            }

    for example, item in tqdm(concept_info.items()):
        if "clap" in item["gemini"]:
            if all([("clap" in c) for c in item["gemini"]["concepts"]]):
                print("CLAP scores already computed for %s" % example)
                continue
            else:
                print("CLAP scores already computed for %s, but not all concepts" % example)

        audio_files = audio_files_by_example[example]

        audio_embeddings = model.get_audio_embedding_from_filelist(
            audio_files,
            use_tensor=True
        )

        # Compute the CLAP scores
        gemini_name = item["gemini"]["overall_name"]
        gemini_description = item["gemini"]["overall_summary"]
        gemini_embeddings = model.get_text_embedding([gemini_name, gemini_description], use_tensor=True)

        gemini_concepts = [v["description"] for v in item["gemini"]["concepts"]]

        clap_gemini_name, clap_gemini_summary = (gemini_embeddings @ audio_embeddings.T).mean(dim=1)

        clap_geminiconcepts = []
        if len(gemini_concepts) > 0:
            gemini_conceptembeddings = model.get_text_embedding(gemini_concepts, use_tensor=True)
            clap_geminiconcepts = (gemini_conceptembeddings @ audio_embeddings.T).mean(dim=1).squeeze()
            clap_geminiconcepts = torch.atleast_1d(clap_geminiconcepts).detach().cpu().numpy().tolist()

        for k, v in item["essentia"].items():
            if not isinstance(v, list):
                continue

            for i, vi in enumerate(v):
                assert "description" in vi, vi
                essentia_embeddings = model.get_text_embedding([vi["description"]], use_tensor=True)
                clap_essentia = (essentia_embeddings @ audio_embeddings.T).mean().item()
                item["essentia"][k][i]["clap"] = clap_essentia
                assert "clap" in vi, vi

        concept_info[example]["gemini"]["clap_name"] = clap_gemini_name.item()
        concept_info[example]["gemini"]["clap"] = clap_gemini_summary.item()

        for i, clap_score in enumerate(clap_geminiconcepts):
            concept_info[example]["gemini"]["concepts"][i]["clap"] = clap_score

        with open(args.outfile, "w") as json_file:
            json.dump(concept_info, json_file, indent=4)


def load_jsonl(filepath: str) -> list[dict]:
    with open(filepath) as jsonl_file:
        lines = jsonl_file.readlines()

    return [json.loads(line) for line in lines]


if __name__ == "__main__":
    main()

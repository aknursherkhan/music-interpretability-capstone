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
import shutil
import argparse
import json
import glob
from tqdm.auto import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_pattern", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    cfg_files = glob.glob(
        os.path.join(
            args.src_pattern,
            "**",
            "cfg.json"
        ),
        recursive=True
    )

    for cfg_file in tqdm(cfg_files):
        with open(cfg_file) as json_file:
            cfg = json.load(json_file)

        model_name = cfg["model_name"]
        hook_layer = cfg["hook_layer"]
        expf = cfg["expansion_factor"]
        k = cfg["activation_fn_kwargs"]["k"]

        out_dir = os.path.join(
            args.output_dir,
            "sae-%d_k_%d_%d" % (expf, k, hook_layer),
            model_name
        )

        src_dir = os.path.dirname(cfg_file)

        shutil.copytree(src_dir, out_dir, dirs_exist_ok=True)
        print(src_dir, out_dir)


if __name__ == "__main__":
    main()

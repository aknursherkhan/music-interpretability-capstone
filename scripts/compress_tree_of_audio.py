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
import glob
import subprocess
import functools
import multiprocessing
from tqdm.auto import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing WAV files to compress.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save compressed OPUS files.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel workers to use for compression.")
    args = parser.parse_args()

    # Check if ffmpeg's installed
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg does not seem to be installed. Please install it to use this script.")

    files = glob.glob(
        os.path.join(
            args.input_dir,
            "**",
            "*.wav"
        ),
        recursive=True
    )

    with multiprocessing.Pool(args.num_workers) as pool:
        list(
            tqdm(
                pool.imap(
                    functools.partial(compress_audio, input_dir=args.input_dir, output_dir=args.output_dir),
                    [os.path.relpath(f, args.input_dir) for f in files]
                ),
                total=len(files)
            )
        )


def compress_audio(filepath: str, input_dir: str, output_dir: str = "/") -> None:
    """Compresses a single audio file to OPUS format. Useful for interactive dashboard."""
    output_filepath = os.path.join(
        output_dir,
        filepath
    ).replace(".wav", ".opus")

    if os.path.isfile(output_filepath):
        return

    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)

    subprocess.run([
        "ffmpeg",
        "-i",
        os.path.join(input_dir, filepath),
        "-c:a",
        "libopus",
        "-b:a",
        "128k",
        output_filepath
    ], check=True)


if __name__ == "__main__":
    main()

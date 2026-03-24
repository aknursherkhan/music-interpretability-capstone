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

import logging
import torch
import torchaudio
import datasets


class FMADataset(torch.utils.data.Dataset):
    def __init__(
        self,
        path: str = "benjamin-paine/free-music-archive-large",
        cache_dir: str = "~/.cache/huggingface/datasets",
        sr: int = 32000,
        duration: float = 30,
        split: str = "train",
        seed: int = 42,
        split_ratio: float = 0.8
    ) -> None:
        self.path = path
        self.cache_dir = cache_dir
        self.sr = sr
        self.duration = duration
        self.split = split

        # There aren't separate splits for FMA, so we load the whole dataset and split it ourselves
        self.ds = datasets.load_dataset(
            self.path,
            cache_dir=self.cache_dir
        )["train"]

        self.ds = self.ds.shuffle(seed=seed)
        self.ds = self.ds.select(range(int(len(self.ds) * split_ratio))) if self.split == "train" else self.ds.select(range(int(len(self.ds) * split_ratio), len(self.ds)))

        # Remove all that fail to load
        num_examples = len(self.ds)
        self.ds = self.ds.filter(lambda example: self._check_audio(example))
        logging.info("Filtered out %d/%d examples" % (len(self.ds) - num_examples, num_examples))

    def _check_audio(self, example: dict) -> bool:
        try:
            torch.from_numpy(example["audio"]["array"]).float()
        except:
            logging.warning("Failed to load the audio for example %d." % example["id"])
            return False

        return True

    def __len__(self) -> int:
        return self.ds.num_rows

    def __getitem__(self, idx: int) -> torch.Tensor:
        example = self.ds[idx]
        audio = torch.from_numpy(example["audio"]["array"]).float()

        if audio.ndim > 1:
            audio = torch.mean(audio, dim=0)

        sr = example["audio"]["sampling_rate"]
        if sr != self.sr:
            audio = torchaudio.functional.resample(audio, sr, self.sr)

        desired_duration = int(self.sr * self.duration)
        audio = audio[:desired_duration]

        if len(audio) < desired_duration:
            audio = torch.nn.functional.pad(audio, (0, desired_duration - len(audio)))

        return audio

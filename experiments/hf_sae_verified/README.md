# Verified FMA MusicGen SAE study

This extends the preserved `hf_sae_pilot` with a balanced original-FMA sample,
official artist-disjoint train/validation/test splits, verified `genre_top` labels,
two residual layers, repeated SAE initializations, reconstruction baselines,
held-out genre probes, and auditable listening examples.

Start with `run/RESULTS.html` and `run/PRESENTATION_NOTES.md` after completion.
Full methods and limitations are in `run/EXPERIMENT_REPORT.md`.

## Reproduce

Use the existing environment, without CUDA or xFormers:

```sh
/opt/anaconda3/envs/musicdiscovery/bin/python prepare_official.py
/opt/anaconda3/envs/musicdiscovery/bin/python extract.py
/opt/anaconda3/envs/musicdiscovery/bin/python train.py
/opt/anaconda3/envs/musicdiscovery/bin/python analyze.py
/opt/anaconda3/envs/musicdiscovery/bin/python examples.py
/opt/anaconda3/envs/musicdiscovery/bin/python validate.py
/opt/anaconda3/envs/musicdiscovery/bin/python report.py
```

Run scripts from this directory or use their absolute paths. `run` points to the
saved output directory. The model must already be cached locally. On macOS,
Apple MPS must be visible to the process; restricted execution may report it
unavailable even when the hardware supports it. Extraction falls back to CPU;
training uses CPU because the measured training benchmark was faster there.

`prepare_official.py` reads metadata directly from the official FMA archive and
downloads only the selected MP3 entries. It validates CRC32 and file size and
stores SHA256 identities. Network access is necessary for that stage only.
The original pilot supplies the 75 track IDs excluded from this sample and an
audio smoke input; its artifacts are read but never modified.

`extract.py` resumes completed per-track caches. The deadline stop is explicitly
configured for 23 September 2026 at 12:15 Berlin; change or remove that bound for
a later reproduction. It uses float32 inference and float16 activation storage.
The final wrapper-equivalence and storage-error checks are saved.

`train.py` skips completed models. To rerun from scratch, use a separate output
directory or archive the current outputs first. The predeclared training budget
is 30 epochs or 1,000 seconds per model, with validation early stopping.
Different hardware can therefore complete a different number of epochs.

`validate.py` independently checks genre identities, split separation,
normalization, checkpoints, recomputed metrics, probes and exported figures.
Visual inspection is recorded separately in the run's final audit.

The SAE, supervised genre probes, and descriptive PCA/t-SNE have distinct roles.
Do not treat genre-probe accuracy or a filtered-feature count as proof of
semantic interpretability or causal steering.

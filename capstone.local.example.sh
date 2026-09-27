# Copy to capstone.local.sh and set your machine's paths. Keep that copy out of Git.
export MUSIC_AUDIO_ROOT="/absolute/path/to/fma/audio"
# Optional: omit MUSIC_CACHE_ROOT if you only copied the ten MP3s to Drive.
export MUSIC_CACHE_ROOT="/absolute/path/to/verified/per_track"
export MUSIC_RUN_ROOT="/absolute/path/to/capstone-storage/runs"
# Model downloads are never triggered by the smoke command.
# Set HF_HOME before explicitly downloading a model in a future step.
# export HF_HOME="/absolute/path/to/capstone-storage/model-cache"

mkdir -p ess_tens

cat > /tmp/ess_models.txt <<'EOF'
https://essentia.upf.edu/models/autotagging/msd/msd-musicnn-1.pb
https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb
https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.pb
https://essentia.upf.edu/models/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.pb
https://essentia.upf.edu/models/classification-heads/mtg_jamendo_top50tags/mtg_jamendo_top50tags-discogs-effnet-1.pb
https://essentia.upf.edu/models/classification-heads/moods_mirex/moods_mirex-audioset-vggish-1.pb
https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
https://essentia.upf.edu/models/feature-extractors/vggish/audioset-vggish-3.pb
https://essentia.upf.edu/models/classification-heads/msd/msd-msd-musicnn-1.pb
EOF

cat /tmp/ess_models.txt | xargs -n 1 -P 4 -I {} sh -c '
  pb_url="{}"
  json_url="${pb_url%.pb}.json"
  pb_file="ess_tens/$(basename "$pb_url")"
  json_file="ess_tens/$(basename "$json_url")"

  download_if_missing() {
    url="$1"
    file="$2"
    name=$(basename "$url")

    if [ -f "$file" ]; then
      echo "Skipping $name (already downloaded)"
      return 0
    fi

    echo "Downloading $name"
    curl -L --fail --progress-bar "$url" -o "$file"
    echo "Done: $name"
  }

  download_if_missing "$pb_url" "$pb_file" &&
  download_if_missing "$json_url" "$json_file"
'

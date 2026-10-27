#!/usr/bin/env python3
"""Verify publication hashes, local links and core cross-table research identities."""
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    return json.loads((ROOT / name).read_text())


def rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = read_json('docs/publication_manifest.json')
    failures = []
    for name, expected in manifest['files'].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append('hash: ' + name)
        if path.suffix == '.md' and path.exists():
            text = path.read_text()
            if '\u2014' in text:
                failures.append('em dash: ' + name)
            for target in re.findall(r'\]\(([^)]+)\)', text):
                if re.match(r'https?://|mailto:|#', target):
                    continue
                if not (path.parent / target.split('#')[0]).exists():
                    failures.append('link: ' + name + ' -> ' + target)
    def check(name, condition):
        if not condition:
            failures.append(name)
    base = 'results/layer6_v2/'
    baseline = rows(base + '01_cache_validation/feature_regression_baseline.csv')
    check('4096 baseline rows', len(baseline) == 4096)
    check('selected event count', sum(int(x['activation_count']) for x in baseline) == 119951616)
    check('observed features', sum(int(x['activation_count']) > 0 for x in baseline) == 362)
    status = rows(base + '06_pretopk_competition/feature_pretopk_status.csv')
    counts = {s: sum(x['status'] == s for x in status)
              for s in ['A_never_positive', 'B_positive_never_selected', 'C_selected']}
    check('dictionary partition', counts == {'A_never_positive': 2322,
          'B_positive_never_selected': 1412, 'C_selected': 362})
    check('Step 6 summary partition', counts == read_json(base + '06_pretopk_competition/summary.json')['feature_status'])
    check('cross-step selected counts', [int(x['selected_count']) for x in status] == [int(x['activation_count']) for x in baseline])
    summary = read_json(base + '07_reconstruction_analysis/summary.json')
    check('reconstruction MSE', summary['coordinate_mse'] == 0.0028236679757829416)
    tracks = rows(base + '07_reconstruction_analysis/track_reconstruction_summary.csv')
    # The per-track table supplies a separate aggregation path to the global mean.
    mse_key = next((k for k in tracks[0] if k in {'mean_coordinate_mse', 'coordinate_mse'}), None)
    check('track MSE field', mse_key is not None)
    if mse_key:
        check('track mean reproduces global MSE', abs(sum(float(x[mse_key]) for x in tracks) / len(tracks) - summary['coordinate_mse']) < 1e-12)
    listening = read_json(base + '08a_blind_listening/validation.json')
    check('listening counts', listening['audio_clip_count'] == 96 and sum(listening['pairs_per_candidate'].values()) == 48)
    check('blinded manifest rows', len(rows(base + '08a_blind_listening/listening_manifest_blinded.csv')) == 48)
    extraction = read_json('results/production_extraction/accounting.json')['splits']
    check('extraction total', sum(x['retained_tracks'] for x in extraction.values()) == 24976)
    check('extraction shards', sum(x['shards_all_five_layers'] for x in extraction.values()) == 7820)
    l22 = read_json('results/layer22/FINAL_SUMMARY.json')
    check('Layer 22 complete', l22['status'] == 'PASS' and l22['actual_vectors'] == 29791808 and l22['updates'] == 930994)
    check('Layer 22 validation', l22['validation']['observed_features'] == 432 and l22['validation']['coordinate_mse'] == 0.0034816329355558365)
    archive = read_json('results/layer22/archive_verification.json')
    check('Layer 22 saved archive verification', archive['all_entry_hashes_match'] and archive['sha_sidecar_matches'] and archive['historical_failed_checks'] == 0)
    print(json.dumps({'status': 'FAIL' if failures else 'PASS',
          'publication_files_checked': len(manifest['files']), 'failures': failures}, indent=2))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())

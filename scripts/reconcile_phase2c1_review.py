"""Reproduce the reviewed Phase 2C-1 summary from the archived analyzer output.

The pinned analysis script only checks the numerical gate. This separate step
records the subsequent budget stop without changing the original analysis.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/retrieval_v3/phase2c1'
ARCHIVE = BASE / 'analysis_summary_original_20261216.json'
SUMMARY = BASE / 'analysis_summary.json'
ORIGINAL = 'dc7b98887fff759b2a3fbc280c65bc7dec9fdb2bd4b52d0231d46b8e3cbb5141'
REPORT = ROOT / 'reports/retrieval_v3/phase2c1/report_original_20261216.md'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed_summary():
    if digest(ARCHIVE) != ORIGINAL or digest(REPORT) != '2fb2b8bc99b4a195606b8895a970b31495521288979cc4cbb8c0074d9d5cf4d7':
        raise ValueError('Archived report or summary changed')
    data = json.loads(ARCHIVE.read_text())
    for key, filename in [('protocol', 'retrieval_v3_phase2c1.md'), ('addendum', Path(data['addendum_path']).name)]:
        if digest(ROOT / 'protocols' / filename) != data[key + '_sha256']:
            raise ValueError(f'Changed {key}')
    for name in ('responses', 'candidate_scores', 'six_layer_probe'):
        if digest(BASE / 'eval_modal_a10/raw' / (name + '.jsonl')) != data[name + '_jsonl_sha256']:
            raise ValueError(f'Changed raw artifact {name}')

    with (ROOT / 'reports/retrieval_v3/phase2b1/phase2b1_items.csv').open() as source:
        historical = list(csv.DictReader(source))
    planned = sum(int(x['output_tokens']) * {'mid_1118': 3, 'mid_structured': 2}.get(x['condition'], 0)
                  for x in historical if int(x['table_index']) == 0)
    first = BASE / 'eval_modal_a10/shards/phase2b1_dev_64k_t000/shard_summary.json'
    observed = json.loads(first.read_text())['total_output_tokens']
    if (planned, observed) != (1014, 6118):
        raise ValueError('This review applies only to the December 16 run')
    reason = ('Protocol section 7 budget stop after t000. The forecast rule changed before '
              'resumption. The cross-GPU addendum covered only the historical comparison.')
    outcome = data['decision']
    data['behavioral_outcome'] = {
        'decision': outcome['decision'],
        'interpretation': 'Exploratory only. Thresholds applied to completed cells.',
        'criteria_passed': {k: outcome[k]['n_criteria_passed']
                            for k in ('primary_mid_1118', 'secondary_mid_structured')},
    }
    for key in ('decision', 'decision_under_original_unamended_gate'):
        d = data[key]
        d['valid_and_complete'] = False
        d['invalid_reasons'].append(reason)
        d['decision'] = 'INVALID_OR_INCOMPLETE'
    data['operational_review'] = {
        'date_utc': '2026-12-16',
        'original_analysis': ARCHIVE.name,
        'original_analysis_sha256': ORIGINAL,
        'original_report_sha256': digest(REPORT),
        'all_scheduled_cells_present': True,
        'budget_stop_after_table': 't000',
        't000_planned_tokens': planned,
        't000_observed_tokens': observed,
        'resume_forecast_basis': 'Observed tokens per cell versus 1185.25 planned across all cells',
        'shard_timeout_seconds': [1500, 1200, 1200, 1200],
        'launcher_sha256_in_addendum': 'd8ee65ec0e285bb11848249da8ed3d2d5761481a69018f4d623155dd6dbbbc6a',
        'launcher_sha256_at_review': 'f7c4b25de76f89d716d3508cf4520a93df3b75e56b278fa6d075ed7b2e0f1113',
        'modal_additional_app_charges_usd': 1.090798,
        'modal_including_diagnostic_usd': 1.126163,
        'modal_monthly_billing_delta_usd': 1.0945,
        'additional_ceiling_usd': 1.5,
        'ceiling_exceeded': False,
    }
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Apply review to the original canonical output')
    args = parser.parse_args()
    result = json.dumps(reviewed_summary(), indent=2) + '\n'
    if SUMMARY.read_text() != result:
        if not args.write or digest(SUMMARY) != ORIGINAL:
            raise SystemExit('Reviewed summary differs. Refusing to overwrite unrelated changes.')
        SUMMARY.write_text(result)
    print('Verified reviewed summary', digest(SUMMARY))

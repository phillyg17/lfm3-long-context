"""Create a new, hash-verified derived summary without modifying inference artifacts."""
import argparse
import json
from pathlib import Path
from run_ruler_screen import ROOT, load_existing_jsonl, summarize_graded
from lfm3_lc.provenance import sha256_file, sha256_json, validate_response_rows, write_new_json, execution_identity
from lfm3_lc.ruler_adapter import load_ruler_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--output-name', default='summary_v3.json')
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name == 'summary.json':
        raise ValueError('Use a new derived filename, not summary.json')
    run = args.run_dir.resolve()
    original = json.loads((run / 'summary.json').read_text())
    manifest = json.loads((run / 'run_manifest.json').read_text())
    items, _, meta = load_ruler_dataset(args.dataset_dir.resolve())
    for key, field in [('dataset_items_manifest_sha256', 'items_manifest_sha256'),
                       ('dataset_prompts_gz_sha256', 'prompts_gz_sha256')]:
        if manifest['binding'][key] != meta[field]:
            raise ValueError('Dataset identity mismatch')
    hashes = {}
    for name in ('responses', 'graded'):
        hashes[name + '_jsonl_sha256'] = sha256_file(run / 'raw' / (name + '.jsonl'))
        if hashes[name + '_jsonl_sha256'] != original[name + '_jsonl_sha256']:
            raise ValueError(f'{name} hash differs from completed summary')
    responses = load_existing_jsonl(run / 'raw/responses.jsonl')
    graded = load_existing_jsonl(run / 'raw/graded.jsonl')
    ids = {r['item_id'] for r in responses}
    selected = [it for it in items if it['item_id'] in ids]
    from lfm3_lc.provenance import sha256_text
    if sha256_text('\n'.join(it['item_id'] for it in selected)) != manifest['binding']['selected_items_sha256']:
        raise ValueError('Selected items mismatch')
    validate_response_rows(responses, [it['item_id'] for it in selected], sha256_json(manifest['binding']))
    if len(graded) != len(ids) or {g['item_id'] for g in graded} != ids:
        raise ValueError('Grading coverage mismatch')
    summary = summarize_graded(selected, {r['item_id']: r for r in responses}, {g['item_id']: g for g in graded})
    summary.update(hashes)
    summary['source_summary_sha256'] = sha256_file(run / 'summary.json')
    summary['source_run_manifest_sha256'] = sha256_file(run / 'run_manifest.json')
    summary['derivation_identity'] = execution_identity(ROOT, Path(__file__).resolve(), 'analysis-only')
    summary['summary_builder_sha256'] = sha256_file(ROOT / 'scripts/run_ruler_screen.py')
    summary['correction_note'] = 'Recomputed from preserved raw records. MPS endpoint samples are not within-request peaks; unavailable memory metrics are null.'
    write_new_json(run / args.output_name, summary)
    print(f'Created {run / args.output_name}: {summary["n_items"]} items, score {summary["macro_official_score_pct"]}')


if __name__ == '__main__':
    main()

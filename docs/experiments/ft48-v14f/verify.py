"""Read-only, Python 3.9+. No training dependencies or network requests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
E = HERE / 'evidence'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def require(cond, message):
    if not cond:
        raise ValueError(str(message))


def recount(root, mode, part, expected, model_sha):
    folder = root / ('stream' if mode == 'stream' else 'native-aligned')
    require(sha(folder / 'run.json') == expected['run_sha'], folder)
    require(sha(folder / 'summary.json') == expected['summary_sha'], folder)
    run = read(folder / 'run.json')
    require(run['policy_groups'][0]['policy_sha256'] == model_sha, 'policy mismatch')
    for key in ('library_sha256', 'dataset_manifest_sha256', 'config_sha256',
                'model_xml_sha256', 'ready_state_sha256'):
        require(run[key] == expected[key], key)
    for row in part:
        path = folder / f"env-{int(row['shard']) - 1}-results.csv"
        require(sha(path) == row['results_sha256'], path)
        with path.open(encoding='utf-8-sig', newline='') as f:
            trials = list(csv.DictReader(f))
        require([int(r['shot']) for r in trials] == list(range(1, 201)), path)
        counts = dict(n=len(trials), contact=sum(int(r['contacts']) > 0 for r in trials),
                      legal=sum(int(r['legal']) for r in trials),
                      valid_plan=sum(int(r['valid_plans']) > 0 for r in trials),
                      completed=sum(int(r['complete']) for r in trials))
        require(all(int(row[k]) == v for k, v in counts.items()), path)
    print('Raw results and context matched:', mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit-root', type=Path, help='original full FT48 training tree')
    parser.add_argument('--inputs', type=Path, help='directory containing bank and teachers')
    parser.add_argument('--checkpoint', type=Path, help='optional frozen 65000 EMA source checkpoint')
    parser.add_argument('--onnx', type=Path, help='optional exported policy.onnx')
    parser.add_argument('--main-results', type=Path, help='original main run with stream and native-aligned')
    parser.add_argument('--blind-results', type=Path, help='original blind run with stream and native-aligned')
    a = parser.parse_args()
    require(bool(a.inputs) == bool(a.kit_root), 'Use --kit-root and --inputs together')
    cfg, receipt, frozen = [read(E / n) for n in ('effective_config.json', 'fresh_start.json', 'frozen.json')]
    meta = read(E / 'onnx_fields.json')
    require(meta['ft48_v13_b'] == receipt['v13_b_route'] == 'home-47-35-30-lowdrive-v2', 'B route')
    require(meta['supermimic_actor_weights'] == 'polyak_average', 'expected EMA export')
    require(meta['supermimic_planner_stream'] == '1', 'streaming flag')
    require(meta['ft48_v13_actor_radius'] == 'masked', 'actor radius')
    require(meta['ft48_v13_right_public'] == receipt['v13_right_public_sha256'], 'step router')
    require(frozen['run']['iteration'] == 65000 and frozen['weights'] == 'ema', 'Wrong model')
    for field, expected in [('num_envs', 6144), ('max_iterations', 100000), ('seed', 17),
                            ('resume', None), ('wm_only_iterations', 200), ('frames', 10),
                            ('actor_architecture', 'single_mlp_causal_v1')]:
        require(cfg[field] == expected, field)
    for field, expected in [('teacher_p0_sha256', receipt['teacher_p0_sha256']),
                            ('ft166_virtual_landing', True), ('legal_virtual_returns', True),
                            ('calibrate_streaming_planner', False), ('p0_fixed_velocity', False),
                            ('v13_mask_actor_radius', True), ('waist_overspeed', 0.0),
                            ('step_reach', 0.0), ('right_bh_trial', '')]:
        require(cfg['task'][field] == expected, field)
    path = REPO / 'FT48_KIT.json'
    require(sha(path) == receipt['source_version'] == frozen['run']['source_version'], path)
    require(sha(REPO / receipt['recipe']) == receipt['recipe_sha256'], 'recipe mismatch')
    kit = read(path)
    ext = read(E / 'bank_requirements.json')
    require(len(kit['files']) == 683 and len(kit['inputs']) == 18, 'unexpected kit shape')
    require(set(kit['inputs']) == set(ext['input_keys']), 'unknown input')
    external = set(ext['external_kit_files']) | set(ext['inherited_lfs'])
    require(len(external) == 110 and external <= set(kit['files']), 'unknown large file')
    for name, expected in kit['files'].items():
        if name not in external:
            require(sha(REPO / name) == expected, name)
    print(f'Local kit hashes OK: {len(kit["files"]) - len(external)}. Excluded: {len(external)} + 18 inputs.')
    if a.kit_root:
        require(sha(a.kit_root / path.name) == sha(path), 'different source snapshot')
        for root, entries in ((a.kit_root, kit['files']), (a.inputs, kit['inputs'])):
            for name, expected in entries.items():
                require(sha(root / name) == expected, name)
        print('External kit OK: 683 + 18')
    for path, expected in [(a.checkpoint, frozen['run']['checkpoint_sha256']), (a.onnx, frozen['onnx_sha256'])]:
        if path:
            require(sha(path) == expected, path)
            print('Model hash OK:', path.name)
    receiver = REPO / 'a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong'
    planner = read(E / 'planner_sources.json')
    for mode, item in planner.items():
        for root, mapping in [(receiver, item['receiver']), (HERE / 'planner' / mode, item['files'])]:
            for name, expected in mapping.items():
                require(sha(root / name) == expected, name)
    with (E / 'shards.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 24 and len(frozen['protocols']) == 4, 'shard count')
    for name, score in frozen['protocols'].items():
        mode = 'stream' if name.endswith('_stream') else 'native'
        require(planner[mode]['library_sha256'] == score['library_sha256'], name)
        for filename, digest in score['config_sha256'].items():
            require(sha(HERE / 'planner/config' / filename) == digest, filename)
        part = [r for r in rows if r['series'] == name]
        require(sorted(int(r['shard']) for r in part) == list(range(1, 7)), name)
        require(all(0 <= int(r['legal']) <= int(r['contact']) <= int(r['n']) == 200 for r in part), name)
        for k, key in [('n', 'trials'), ('contact', 'contact_trials'), ('legal', 'legal_returns'),
                       ('valid_plan', 'valid_plan_trials'), ('completed', 'naturally_completed_trials')]:
            require(sum(int(r[k]) for r in part) == score[key], (name, key))
        source = a.blind_results if name.startswith('blind-') else a.main_results
        if source:
            recount(source, mode, part, score, frozen['onnx_sha256'])
        n, legal = score['trials'], score['legal_returns']
        print(f'{name}: {legal}/{n} = {100 * legal / n:.2f}')
    snippets = read(E / 'ik_sources.json')
    for page in sorted({item['page'] for item in snippets}):
        blocks = (HERE / 'ik' / page).read_text().split('\x60\x60\x60python\n')[1:]
        got = [hashlib.sha256(b.split('\n\x60\x60\x60')[0].encode()).hexdigest() for b in blocks]
        require(got == [i['snippet_sha256'] for i in snippets if i['page'] == page], page)
    print('Planner files, receiver, IK excerpts and frozen totals OK. No rollout was run.')


if __name__ == '__main__':
    main()

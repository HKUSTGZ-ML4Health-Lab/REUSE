"""REUSE command line for prepared target-pair examples."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'reuse' / '_engine'
CHECKPOINT = ROOT / 'weights' / 'pretrained_diffusion.pt'
SEED = 2021
PRODUCTS = ('ligands.sdf', 'metrics.csv', 'run.log')


def catalog():
    return {item['idx']: ROOT / item['case'] for item in load_json(ROOT / 'demo_data/index.json')}


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(case_path):
    files = [case_path, CHECKPOINT, Path(__file__)]
    files.extend(sorted((case_path.parent / 'inputs').glob('*')))
    files.extend(sorted((ROOT / 'configs').glob('*')))
    files.extend(sorted(ENGINE.rglob('*.py')))
    files.append(ENGINE / 'utils/evaluation/fpscores.pkl.gz')
    return hashlib.sha256(''.join(sha256(p) for p in files).encode()).hexdigest()


def valid_result(folder, case_path):
    receipt = folder / 'summary.json'
    if not receipt.is_file():
        return False
    data = load_json(receipt)
    return (
        data['input_sha256'] == fingerprint(case_path)
        and all((folder / name).is_file() and sha256(folder / name) == data['files'][name] for name in PRODUCTS)
    )


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def run_stage(label, args, work, env, log):
    start = time.monotonic()
    with log.open('a') as stream:
        print(f'{utc_now()}  {label} started', file=stream, flush=True)
        print(f'{label} started', flush=True)
        command = [sys.executable, '-u', *map(str, args)]
        subprocess.run(command, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic() - start
        print(f'{utc_now()}  {label} completed in {elapsed:.1f} s', file=stream, flush=True)
        print(f'{label} completed in {elapsed:.1f} s', flush=True)
    return elapsed


def export_results(case, output, pair_path, report):
    import torch
    from rdkit import Chem

    final = output / 'work' / 'final' / pair_path / 'sample.pt'
    ligands = torch.load(final, map_location='cpu', weights_only=False)['mols']
    final_eval = output / 'work' / 'final_dock' / pair_path
    t1, t2 = (
        pickle.loads((final_eval / name).read_bytes())
        for name in ('eval_all_self.pkl', 'eval_all.pkl')
    )
    if len(ligands) != 3 or len(t1) != 3 or len(t2) != 3:
        raise RuntimeError('The final selection must contain three evaluated candidates')
    rows = []
    with Chem.SDWriter(str(output / 'ligands.sdf')) as writer:
        for rank, (mol, first, second) in enumerate(zip(ligands, t1, t2), 1):
            smiles = Chem.MolToSmiles(mol)
            if not smiles or mol.GetNumConformers() == 0 or first['smiles'] != second['smiles']:
                raise ValueError(f'Invalid final candidate at rank {rank}')
            first_score = float(first['vina']['dock'][0]['affinity'])
            second_score = float(second['vina']['dock'][0]['affinity'])
            chem = first['chem_results']
            hit = first_score <= case['vina_thresholds'][0] and second_score <= case['vina_thresholds'][1]
            row = {
                'rank': rank, 'smiles': smiles,
                'vina_t1': first_score, 'vina_t2': second_score,
                'vina_sum': first_score + second_score, 'vina_weaker': max(first_score, second_score),
                'qed': float(chem['qed']), 'sa': float(chem['sa']),
                'dual_hit': int(hit), 'feasible_dual_hit': int(hit and chem['qed'] >= 0.5 and chem['sa'] >= 0.5),
            }
            if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                raise ValueError(f'Non-finite score at rank {rank}')
            named = Chem.Mol(mol)
            named.SetProp('_Name', f'idx{case["idx"]:04d}-{rank}')
            for key, value in row.items():
                named.SetProp(key, str(value))
            writer.write(named)
            rows.append(row)
    with (output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ('vina_t1', 'vina_t2', 'vina_sum', 'vina_weaker', 'qed', 'sa', 'dual_hit', 'feasible_dual_hit')
    return {**{k: mean(row[k] for row in rows) for k in keys},
            'diversity': report['final_official_metrics']['diversity']}


def run_case(case_path, output, device, resume=False):
    output = output.resolve()
    work = output / 'work'
    case = load_json(case_path)
    idx = case['idx']
    pair = case['pair']
    pair_path = Path(str(pair[0])) / str(pair[1])
    frontier = work / 'frontier' / pair_path / 'sample.pt'
    log = output / 'run.log'
    plan = work / 'plan.json'
    before = utc_now()
    timers = {}
    start = time.monotonic()
    previous_elapsed = 0.0
    continuing = resume and frontier.is_file() and log.is_file() and plan.is_file()
    if output.exists():
        if resume and valid_result(output, case_path):
            print(f'Using completed run {output.name}', flush=True)
            return
        if (output / 'summary.json').exists() or not continuing:
            raise FileExistsError(f'Choose a fresh output folder. Output already exists at {output}')
        prior_plan = load_json(plan)
        if prior_plan['pair'] != pair or prior_plan['synergy_idx'] != idx:
            raise ValueError(f'Run checkpoint belongs to a different case in {output}')
        stage_log = log.read_text(errors='replace')
        for key, stage in (('setup', 'Case setup'), ('generation', 'Generation and search')):
            finished = re.search(rf'{stage} completed in ([0-9.]+) s', stage_log)
            if finished is None:
                raise ValueError(f'Run checkpoint is missing a completed {stage} stage')
            timers[key] = float(finished[1])
        before = stage_log.splitlines()[0].split(maxsplit=1)[0]
        previous_elapsed = sum(timers.values())
        with log.open('a') as stream:
            print(f'{utc_now()}  Resuming docking from the completed generation checkpoint', file=stream)
    else:
        work.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        REUSE_CASE=str(case_path),
        REUSE_TMP=str(work / 'tmp'),
        PYTHONPATH=os.pathsep.join(filter(None, (str(ENGINE), env.get('PYTHONPATH')))),
        PYTHONHASHSEED=str(SEED),
        TZ='UTC',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='8',
        PYTHONDONTWRITEBYTECODE='1',
    )
    print(f'REUSE idx {idx} | pair {pair[0]}/{pair[1]} | seed {SEED} | {before}', flush=True)
    if not continuing:
        timers['setup'] = run_stage('Case setup', [
            ENGINE / 'scripts/sman9_runtime_control.py', 'plan',
            '--run_id', f'reuse-idx{idx:04d}', '--synergy_idx', idx,
            '--pair_idx1', pair[0], '--pair_idx2', pair[1],
            '--archive_mode', 'archive_free', '--validation_mode', 'formal',
            '--registry_path', work / 'registry.sqlite3', '--enable_pair_memory_upgrade', 'false',
            '--enable_lane_memory_bias', 'false', '--force_difficulty_class', 'hard',
            '--plan_json_path', plan,
        ], work, env, log)
    runtime = load_json(plan)
    if not continuing:
        sampler_config = work / 'sampling.yml'
        config = (ROOT / 'configs/sampling.yml').read_text().replace(
            '../pretrained_models/pretrained_diffusion.pt', json.dumps(str(CHECKPOINT))
        )
        sampler_config.write_text(config)
        variables = {
            **runtime['preset_values'], 'SYNERGY_IDX': idx, 'VINA_SEED': SEED,
            'RUN_PLAN_PATH': plan, 'DIRECT_PROGRAMS': ROOT / 'configs/seed_programs.json', 'RESULT_ROOT': work / 'frontier', 'ARCHIVE_SAMPLE_PATH': '',
            'PAIR_MEMORY_TOPK': runtime['pair_memory_topk'], 'PAIR_MEMORY_MIN_SCORE': runtime['pair_memory_min_score'],
        }
        sampler_options = []
        for option in load_json(ROOT / 'configs/sampler_args.json'):
            match = re.fullmatch(r'\$\{([A-Z0-9_]+)\}', option)
            sampler_options.append(str(variables[match[1]]) if match else option)
        timers['generation'] = run_stage('Generation and search', [
            ENGINE / 'dual_scripts/sample_for_pocket/sman8_dockfirst_compose_sample.py',
            sampler_config, '--device', device, *sampler_options,
        ], work, env, log)
    report_path = work / 'selection.json'
    timers['evaluation'] = run_stage('Docking and final selection', [
        ENGINE / 'scripts/run_sman9_final_finalize.py',
        '--synergy_idx', idx, '--pair_idx1', pair[0], '--pair_idx2', pair[1],
        '--validation_mode', 'formal', '--run_plan_json', plan,
        '--frontier_sample_pt', work / 'frontier' / pair_path / 'sample.pt',
        '--union_sample_root', work / 'union', '--shortlist_sample_root', work / 'shortlist',
        '--rescue_sample_root', work / 'rescue', '--final_sample_root', work / 'final',
        '--union_score_root', work / 'union_score', '--shortlist_full_root', work / 'shortlist_dock',
        '--rescue_full_root', work / 'rescue_dock', '--final_score_root', work / 'final_score',
        '--final_full_root', work / 'final_dock', '--report_json', report_path,
        '--report_md', work / 'selection.md', '--pointer_path', work / 'selected.txt',
        '--historical_fast_report_json', work / 'unused.json', '--run_registry_path', work / 'registry.sqlite3',
        '--difficulty_class', runtime['effective_difficulty_class'],
        '--policy_profile', runtime['policy_profile'], '--reference_profile', runtime['reference_profile'],
        '--preset_name', runtime['preset_name'], '--archive_mode', runtime['archive_mode'],
        '--sampler_elapsed_seconds', timers['generation'], '--vina_seed', SEED,
    ], work, env, log)
    report = load_json(report_path)
    metrics = export_results(case, output, pair_path, report)
    elapsed = previous_elapsed + time.monotonic() - start
    end = utc_now()
    with log.open('a') as stream:
        print(f'{end}  idx {idx} completed in {elapsed:.1f} s | 3 scored molecules', file=stream)
    write_json(output / 'summary.json', {
        'idx': idx, 'pair': pair, 'seed': SEED, 'device': device,
        'started_at': before, 'finished_at': end, 'elapsed_seconds': elapsed,
        'stages_seconds': timers, 'metrics': metrics, 'molecule_count': 3,
        'stage_counts': report.get('counts', {}),
        'input_sha256': fingerprint(case_path), 'checkpoint_sha256': sha256(CHECKPOINT),
        'files': {name: sha256(output / name) for name in PRODUCTS},
    })
    print(f'Completed idx {idx} with 3 scored molecules in {elapsed:.1f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(prog='python -m reuse')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='List the prepared examples')
    run = commands.add_parser('run', help='Generate and score a target-pair example')
    run.add_argument('--idx', type=int, required=True)
    run.add_argument('--device', default='cuda:0')
    run.add_argument('--output-dir', type=Path)
    run.add_argument('--resume', action='store_true', help='Reuse a verified completed output directory')
    args = parser.parse_args()
    cases = catalog()
    if args.command == 'list':
        for idx, path in cases.items():
            pair = load_json(path)['pair']
            print(f'{idx:4d}  {pair[0]:3d}/{pair[1]:3d}')
        return
    if args.idx not in cases:
        parser.error(f'Unknown idx {args.idx}. Run python -m reuse list to view the examples.')
    if args.resume and args.output_dir is None:
        parser.error('--resume requires --output-dir')
    output = args.output_dir or ROOT / 'runs' / f'idx{args.idx:04d}-{time.time_ns()}'
    try:
        run_case(cases[args.idx], output, args.device, args.resume)
    except subprocess.CalledProcessError:
        parser.exit(1, f'Run failed. See {output / "run.log"}\n')


if __name__ == '__main__':
    main()

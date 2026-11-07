#!/usr/bin/env python3
"""Paired G1 analysis: does the frozen StreamVLN policy use the content of its memory frames?

Compares one or more memory-probe runs (run_eval.sh --memory-mode ...) with a
completed uniform baseline on the same episode keys. Everything is computed from
recorded per-episode results; no policy, simulator, or navmesh is run.

Built-in determinism control: memory frames first enter the model at the
generation for observation 32, so actions 1-32 of every episode must be
identical in all modes. Mismatches there measure replay nondeterminism (or a
rendering side effect in ``foreign`` mode), not memory use.

Outputs: a private report (per-episode pairs, episode keys, no instructions)
and optional public JSON/Markdown with aggregates and compact case rows.
Existing outputs are never overwritten.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import sys

from analyze_benchmark import CODE, read_verified_run

sys.path.insert(0, str(CODE / 'integrations/streamvln/scripts'))
import memory_probe  # noqa: E402

SCHEMA_VERSION = 1
MEMORY_START_ACTION = 32  # actions with index >= 32 can depend on memory (num_frames = 32)
CATEGORIES = ('success', 'stop_after_entering', 'limit_after_entering',
              'stop_never_entered_near', 'stop_never_entered_far', 'limit_never_entered')
NEAR_MISS_UPPER_M = 4.0
GOAL_RADIUS_M = 3.0
MEMORY_CRITICAL_FLAGS = ('spatial_revisit', 'goal_entered_then_left', 'late_distance_regression')
PUBLIC_CASE_LIMIT = 48
# Identity fields that must match for a paired comparison; source files differ by design.
# gpu_hardware: H200 and RTX 4090 numerics differ, so cross-hardware pairs are refused by default.
COMPARABLE_IDENTITY = ('annotation_sha256', 'config_sha256', 'model', 'model_integrity', 'gpu_hardware')
# renderer: Mesa llvmpipe and NVIDIA GPU rasterization give different images.
COMPARABLE_PARAMETERS = ('num_frames', 'num_history', 'num_future_steps', 'model_max_length', 'seed', 'renderer')
# Runs recorded before a parameter existed used its default.
PARAMETER_DEFAULTS = {'renderer': 'gpu'}


def outcome_category(row):
    """Disjoint outcome partition from recorded Habitat metrics (same classes as 2026-09-17)."""
    metrics, termination = row['metrics'], row['termination_reason']
    if metrics['success']:
        return 'success'
    if termination not in ('stop', 'invalid_output_stop', 'max_episode_steps'):
        raise ValueError(f'Unexpected termination {termination!r} cannot be hidden in a failure class')
    entered = bool(metrics['oracle_success'])
    if termination == 'max_episode_steps':
        return 'limit_after_entering' if entered else 'limit_never_entered'
    if entered:
        return 'stop_after_entering'
    return 'stop_never_entered_near' if metrics['distance_to_goal'] < NEAR_MISS_UPPER_M else 'stop_never_entered_far'


def first_divergence(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def scene_name(key):
    scene = json.loads(key)[2]
    return Path(scene).stem


def mcnemar_exact(gained, lost):
    """Two-sided exact McNemar p-value on discordant success pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def paired_delta(pairs, field, resamples, rng, by_scene=False):
    """Mean probe-minus-baseline difference with a bootstrap 95% interval."""
    deltas = [p[f'{field}_probe'] - p[f'{field}_baseline'] for p in pairs]
    if not deltas:
        return None
    estimate = sum(deltas) / len(deltas)
    if by_scene:
        groups = defaultdict(list)
        for pair, delta in zip(pairs, deltas):
            groups[pair['scene']].append(delta)
        groups = list(groups.values())
        draws = []
        for _ in range(resamples):
            chosen = [groups[rng.randrange(len(groups))] for _ in groups]
            total = sum(len(g) for g in chosen)
            draws.append(sum(sum(g) for g in chosen) / total)
    else:
        n = len(deltas)
        draws = [sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
    return {'delta': estimate, 'ci95': [percentile(draws, 0.025), percentile(draws, 0.975)],
            'resampling': 'scene clusters' if by_scene else 'episodes', 'resamples': resamples}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def run_identity(run):
    metadata = json.loads((run / 'run_metadata.json').read_text())
    identity = metadata['identity']
    mode = identity.get('parameters', {}).get('memory_mode', memory_probe.DEFAULT_MODE)
    return metadata, identity, mode


def stable_identity(identity, field):
    value = identity.get(field)
    if field == 'model' and isinstance(value, list):
        # Content identity only: resolved paths and mtimes change when files are moved or touched.
        return sorted((item.get('name'), item.get('bytes'), item.get('sha256')) for item in value)
    return value


def comparability(baseline_identity, probe_identity):
    problems = []
    for field in COMPARABLE_IDENTITY:
        if stable_identity(baseline_identity, field) != stable_identity(probe_identity, field):
            problems.append(field)
    for field in COMPARABLE_PARAMETERS:
        default = PARAMETER_DEFAULTS.get(field)
        if baseline_identity['parameters'].get(field, default) != probe_identity['parameters'].get(field, default):
            problems.append('parameters.' + field)
    return problems


def pair_rows(baseline_rows, probe_rows):
    baseline = {row['episode_key']: row for row in baseline_rows}
    missing = [row['episode_key'] for row in probe_rows if row['episode_key'] not in baseline]
    if missing:
        raise ValueError(f'{len(missing)} probe episodes are absent from the baseline run')
    pairs = []
    for probe in probe_rows:
        base = baseline[probe['episode_key']]
        exposed = base['steps'] > MEMORY_START_ACTION
        divergence = first_divergence(base['actions'], probe['actions'])
        prefix = MEMORY_START_ACTION if exposed else max(base['steps'], probe['steps'])
        sessions = (probe.get('memory_probe') or {}).get('sessions') or []
        pair = {'episode_key': probe['episode_key'], 'scene': scene_name(probe['episode_key']),
                'episode_id': str(probe['episode_id']), 'exposed': exposed,
                'category_baseline': outcome_category(base), 'category_probe': outcome_category(probe),
                'steps_baseline': base['steps'], 'steps_probe': probe['steps'],
                'limit_baseline': base['termination_reason'] == 'max_episode_steps',
                'limit_probe': probe['termination_reason'] == 'max_episode_steps',
                'first_divergence_action': divergence,
                'identical_actions': divergence is None,
                'prefix_mismatch': divergence is not None and divergence < prefix,
                'memory_sessions': len(sessions)}
        for name, field in (('success', 'success'), ('spl', 'spl'), ('oracle_success', 'oracle_success'),
                            ('distance', 'distance_to_goal')):
            pair[f'{name}_baseline'] = float(base['metrics'][field])
            pair[f'{name}_probe'] = float(probe['metrics'][field])
        # JanusVLN-style scoring: an episode that hits the action limit is scored at its final
        # position as if STOP had been forced there. The difference to Habitat scoring is the
        # share of episodes that reached the goal but did not stop.
        for side, row in (('baseline', base), ('probe', probe)):
            forced = row['metrics']['success'] or (pair[f'limit_{side}'] and row['metrics']['distance_to_goal'] < GOAL_RADIUS_M)
            pair[f'forced_stop_success_{side}'] = float(bool(forced))
        for name in ('elapsed_seconds', 'inference_seconds', 'inference_calls', 'peak_gpu_allocated_bytes'):
            pair[f'{name}_baseline'] = base.get(name)
            pair[f'{name}_probe'] = probe.get(name)
        pairs.append(pair)
    return pairs


def memory_statistics(probe_rows):
    records = [row.get('memory_probe') or {} for row in probe_rows]
    sessions = [s for record in records for s in record.get('sessions') or []]
    stats = {'episodes_with_record': sum(bool(r) for r in records), 'sessions': len(sessions),
             'sessions_per_episode_mean': mean(len(r.get('sessions') or []) for r in records)}
    anchors = [s['anchor_count'] for s in sessions if 'anchor_count' in s]
    if anchors:
        stats.update(oracle_anchor_count_mean=mean(anchors),
                     oracle_sessions_without_anchor=sum(a == 0 for a in anchors),
                     oracle_uniform_overlap_mean=mean(s.get('uniform_overlap', 0) for s in sessions))
    errors = [r['pose_restore_max_abs_error'] for r in records if 'pose_restore_max_abs_error' in r]
    if errors:
        stats.update(foreign_pose_restore_max_abs_error=max(errors),
                     foreign_render_seconds_mean=mean(r['render_seconds'] for r in records if 'render_seconds' in r),
                     foreign_distinct_donors=len({r.get('donor_key') for r in records}))
    return stats


def stop_endpoints(pairs, resamples, rng):
    """STOP-centric co-primary endpoints: how often the agent fails to stop, and how it does when it stops."""
    sides = {}
    for side in ('baseline', 'probe'):
        stoppers = [p for p in pairs if not p[f'limit_{side}']]
        sides[side] = {
            'limit_hits': sum(p[f'limit_{side}'] for p in pairs),
            'limit_hit_rate': mean(float(p[f'limit_{side}']) for p in pairs),
            'stoppers': len(stoppers),
            'sr_among_stoppers': mean(p[f'success_{side}'] for p in stoppers),
            'stop_after_entering_among_stoppers': sum(p[f'category_{side}'] == 'stop_after_entering' for p in stoppers),
            'median_steps': statistics.median([p[f'steps_{side}'] for p in pairs]) if pairs else None,
            'median_stop_step': statistics.median([p[f'steps_{side}'] for p in stoppers]) if stoppers else None,
            'median_final_distance_among_stoppers_m': (statistics.median([p[f'distance_{side}'] for p in stoppers])
                                                       if stoppers else None),
            'forced_stop_sr': mean(p[f'forced_stop_success_{side}'] for p in pairs),
            'reached_goal_without_stopping': sum(p[f'forced_stop_success_{side}'] > p[f'success_{side}'] for p in pairs),
        }
    return dict(sides, definitions={
        'limit_hit': 'termination_reason == max_episode_steps (never emitted STOP)',
        'forced_stop_sr': f'success, or limit hit with final distance < {GOAL_RADIUS_M} m (JanusVLN-style scoring)',
        'reached_goal_without_stopping': 'episodes counted as success only under forced-stop scoring'},
        forced_stop_sr_paired=paired_delta(pairs, 'forced_stop_success', resamples, rng),
        limit_hit_paired=paired_delta([dict(p, limit_hit_baseline=float(p['limit_baseline']),
                                            limit_hit_probe=float(p['limit_probe'])) for p in pairs],
                                      'limit_hit', resamples, rng))


def subset_summary(pairs, members, resamples, rng):
    rows = [p for p in pairs if (p['scene'], p['episode_id']) in members]
    if not rows:
        return {'episodes': 0}
    gained = sum(p['success_probe'] > p['success_baseline'] for p in rows)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in rows)
    return {'episodes': len(rows), 'requested': len(members),
            'success_baseline': mean(p['success_baseline'] for p in rows),
            'success_probe': mean(p['success_probe'] for p in rows),
            'success_delta': paired_delta(rows, 'success', resamples, rng),
            'success_flips': {'gained': gained, 'lost': lost, 'mcnemar_exact_p': mcnemar_exact(gained, lost)},
            'limit_hit_rate': {side: mean(float(p[f'limit_{side}']) for p in rows) for side in ('baseline', 'probe')},
            'identical_action_sequences': sum(p['identical_actions'] for p in rows)}


def memory_critical_members(failure_modes_path, flags=MEMORY_CRITICAL_FLAGS):
    """Baseline failures whose recorded behaviour flags suggest memory or route tracking mattered."""
    data = json.loads(Path(failure_modes_path).read_text())
    return {(row['scene_id'], str(row['episode_id'])) for row in data['failures']
            if any(flag in row.get('flags', []) for flag in flags)}


def summarize_probe(pairs, resamples, seed, subsets=None):
    rng = random.Random(seed)
    exposed = [p for p in pairs if p['exposed']]
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    gained_exposed = sum(p['success_probe'] > p['success_baseline'] for p in exposed)
    lost_exposed = sum(p['success_probe'] < p['success_baseline'] for p in exposed)
    divergence = [p['first_divergence_action'] - MEMORY_START_ACTION for p in exposed
                  if p['first_divergence_action'] is not None and not p['prefix_mismatch']]
    transitions = {a: {b: 0 for b in CATEGORIES} for a in CATEGORIES}
    for p in pairs:
        transitions[p['category_baseline']][p['category_probe']] += 1
    scenes = defaultdict(list)
    for p in pairs:
        scenes[p['scene']].append(p)
    metrics = {}
    for name in ('success', 'spl', 'oracle_success', 'distance'):
        metrics[name] = {'baseline': mean(p[f'{name}_baseline'] for p in pairs),
                         'probe': mean(p[f'{name}_probe'] for p in pairs),
                         'paired': paired_delta(pairs, name, resamples, rng),
                         'paired_scene_clusters': paired_delta(pairs, name, resamples, rng, by_scene=True)}
    resources = {}
    for name in ('elapsed_seconds', 'inference_seconds', 'inference_calls'):
        resources[name] = {side: mean(p[f'{name}_{side}'] for p in pairs if p[f'{name}_{side}'] is not None)
                           for side in ('baseline', 'probe')}
    resources['peak_gpu_allocated_bytes_max'] = {
        side: max((p[f'peak_gpu_allocated_bytes_{side}'] for p in pairs
                   if p[f'peak_gpu_allocated_bytes_{side}'] is not None), default=None)
        for side in ('baseline', 'probe')}
    return {
        'episodes': len(pairs), 'scenes': len(scenes),
        'metrics': metrics,
        'success_flips': {'gained': gained, 'lost': lost, 'mcnemar_exact_p': mcnemar_exact(gained, lost)},
        'memory_exposed': {
            'definition': f'baseline executed more than {MEMORY_START_ACTION} actions, so memory entered the model',
            'episodes': len(exposed),
            'success_baseline': mean(p['success_baseline'] for p in exposed),
            'success_probe': mean(p['success_probe'] for p in exposed),
            'success_delta': paired_delta(exposed, 'success', resamples, rng),
            'success_flips': {'gained': gained_exposed, 'lost': lost_exposed,
                              'mcnemar_exact_p': mcnemar_exact(gained_exposed, lost_exposed)},
            'identical_action_sequences': sum(p['identical_actions'] for p in exposed),
            'identical_fraction': mean(p['identical_actions'] for p in exposed),
            'first_divergence_after_memory': {
                'episodes': len(divergence),
                'median_actions': statistics.median(divergence) if divergence else None,
                'within_first_chunk_0_3': sum(d < 4 for d in divergence),
                'actions_4_31': sum(4 <= d < 32 for d in divergence),
                'actions_32_plus': sum(d >= 32 for d in divergence)},
        },
        'determinism_check': {
            'rule': f'actions before index {MEMORY_START_ACTION} cannot depend on memory and must match',
            'prefix_mismatches': sum(p['prefix_mismatch'] for p in pairs),
            'unexposed_episodes': len(pairs) - len(exposed),
            'unexposed_mismatches': sum(p['prefix_mismatch'] for p in pairs if not p['exposed'])},
        'category_counts': {
            'baseline': dict(Counter(p['category_baseline'] for p in pairs)),
            'probe': dict(Counter(p['category_probe'] for p in pairs))},
        'category_transitions': transitions,
        'per_scene': {scene: {'episodes': len(rows), 'sr_baseline': mean(p['success_baseline'] for p in rows),
                              'sr_probe': mean(p['success_probe'] for p in rows)}
                      for scene, rows in sorted(scenes.items())},
        'resources': resources,
        'stop_endpoints': stop_endpoints(pairs, resamples, rng),
        'subsets': {name: subset_summary(pairs, members, resamples, rng) for name, members in (subsets or {}).items()},
    }


def fmt(value, digits=4):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def interval(entry, scale=1.0, digits=2):
    if not entry:
        return 'n/a'
    low, high = entry['ci95']
    return f"{entry['delta'] * scale:+.{digits}f} [{low * scale:+.{digits}f}, {high * scale:+.{digits}f}]"


def markdown(report):
    lines = ['# G1 memory-probe paired comparison', '',
             f"Generated {report['generated_utc']} from recorded results; no policy was rerun.",
             f"Baseline run `{report['baseline']['run_id']}` (mode `uniform`, {report['baseline']['episodes']} episodes).",
             '', 'Diagnostic interventions only. `oracle` and `foreign` use the reference path of this or '
             'another episode and are never navigation methods.', '']
    for probe in report['probes']:
        s = probe['summary']
        m = s['metrics']
        lines += [f"## `{probe['mode']}` — run `{probe['run_id']}`", '',
                  f"{probe['description']}", '',
                  f"Paired episodes: {s['episodes']} in {s['scenes']} scenes. "
                  f"Protocol differences: {', '.join(probe['protocol_differences']) or 'none'}.", '',
                  '| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |',
                  '| --- | ---: | ---: | --- | --- |']
        for name, label, scale in (('success', 'SR (pp)', 100), ('spl', 'SPL (×100)', 100),
                                   ('oracle_success', 'Oracle SR (pp)', 100), ('distance', 'Final distance (m)', 1)):
            entry = m[name]
            base = entry['baseline'] * scale if entry['baseline'] is not None else None
            prob = entry['probe'] * scale if entry['probe'] is not None else None
            lines.append(f"| {label} | {fmt(base, 2)} | {fmt(prob, 2)} | {interval(entry['paired'], scale)} | "
                         f"{interval(entry['paired_scene_clusters'], scale)} |")
        flips, exposed = s['success_flips'], s['memory_exposed']
        det = s['determinism_check']
        div = exposed['first_divergence_after_memory']
        lines += ['', f"Success flips: +{flips['gained']} / −{flips['lost']} (exact McNemar p = {fmt(flips['mcnemar_exact_p'])}).",
                  '', f"**Memory-exposed episodes** ({exposed['episodes']}): SR {fmt(exposed['success_baseline'])} → "
                  f"{fmt(exposed['success_probe'])}, Δ {interval(exposed['success_delta'], 100)} pp, flips "
                  f"+{exposed['success_flips']['gained']} / −{exposed['success_flips']['lost']} "
                  f"(p = {fmt(exposed['success_flips']['mcnemar_exact_p'])}).",
                  f"Identical full action sequences despite the intervention: {exposed['identical_action_sequences']} "
                  f"({fmt(exposed['identical_fraction'])}). First divergence after memory entered: median "
                  f"{fmt(div['median_actions'])} actions; within the first 4-action chunk {div['within_first_chunk_0_3']}, "
                  f"actions 4–31 {div['actions_4_31']}, 32+ {div['actions_32_plus']}.",
                  '', f"**Determinism check**: {det['prefix_mismatches']} episodes differ before action "
                  f"{MEMORY_START_ACTION} (unexposed episodes differing: {det['unexposed_mismatches']} of "
                  f"{det['unexposed_episodes']}). Non-zero values bound replay noise and must be reported.", '',
                  '| Baseline \\ probe | ' + ' | '.join(CATEGORIES) + ' |',
                  '| --- | ' + ' | '.join('---:' for _ in CATEGORIES) + ' |']
        for a in CATEGORIES:
            lines.append(f'| {a} | ' + ' | '.join(str(s['category_transitions'][a][b]) for b in CATEGORIES) + ' |')
        st = s['stop_endpoints']
        lines += ['', '**STOP endpoints** (co-primary):',
                  '', '| | Baseline | Probe |', '| --- | ---: | ---: |']
        for label, key, digits in (('Limit hits (never stopped)', 'limit_hits', 0), ('Limit-hit rate', 'limit_hit_rate', 4),
                                   ('Episodes that stopped', 'stoppers', 0), ('SR among stoppers', 'sr_among_stoppers', 4),
                                   ('Stopped after entering, among stoppers', 'stop_after_entering_among_stoppers', 0),
                                   ('Median steps (all)', 'median_steps', 1), ('Median stop step (stoppers)', 'median_stop_step', 1),
                                   ('Median final distance among stoppers (m)', 'median_final_distance_among_stoppers_m', 3),
                                   ('Forced-stop SR (limit scored at final position)', 'forced_stop_sr', 4),
                                   ('Reached goal but never stopped', 'reached_goal_without_stopping', 0)):
            lines.append(f"| {label} | {fmt(st['baseline'][key], digits)} | {fmt(st['probe'][key], digits)} |")
        lines += ['', f"Paired Δ forced-stop SR {interval(st['forced_stop_sr_paired'], 100)} pp; "
                  f"paired Δ limit-hit rate {interval(st['limit_hit_paired'], 100)} pp. "
                  'Forced-stop scoring follows the JanusVLN evaluation protocol and is reported alongside, never instead of, Habitat scoring.']
        for name, sub in s.get('subsets', {}).items():
            if not sub.get('episodes'):
                lines += ['', f'Subset `{name}`: no paired episodes.']
                continue
            lines += ['', f"Subset `{name}` ({sub['episodes']} paired episodes): SR {fmt(sub['success_baseline'])} → "
                      f"{fmt(sub['success_probe'])}, Δ {interval(sub['success_delta'], 100)} pp, flips "
                      f"+{sub['success_flips']['gained']} / −{sub['success_flips']['lost']} (p = {fmt(sub['success_flips']['mcnemar_exact_p'])}); "
                      f"limit-hit rate {fmt(sub['limit_hit_rate']['baseline'])} → {fmt(sub['limit_hit_rate']['probe'])}."]
        r = s['resources']
        lines += ['', f"Mean wall seconds per episode {fmt(r['elapsed_seconds']['baseline'], 1)} → "
                  f"{fmt(r['elapsed_seconds']['probe'], 1)}; model calls {fmt(r['inference_calls']['baseline'], 1)} → "
                  f"{fmt(r['inference_calls']['probe'], 1)}.",
                  f"Memory record: {json.dumps(probe['memory_statistics'], sort_keys=True)}", '']
    return '\n'.join(lines) + '\n'


def public_view(report):
    view = json.loads(json.dumps(report))
    for probe in view['probes']:
        cases = [{k: pair[k] for k in ('scene', 'episode_id', 'exposed', 'category_baseline',
                                       'category_probe', 'first_divergence_action', 'steps_baseline',
                                       'steps_probe')} for pair in probe.pop('pairs')]
        probe['cases'] = cases[:PUBLIC_CASE_LIMIT]
        probe['case_sample'] = {'published': len(probe['cases']), 'available': len(cases),
                                'selection': 'deterministic manifest order; aggregates cover every paired episode'}
    view['scope'] = ('Complete aggregates plus a bounded compact case sample; instructions, trajectories '
                     'and runtime paths remain in private runtime storage.')
    return view


def analyze(baseline_dir, probe_dirs, resamples=2000, seed=20261010, allow_protocol_difference=False, subsets=None):
    baseline_dir = Path(baseline_dir)
    _, baseline_rows, baseline_history = read_verified_run(baseline_dir)
    baseline_metadata, baseline_identity, baseline_mode = run_identity(baseline_dir)
    if baseline_mode != memory_probe.DEFAULT_MODE:
        raise ValueError('The baseline run must use the upstream uniform memory rule')
    report = {'schema_version': SCHEMA_VERSION, 'generated_utc': datetime.now(timezone.utc).isoformat(),
              'memory_start_action': MEMORY_START_ACTION, 'resamples': resamples, 'seed': seed,
              'baseline': {'run_id': baseline_metadata['run_id'], 'episodes': len(baseline_rows),
                           'config_fingerprint': baseline_metadata['config_fingerprint'],
                           'technical_error_attempts': baseline_history['technical_error_attempts']},
              'probes': []}
    for index, probe_dir in enumerate(probe_dirs):
        probe_dir = Path(probe_dir)
        _, probe_rows, history = read_verified_run(probe_dir)
        metadata, identity, mode = run_identity(probe_dir)
        differences = comparability(baseline_identity, identity)
        if differences and not allow_protocol_difference:
            raise ValueError(f'{probe_dir.name} is not comparable with the baseline: {differences}')
        pairs = pair_rows(baseline_rows, probe_rows)
        spec = memory_probe.mode_spec(mode)
        report['probes'].append({
            'run_id': metadata['run_id'], 'mode': mode, 'description': spec['description'],
            'uses_reference_path': spec['uses_reference_path'],
            'config_fingerprint': metadata['config_fingerprint'],
            'technical_error_attempts': history['technical_error_attempts'],
            'protocol_differences': differences,
            'summary': summarize_probe(pairs, resamples, seed + index, subsets),
            'memory_statistics': memory_statistics(probe_rows),
            'pairs': pairs})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--probe-run', required=True, type=Path, action='append')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--public-output', type=Path, help='Sanitized JSON for doc/analysis/')
    parser.add_argument('--public-markdown', type=Path, help='Sanitized Markdown summary')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261010)
    parser.add_argument('--allow-protocol-difference', action='store_true')
    parser.add_argument('--memory-critical-subset', type=Path,
                        help='Public failure_modes JSON; selects baseline failures flagged '
                             + ', '.join(MEMORY_CRITICAL_FLAGS))
    args = parser.parse_args(argv)
    subsets = {}
    if args.memory_critical_subset:
        subsets['memory_critical_failures'] = memory_critical_members(args.memory_critical_subset)
    targets = [args.output_dir] + [p for p in (args.public_output, args.public_markdown) if p]
    if any(path.exists() for path in targets):
        parser.error('Refusing to overwrite an existing output; choose new paths')
    report = analyze(args.baseline_run, args.probe_run, args.resamples, args.seed, args.allow_protocol_difference, subsets)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    text = markdown(report)
    (args.output_dir / 'report.md').write_text(text)
    if args.public_output:
        args.public_output.parent.mkdir(parents=True, exist_ok=True)
        args.public_output.write_text(json.dumps(public_view(report), indent=2, allow_nan=False) + '\n')
    if args.public_markdown:
        args.public_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.public_markdown.write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

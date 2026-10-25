#!/usr/bin/env python3
"""Compare integrated runtime distances with grouped-query/annotation values.

Offline analysis only. Annotation min_dist is a comparison column, never used
as the integrated SPL denominator. Differences do not establish their cause.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def audit(annotation_path, episodes_path):
    with gzip.open(annotation_path, 'rt', encoding='utf-8') as stream:
        source = json.load(stream)
    scene = Path(annotation_path).name[:-8]
    by_id = {f"{scene}_{level}_{row['episode_id']}": row for level in ('instance', 'region', 'room', 'object')
             for row in source['episodes_by_' + level + '_level']}
    comparisons, errors, seen = [], [], set()
    for line in Path(episodes_path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = row['episode_id']
        if key in seen:
            raise ValueError('Duplicate result episode_id: ' + key)
        seen.add(key)
        if row['status'] != 'completed':
            errors.append({'episode_id': key, 'status': row['status']})
            continue
        original = by_id[key]
        values = [item['geodesic_distance'] for item in original.get('min_dist', [])
                  if item.get('geodesic_distance') is not None]
        annotated = min(values) if values else None
        metrics = row['metrics']
        measured = metrics['initial_geodesic_distance_m']
        grouped = metrics.get('initial_grouped_goal_distance_for_audit_m')
        comparisons.append({'episode_id': key, 'runtime_per_goal_m': measured,
                            'runtime_grouped_m': grouped, 'annotation_precomputed_m': annotated,
                            'per_goal_minus_grouped_m': measured-grouped if measured is not None and grouped is not None else None,
                            'per_goal_minus_annotation_m': measured-annotated if measured is not None and annotated is not None else None})
    return {'benchmark': False, 'scope': 'distance-method audit; no inference about model quality or discrepancy cause',
            'annotation_sha256': hashlib.sha256(Path(annotation_path).read_bytes()).hexdigest(),
            'episodes_sha256': hashlib.sha256(Path(episodes_path).read_bytes()).hexdigest(),
            'completed': len(comparisons), 'errors': errors, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotation', required=True)
    parser.add_argument('--episodes', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = audit(args.annotation, args.episodes)
    with Path(args.output).open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())

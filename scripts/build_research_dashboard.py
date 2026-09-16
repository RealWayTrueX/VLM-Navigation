#!/usr/bin/env python3
"""Build the offline bilingual HTML report from reviewed public JSON summaries.

No raw runtime data, scene assets, model files or network access are needed.
Use --check to verify that the committed page matches its template and inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    'failure': 'doc/analysis/failure_modes_2026-09-17.json',
    'baselines': 'doc/analysis/baselines_2026-09-17.json',
    'reviews': 'doc/analysis/case_reviews_2026-09-17.json',
}
INDICATORS = {
    'stationary_forward': (
        'Any near-stationary forward', '出现近乎原地前进',
        'At least one forward displacement below 0.025 m; collision is not directly measured.',
        '至少一次前进位移小于 0.025 米；未直接测量碰撞。'),
    'sustained_stationary_forward': (
        'At least 8 low-motion forward attempts', '连续至少 8 次低位移前进尝试',
        'Turns may occur between attempts. Contains all 82 step-limit failures and 17 STOP failures.',
        '尝试之间可夹杂转向；包含全部 82 个超时失败和 17 个 STOP 失败。'),
    'spatial_revisit': (
        'Return to an earlier location', '返回之前的位置',
        'Within 0.5 m after at least 20 actions and 2 m travel; corrective backtracking may qualify.',
        '间隔至少 20 步且走过 2 米后返回 0.5 米内；正确纠错回退也可能符合。'),
    'goal_entered_then_left': (
        'Entered and later left the goal radius', '进入后又离开成功半径',
        '138 of the 140 failed entries left; episodes 530 and 1604 stayed inside but never stopped.',
        '140 个进入后失败中有 138 个离开；530、1604 始终留在范围内却未停止。'),
    'late_distance_regression': (
        'Long continuation with distance regression', '最近点后长时间继续且距离恶化',
        'At least 50 actions after the earliest closest point, with final distance at least 2 m worse.',
        '首次最近点后至少继续 50 步，最终距离比最近点恶化至少 2 米。'),
    'repeated_turn': (
        'At least 24 consecutive same-direction turns', '连续至少 24 次同向转动',
        'Only failed episode 118; this rule does not identify all forms of looping.',
        '仅失败回合 118；该规则无法识别所有绕行。'),
    'long_action_queue': (
        'Generated queue longer than 4 actions', '生成队列超过 4 个动作',
        'No such queue in this run; shorter queues can still overshoot a good stopping position.',
        '本次未出现；较短队列仍可能越过合适停止位置。'),
    'invalid_output': (
        'Unparseable action output', '无法解析的动作输出',
        'Zero observed; these failures cannot be attributed to parser fallback on invalid output.',
        '观测为零；不能把本次失败归因于非法输出导致的解析回退。'),
}


def build():
    payload = {key: json.loads((ROOT / name).read_text()) for key, name in INPUTS.items()}
    failure = payload['failure']
    if failure['counts'] != {
        'total': 1839, 'success': 1035, 'failure': 804, 'failure_fraction': 0.437194,
        'failed_after_entering': 140, 'failed_never_entered': 664,
        'failed_stop': 722, 'failed_limit': 82,
    }:
        raise ValueError('This dated report must be reviewed before using a different result set')
    rows = failure['failures']
    if len(rows) != 804 or len({(r['scene_id'], r['episode_id']) for r in rows}) != 804:
        raise ValueError('Failure coverage is incomplete or duplicated')
    for group in failure['primary_categories']:
        if sum(r['category'] == group['id'] for r in rows) != group['count']:
            raise ValueError('Category counts differ from case rows')
    if len(payload['reviews']['cases']) != 8:
        raise ValueError('Expected eight reviewed video cases')
    for case in payload['reviews']['cases']:
        if len(case['distance_curve_m']) != case['steps'] + 1:
            raise ValueError('Case curve length differs from action count')
        path = (ROOT / 'doc/analysis' / case['video']).resolve()
        if not path.is_relative_to(ROOT / 'doc/demos'):
            raise ValueError('Video must refer to a reviewed demo')
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['video_sha256']:
            raise ValueError('Video differs from the reviewed case')
    indicator_rows = []
    source_indicators = {i['id']: i for i in failure['secondary_indicators']}
    for key, labels in INDICATORS.items():
        row = source_indicators[key]
        indicator_rows.append({'id': key, 'label': {'en': labels[0], 'zh': labels[1]},
                               'note': {'en': labels[2], 'zh': labels[3]},
                               'failed': row['failure']['count'], 'success': row['success']['count']})
    payload['project'] = {
        'scenes': [{'scene_id': s['scene_id'], 'completed': s['total'], 'sr': s['success'] / s['total']}
                   for s in failure['scenes']],
        'indicators': indicator_rows,
        'sensitivity_note': {
            'en': 'Low-motion thresholds 1 / 2.5 / 5 cm flag 132 / 150 / 164 failures. Streak thresholds 4 / 8 / 16 / 32 attempts flag 114 / 99 / 91 / 79 failures (20 / 8 / 8 / 4 successes). Revisit radii 0.25 / 0.5 / 1 m flag 112 / 146 / 192 failures. Classification depends on explicit thresholds; these are not causal counts.',
            'zh': '低位移阈值 1 / 2.5 / 5 厘米分别标记 132 / 150 / 164 个失败；连续尝试阈值 4 / 8 / 16 / 32 次分别标记 114 / 99 / 91 / 79 个失败（成功为 20 / 8 / 8 / 4）；返回半径 0.25 / 0.5 / 1 米分别标记 112 / 146 / 192 个失败。统计依赖明确阈值，不能视为因果数量。',
        },
        'input_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                         for name in INPUTS.values()},
    }
    embedded = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    embedded = embedded.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    embedded = embedded.replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    template = (ROOT / 'doc/dashboard/template.html').read_text()
    if template.count('__RESEARCH_DATA__') != 1:
        raise ValueError('Template must have exactly one data slot')
    output = template.replace('__RESEARCH_DATA__', embedded)
    if len(output.encode()) > 1024 * 1024:
        raise ValueError('Standalone report exceeds the publication size limit')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text = build()
    output = ROOT / 'doc/dashboard/index.html'
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit('Dashboard differs from reviewed inputs; rebuild it first')
    else:
        output.write_text(text)
    print(json.dumps({'file': 'doc/dashboard/index.html', 'bytes': len(text.encode()),
                      'mode': 'check' if args.check else 'build', 'passed': True}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Render a sanitized G1 memory-probe report as one bilingual HTML document."""

import argparse
from html import escape
import json
from pathlib import Path


CATEGORIES = (
    'success',
    'stop_after_entering',
    'limit_after_entering',
    'stop_never_entered_near',
    'stop_never_entered_far',
    'limit_never_entered',
)

TEXT = {
    'en': {
        'title': 'G1 Memory Probe',
        'subtitle': 'Frozen StreamVLN counterfactual memory diagnostic',
        'scope': 'Generated from recorded paired results. No policy, simulator, or navigation run was repeated.',
        'baseline': 'Baseline',
        'mode': 'Mode',
        'episodes': 'Paired episodes',
        'scenes': 'Scenes',
        'metric': 'Metric',
        'probe': 'Probe',
        'episode_ci': 'Episode bootstrap Δ 95% CI',
        'scene_ci': 'Scene-cluster Δ 95% CI',
        'exposed': 'Memory-exposed episodes',
        'sr': 'SR',
        'spl': 'SPL',
        'oracle_sr': 'Oracle SR',
        'distance': 'Final distance',
        'delta': 'Change',
        'flips': 'Success flips',
        'gained': 'gained',
        'lost': 'lost',
        'mcnemar': 'Exact McNemar p',
        'identical': 'Identical action sequences',
        'divergence': 'First divergence after memory',
        'median': 'Median',
        'determinism': 'Determinism control',
        'prefix_mismatches': 'Prefix mismatches before action 32',
        'unexposed_mismatches': 'Unexposed mismatches',
        'category_transitions': 'Outcome-category transitions',
        'baseline_rows': 'Baseline rows',
        'probe_rows': 'Probe rows',
        'per_scene': 'Per-scene success rate',
        'resources': 'Resources',
        'wall': 'Mean wall seconds per episode',
        'calls': 'Mean model calls per episode',
        'memory_record': 'Memory injection record',
        'decision': 'Pre-registered interpretation',
        'decision_basis': 'Decision basis',
        'diagnostic_warning': 'oracle and foreign use reference-path information and are diagnostic interventions, not navigation methods.',
        'rules': 'Equivalence uses the memory-exposed episode-bootstrap ΔSR 95% CI wholly inside ±2 percentage points. A positive oracle effect requires its ΔSR 95% CI to exclude zero above. Revised rules (2026-10-12): none removes the prompt format and is only an upper bound; the content effect is read from foreign and oracle; STOP endpoints (limit-hit rate, SR among stoppers, forced-stop SR) are co-primary.',
        'stop': 'STOP endpoints',
        'limit_hits': 'Limit hits (never stopped)',
        'sr_stoppers': 'SR among stoppers',
        'median_stop': 'Median stop step',
        'forced_sr': 'Forced-stop SR (limit scored at final position)',
        'reached_no_stop': 'Reached goal, never stopped',
        'subsets': 'Pre-registered subsets',
    },
    'zh-CN': {
        'title': 'G1 记忆探针',
        'subtitle': '冻结 StreamVLN 的反事实记忆诊断',
        'scope': '本报告由已记录的逐集配对结果生成；未重新运行策略、模拟器或导航实验。',
        'baseline': '基线',
        'mode': '模式',
        'episodes': '配对回合',
        'scenes': '场景',
        'metric': '指标',
        'probe': '干预',
        'episode_ci': '逐回合 bootstrap Δ 95% CI',
        'scene_ci': '按场景聚类 Δ 95% CI',
        'exposed': '记忆暴露回合',
        'sr': '成功率',
        'spl': 'SPL',
        'oracle_sr': 'Oracle 成功率',
        'distance': '最终距离',
        'delta': '变化',
        'flips': '成功翻转',
        'gained': '由失败变成功',
        'lost': '由成功变失败',
        'mcnemar': '精确 McNemar p',
        'identical': '动作序列完全相同',
        'divergence': '记忆进入后的首次动作分歧',
        'median': '中位数',
        'determinism': '确定性对照',
        'prefix_mismatches': '第 32 步前的前缀不一致',
        'unexposed_mismatches': '未暴露回合不一致',
        'category_transitions': '结果类别转移矩阵',
        'baseline_rows': '基线行',
        'probe_rows': '干预行',
        'per_scene': '分场景成功率',
        'resources': '资源',
        'wall': '每回合平均墙钟秒数',
        'calls': '每回合平均模型调用',
        'memory_record': '记忆注入记录',
        'decision': '按预注册规则判读',
        'decision_basis': '判读依据',
        'diagnostic_warning': 'oracle 与 foreign 使用参考路径信息，只能作为诊断干预，不能当作导航方法。',
        'rules': '等价判断使用记忆暴露回合的逐回合 bootstrap ΔSR 95% CI 完全落入 ±2 个百分点；oracle 明显提升要求其 ΔSR 95% CI 高于 0。修订规则（2026-10-12）：none 去掉了提示格式，只能作为上界；内容效应由 foreign 与 oracle 判读；STOP 指标（超时率、停止者内 SR、强制停止 SR）为共同主终点。',
        'stop': 'STOP 指标',
        'limit_hits': '跑满步数上限（从未 STOP）',
        'sr_stoppers': '发出 STOP 的回合内 SR',
        'median_stop': '停止步数中位数',
        'forced_sr': '强制停止记分 SR（到上限按终点记分）',
        'reached_no_stop': '到过目标但从未停止',
        'subsets': '预注册子集',
    },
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


def exposed_interval(summary, scale=100.0):
    return interval(summary['memory_exposed']['success_delta'], scale)


def classify(probes):
    by_mode = {probe['mode']: probe for probe in probes}
    bounds = (-2.0, 2.0)
    effects = {}
    for mode in ('none', 'foreign', 'oracle'):
        probe = by_mode.get(mode)
        if not probe:
            continue
        entry = probe['summary']['memory_exposed']['success_delta']
        if not entry:
            continue
        low = entry['ci95'][0] * 100
        high = entry['ci95'][1] * 100
        effects[mode] = {
            'estimate': entry['delta'] * 100,
            'low': low,
            'high': high,
            'equivalent': low >= bounds[0] and high <= bounds[1],
            'meaningful_negative': high < bounds[0],
            'meaningful_positive': low > bounds[1],
            'positive_excludes_zero': low > 0,
        }
    for mode in ('current', 'black', 'shuffle', 'reverse', 'recent'):
        probe = by_mode.get(mode)
        entry = probe['summary']['memory_exposed']['success_delta'] if probe else None
        if entry:
            low, high = entry['ci95'][0] * 100, entry['ci95'][1] * 100
            effects[mode] = {'estimate': entry['delta'] * 100, 'low': low, 'high': high,
                             'equivalent': low >= bounds[0] and high <= bounds[1],
                             'meaningful_negative': high < bounds[0], 'meaningful_positive': low > bounds[1],
                             'positive_excludes_zero': low > 0}
    none_effect = effects.get('none')
    foreign_effect = effects.get('foreign')
    oracle_effect = effects.get('oracle')
    nulls = [effects[m] for m in ('current', 'black') if m in effects]
    none_probe = by_mode.get('none')
    stop_collapse = False
    if none_probe and none_probe['summary'].get('stop_endpoints'):
        st = none_probe['summary']['stop_endpoints']
        stop_collapse = st['probe']['limit_hit_rate'] > 5 * max(st['baseline']['limit_hit_rate'], 0.01)
    if oracle_effect and oracle_effect['positive_excludes_zero']:
        key = 'oracle_improves'
    elif foreign_effect and foreign_effect['equivalent'] and nulls and all(n['equivalent'] for n in nulls):
        key = 'memory_content_unused'
    elif none_effect and foreign_effect and none_effect['equivalent'] and foreign_effect['equivalent']:
        key = 'memory_content_unused'
    elif foreign_effect and foreign_effect['meaningful_negative'] and oracle_effect and oracle_effect['equivalent']:
        key = 'content_used_no_reselection_gain'
    elif none_effect and foreign_effect and none_effect['meaningful_negative'] and foreign_effect['equivalent']:
        key = 'phase_cue_dependence' if stop_collapse else 'token_format_dependence'
    elif none_effect and none_effect['meaningful_negative'] and stop_collapse and not foreign_effect:
        key = 'none_stop_collapse_pending'
    else:
        key = 'mixed_or_inconclusive'
    labels = {
        'memory_content_unused': (
            'The frozen policy appears not to use memory-frame content; prioritize external verification or retrieval (G3/G4).',
            '冻结策略基本不使用记忆帧内容；优先转向外部核验或检索（G3/G4）。',
        ),
        'oracle_improves': (
            'Oracle frame selection improves success and bounds the possible benefit of improved selection; G2 is worth testing.',
            'oracle 选帧提高成功率，并给出改进选帧收益的上限；值得开展 G2。',
        ),
        'content_used_no_reselection_gain': (
            'The policy uses memory content, but oracle re-selection does not improve success; prioritize G3/G4 over G2.',
            '策略使用了记忆内容，但 oracle 选帧没有提高成功率；优先做 G3/G4，而非 G2。',
        ),
        'token_format_dependence': (
            'Removing memory hurts while foreign memory remains equivalent, suggesting dependence on token presence or format rather than content.',
            '删除记忆明显有害、foreign 记忆却与基线等价，提示模型依赖 token 的存在或格式，而非具体内容。',
        ),
        'phase_cue_dependence': (
            'Removing memory mainly stops the agent from ever emitting STOP (limit-hit rate explodes) while foreign memory is equivalent: the memory block acts as an episode-phase cue that gates STOP, not as content. Prioritize external STOP verification (G3) and treat memory re-selection (G2) as bounded by the oracle effect.',
            '删除记忆主要导致智能体不再发出 STOP（超时率暴涨），而 foreign 记忆与基线等价：记忆块起的是"回合阶段线索"作用并门控 STOP，而非提供内容。优先做外部 STOP 核验（G3），记忆重选（G2）的收益以 oracle 效应为上限。',
        ),
        'none_stop_collapse_pending': (
            'Removing memory collapses the STOP decision (most episodes hit the action limit). none removes the prompt format and is only an upper bound; the content effect must wait for the full foreign and oracle runs.',
            '删除记忆导致 STOP 决策坍塌（多数回合跑满步数上限）。none 去掉了提示格式，只能作为上界；内容效应要等全量 foreign 与 oracle 完成后判读。',
        ),
        'mixed_or_inconclusive': (
            'The pre-registered patterns do not yield a single strong conclusion; inspect the confidence intervals, replay mismatches, and case transitions.',
            '预注册模式不足以得到单一强结论；需结合置信区间、复跑不一致与案例转移共同判读。',
        ),
    }
    return key, labels[key], effects


def metric_rows(probe, lang):
    labels = TEXT[lang]
    summary = probe['summary']
    metrics = summary['metrics']
    rows = []
    for name, label, scale, digits in (
        ('success', labels['sr'], 100, 2),
        ('spl', labels['spl'], 100, 2),
        ('oracle_success', labels['oracle_sr'], 100, 2),
        ('distance', labels['distance'], 1, 3),
    ):
        entry = metrics[name]
        baseline = entry['baseline'] * scale if entry['baseline'] is not None else None
        probe_value = entry['probe'] * scale if entry['probe'] is not None else None
        rows.append(
            '<tr>'
            f'<th>{escape(label)}</th>'
            f'<td>{escape(fmt(baseline, digits))}</td>'
            f'<td>{escape(fmt(probe_value, digits))}</td>'
            f'<td>{escape(interval(entry["paired"], scale, 2))}</td>'
            f'<td>{escape(interval(entry["paired_scene_clusters"], scale, 2))}</td>'
            '</tr>'
        )
    return ''.join(rows)


def render_probe(probe, lang):
    labels = TEXT[lang]
    summary = probe['summary']
    exposed = summary['memory_exposed']
    flips = summary['success_flips']
    exposed_flips = exposed['success_flips']
    divergence = exposed['first_divergence_after_memory']
    determinism = summary['determinism_check']
    resources = summary['resources']
    transitions = summary['category_transitions']
    per_scene = summary['per_scene']
    transition_head = ''.join(f'<th>{escape(category)}</th>' for category in CATEGORIES)
    transition_rows = ''.join(
        f'<tr><th>{escape(category)}</th>' +
        ''.join(f'<td>{transitions[category][target]}</td>' for target in CATEGORIES) +
        '</tr>'
        for category in CATEGORIES
    )
    scene_rows = ''.join(
        '<tr>'
        f'<th>{escape(scene)}</th>'
        f'<td>{values["episodes"]}</td>'
        f'<td>{values["sr_baseline"] * 100:.2f}%</td>'
        f'<td>{values["sr_probe"] * 100:.2f}%</td>'
        f'<td>{(values["sr_probe"] - values["sr_baseline"]) * 100:+.2f} pp</td>'
        '</tr>'
        for scene, values in per_scene.items()
    )
    memory_json = escape(json.dumps(probe['memory_statistics'], sort_keys=True, ensure_ascii=False))
    stop_block = ''
    st = summary.get('stop_endpoints')
    if st:
        b, pr = st['baseline'], st['probe']
        stop_block = (
            f'<h4>{escape(labels["stop"])}</h4><table><thead><tr><th></th><th>{escape(labels["baseline"])}</th>'
            f'<th>{escape(labels["probe"])}</th></tr></thead><tbody>'
            f'<tr><th>{escape(labels["limit_hits"])}</th><td>{b["limit_hits"]} ({b["limit_hit_rate"] * 100:.2f}%)</td><td>{pr["limit_hits"]} ({pr["limit_hit_rate"] * 100:.2f}%)</td></tr>'
            f'<tr><th>{escape(labels["sr_stoppers"])}</th><td>{fmt(b["sr_among_stoppers"])}</td><td>{fmt(pr["sr_among_stoppers"])}</td></tr>'
            f'<tr><th>{escape(labels["median_stop"])}</th><td>{fmt(b["median_stop_step"], 1)}</td><td>{fmt(pr["median_stop_step"], 1)}</td></tr>'
            f'<tr><th>{escape(labels["forced_sr"])}</th><td>{fmt(b["forced_stop_sr"])}</td><td>{fmt(pr["forced_stop_sr"])}</td></tr>'
            f'<tr><th>{escape(labels["reached_no_stop"])}</th><td>{b["reached_goal_without_stopping"]}</td><td>{pr["reached_goal_without_stopping"]}</td></tr>'
            f'</tbody></table><p class="small">Δ forced-stop SR {escape(interval(st["forced_stop_sr_paired"], 100))} pp · Δ limit-hit {escape(interval(st["limit_hit_paired"], 100))} pp</p>'
        )
    subset_block = ''
    for name, sub in (summary.get('subsets') or {}).items():
        if sub.get('episodes'):
            subset_block += (f'<p class="small"><strong>{escape(labels["subsets"])} · {escape(name)}</strong> ({sub["episodes"]}): '
                             f'SR {sub["success_baseline"] * 100:.2f}% → {sub["success_probe"] * 100:.2f}% · '
                             f'{escape(interval(sub["success_delta"], 100))} pp · +{sub["success_flips"]["gained"]} / −{sub["success_flips"]["lost"]}</p>')
    return f"""
<article class="probe">
  <h3><code>{escape(probe['mode'])}</code> · {escape(probe['run_id'])}</h3>
  <p>{escape(probe['description'])}</p>
  <p class="warning">{escape(labels['diagnostic_warning'])}</p>
  <table>
    <thead><tr><th>{escape(labels['metric'])}</th><th>{escape(labels['baseline'])}</th><th>{escape(labels['probe'])}</th><th>{escape(labels['episode_ci'])}</th><th>{escape(labels['scene_ci'])}</th></tr></thead>
    <tbody>{metric_rows(probe, lang)}</tbody>
  </table>
  <div class="cards">
    <div><strong>{escape(labels['exposed'])}</strong><br>{exposed['episodes']} · SR {exposed['success_baseline'] * 100:.2f}% → {exposed['success_probe'] * 100:.2f}% · {escape(exposed_interval(summary))} pp</div>
    <div><strong>{escape(labels['flips'])}</strong><br>+{flips['gained']} / −{flips['lost']} · {escape(labels['mcnemar'])} {fmt(flips['mcnemar_exact_p'])}</div>
    <div><strong>{escape(labels['identical'])}</strong><br>{exposed['identical_action_sequences']} / {exposed['episodes']} ({fmt(exposed['identical_fraction'])})</div>
    <div><strong>{escape(labels['divergence'])}</strong><br>{escape(labels['median'])} {fmt(divergence['median_actions'])} · 0–3: {divergence['within_first_chunk_0_3']} · 4–31: {divergence['actions_4_31']} · 32+: {divergence['actions_32_plus']}</div>
  </div>
  <p><strong>{escape(labels['determinism'])}:</strong> {escape(labels['prefix_mismatches'])} = {determinism['prefix_mismatches']}; {escape(labels['unexposed_mismatches'])} = {determinism['unexposed_mismatches']} / {determinism['unexposed_episodes']}</p>
  {stop_block}
  {subset_block}
  <details><summary>{escape(labels['category_transitions'])}</summary>
    <table><thead><tr><th>{escape(labels['baseline_rows'])} \\ {escape(labels['probe_rows'])}</th>{transition_head}</tr></thead><tbody>{transition_rows}</tbody></table>
  </details>
  <details><summary>{escape(labels['per_scene'])}</summary>
    <table><thead><tr><th>{escape(labels['scenes'])}</th><th>{escape(labels['episodes'])}</th><th>{escape(labels['baseline'])}</th><th>{escape(labels['probe'])}</th><th>{escape(labels['delta'])}</th></tr></thead><tbody>{scene_rows}</tbody></table>
  </details>
  <p><strong>{escape(labels['resources'])}:</strong> {escape(labels['wall'])} {fmt(resources['elapsed_seconds']['baseline'], 1)} → {fmt(resources['elapsed_seconds']['probe'], 1)}; {escape(labels['calls'])} {fmt(resources['inference_calls']['baseline'], 1)} → {fmt(resources['inference_calls']['probe'], 1)}</p>
  <details><summary>{escape(labels['memory_record'])}</summary><pre>{memory_json}</pre></details>
</article>
"""


def render_language(report, lang, decision):
    labels = TEXT[lang]
    key, decision_labels, effects = decision
    decision_text = decision_labels[0 if lang == 'en' else 1]
    effect_text = ', '.join(
        f"{mode}: {effect['estimate']:+.2f} pp [{effect['low']:+.2f}, {effect['high']:+.2f}]"
        for mode, effect in effects.items()
    ) or 'n/a'
    probes = ''.join(render_probe(probe, lang) for probe in report['probes'])
    return f"""
<section lang="{lang}">
  <header>
    <p class="eyebrow">{escape(labels['subtitle'])}</p>
    <h2>{escape(labels['title'])}</h2>
    <p>{escape(labels['scope'])}</p>
    <p class="meta">{escape(labels['baseline'])}: <code>{escape(report['baseline']['run_id'])}</code> · {report['baseline']['episodes']} {escape(labels['episodes'])} · {escape(labels['scenes'])}: {report['probes'][0]['summary']['scenes'] if report['probes'] else 'n/a'}</p>
  </header>
  <aside class="decision decision-{escape(key)}">
    <h3>{escape(labels['decision'])}</h3>
    <p>{escape(decision_text)}</p>
    <p class="small"><strong>{escape(labels['decision_basis'])}:</strong> {escape(effect_text)}</p>
    <p class="small">{escape(labels['rules'])}</p>
  </aside>
  {probes}
</section>
"""


def render(report):
    decision = classify(report['probes'])
    rendered = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>G1 Memory Probe / G1 记忆探针</title>
  <style>
    :root {{ color-scheme: light; --ink:#162033; --muted:#5f6b7a; --line:#d9e0e8; --paper:#fff; --soft:#f4f7fa; --blue:#1f5eff; --green:#087f5b; --amber:#9a6700; --red:#b42318; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:#eef2f6; color:var(--ink); font:15px/1.55 system-ui,-apple-system,"Segoe UI","Noto Sans SC",sans-serif; }}
    main {{ width:min(1180px,calc(100% - 28px)); margin:28px auto; background:var(--paper); border:1px solid var(--line); border-radius:18px; overflow:hidden; box-shadow:0 12px 32px #1b2b4516; }}
    section {{ padding:32px; }}
    section + section {{ border-top:8px solid var(--soft); }}
    h1,h2,h3 {{ line-height:1.2; margin:0 0 12px; }}
    h1 {{ font-size:clamp(28px,5vw,52px); padding:42px 32px 26px; background:linear-gradient(135deg,#132848,#1f5eff); color:white; }}
    h2 {{ font-size:30px; }}
    h3 {{ font-size:21px; margin-top:28px; }}
    .eyebrow {{ color:var(--blue); font-weight:750; letter-spacing:.06em; text-transform:uppercase; }}
    .meta,.small {{ color:var(--muted); }}
    .warning {{ padding:10px 13px; border-left:4px solid var(--amber); background:#fff8e6; }}
    .decision {{ margin:22px 0; padding:18px; border:1px solid var(--line); border-radius:12px; background:var(--soft); }}
    .decision-memory_content_unused {{ border-left:6px solid var(--blue); }}
    .decision-oracle_improves {{ border-left:6px solid var(--green); }}
    .decision-mixed_or_inconclusive {{ border-left:6px solid var(--amber); }}
    .probe {{ margin:28px 0; padding:22px; border:1px solid var(--line); border-radius:14px; }}
    table {{ width:100%; border-collapse:collapse; margin:14px 0; font-variant-numeric:tabular-nums; }}
    th,td {{ padding:9px 10px; border:1px solid var(--line); text-align:right; vertical-align:top; }}
    th:first-child,td:first-child {{ text-align:left; }}
    thead th {{ background:#eaf0ff; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:18px 0; }}
    .cards div {{ padding:14px; border-radius:10px; background:var(--soft); }}
    details {{ margin:12px 0; border:1px solid var(--line); border-radius:10px; padding:10px 12px; }}
    summary {{ cursor:pointer; font-weight:700; }}
    pre {{ white-space:pre-wrap; overflow-wrap:anywhere; background:#101827; color:#e9f1ff; padding:14px; border-radius:8px; }}
    code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }}
    @media (max-width:760px) {{ section {{ padding:20px; }} .probe {{ padding:14px; }} table {{ display:block; overflow-x:auto; }} }}
  </style>
</head>
<body>
<main>
  <h1>G1 Memory Probe<br><span lang="zh-CN">G1 记忆探针</span></h1>
  {render_language(report, 'en', decision)}
  {render_language(report, 'zh-CN', decision)}
</main>
</body>
</html>
"""
    return '\n'.join(line.rstrip() for line in rendered.splitlines()) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path, help='Sanitized JSON from analyze_memory_probe.py')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Refusing to overwrite an existing output')
    report = json.loads(args.report.read_text())
    if report.get('schema_version') != 1:
        parser.error('Unsupported report schema')
    if not report.get('probes'):
        parser.error('The report contains no probe runs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report), encoding='utf-8')
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

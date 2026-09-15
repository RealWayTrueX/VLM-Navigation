"""Sequential, bounded, unscored navigation runs using the shared interfaces."""
import copy
from dataclasses import asdict
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict
from .contracts import Action, Episode, Observation, Task, Transition
from .datasets.json_dataset import validate_episodes
from .registry import component_classpath, create_component


SEED_PROTOCOL = 'SHA256 of compact UTF-8 JSON [base_seed, episode_id]; first 4 bytes, big-endian'
ASSET_PROVENANCE_SCOPE = ('Adapter-reported on-disk assets, not runtime-memory attestation; '
                          'component_assets is the setup snapshot; each episode records backend_assets after reset')


def stable_episode_seed(base_seed: int, episode: Episode) -> int:
    """Stable under dataset relocation; episode IDs are unique within a run."""
    identity = json.dumps([base_seed, episode.episode_id],
                          ensure_ascii=False, separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(identity.encode('utf-8')).digest()[:4], 'big')


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Nonfinite numbers cannot be written as valid run results')
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError('Result dictionary keys must be strings')
        return {key: _json_value(item) for key, item in value.items()}
    # Optional adapters can return array scalars without importing NumPy here.
    if callable(getattr(value, 'tolist', None)):
        return _json_value(value.tolist())
    if callable(getattr(value, 'item', None)):
        return _json_value(value.item())
    raise TypeError('Result is not JSON compatible: ' + type(value).__name__)


def _component_source(component):
    cls = type(component)
    result = {'module': cls.__module__, 'class': cls.__qualname__, 'source_sha256': None}
    try:
        path = Path(inspect.getfile(cls)).resolve()
        if path.is_file():
            result.update(source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except (OSError, TypeError):
        result['source_sha256'] = None
    return result


def _dataset_provenance(dataset, episodes):
    """Record loaded content separately from the configuration fingerprint."""
    payload = json.dumps(_json_value([asdict(episode) for episode in episodes]),
                         sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    result = {'episode_content_sha256': hashlib.sha256(payload.encode('utf-8')).hexdigest(),
              'episode_content_scope': 'all Episode fields in dataset order, including reference and metadata'}
    path = getattr(dataset, 'path', None)
    if isinstance(path, (str, Path)) and Path(path).is_file():
        path = Path(path).resolve()
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        result.update(source_file=str(path), source_file_sha256=digest.hexdigest(),
                      source_file_bytes=path.stat().st_size)
    return result


def _sensor_summary(observation):
    result = {}
    for key, value in observation.sensors.items():
        if value is None or isinstance(value, (str, bool, int, float)):
            result[key] = _json_value(value)
        elif isinstance(value, (list, tuple)) and len(value) <= 16 and all(
                item is None or isinstance(item, (str, bool, int, float)) for item in value):
            result[key] = _json_value(value)
        else:
            detail = {'type': type(value).__name__}
            if hasattr(value, 'shape'):
                detail['shape'] = list(value.shape)
            if hasattr(value, 'dtype'):
                detail['dtype'] = str(value.dtype)
            if callable(getattr(value, 'tobytes', None)):
                detail['sha256'] = hashlib.sha256(value.tobytes()).hexdigest()
            elif isinstance(value, (list, tuple, dict)):
                detail['length'] = len(value)
            result[key] = detail
    return result


def _write_json(path, value):
    payload = json.dumps(_json_value(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(payload, encoding='utf-8')
    temporary.replace(path)


def _append(stream, value):
    payload = json.dumps(_json_value(value), ensure_ascii=False, allow_nan=False) + '\n'
    offset = stream.tell()
    try:
        stream.write(payload)
        stream.flush()
    except KeyboardInterrupt:
        # Keep earlier JSONL records readable if Ctrl+C interrupts this write.
        stream.seek(offset)
        stream.truncate()
        stream.flush()
        raise


def _observation(value, expected_step):
    if not isinstance(value, Observation) or not isinstance(value.sensors, dict):
        raise TypeError('Backend must return an Observation with a sensors dictionary')
    if type(value.step) is not int or value.step < 0:
        raise ValueError('Observation.step must be a nonnegative integer')
    if value.step != expected_step:
        raise ValueError('Expected Observation.step {}, got {}'.format(expected_step, value.step))
    if any(not isinstance(key, str) for key in value.sensors):
        raise TypeError('Observation sensor names must be strings')
    return value


def _end_episode(backend, reason):
    hook = getattr(backend, 'end_episode', None)
    if hook is not None:
        if not callable(hook):
            raise TypeError('Optional Backend.end_episode must be callable')
        hook(reason)


def _interrupted_record(stream, offset, row, records):
    """Keep a fully written record; replace only an absent/incomplete last row."""
    stream.flush()
    with Path(stream.name).open('r', encoding='utf-8') as saved:
        saved.seek(offset)
        tail = saved.read()
    try:
        written = json.loads(tail) if tail.endswith('\n') else None
    except (ValueError, TypeError):
        written = None
    if not isinstance(written, dict) or written.get('episode_id') != row['episode_id']:
        stream.seek(offset)
        stream.truncate()
        row['status'] = 'interrupted'
        row.setdefault('interruption_phase', 'recording')
        _append(stream, row)
        written = row
    os.fsync(stream.fileno())
    if not records or records[-1]['episode_id'] != written['episode_id']:
        records.append(written)


def _optional_diagnostics(component, name):
    result = getattr(component, name, {})
    result = result() if callable(result) else result
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise TypeError('Optional ' + name + ' must be a dictionary')
    return _json_value(result)


def _asset_provenance(component):
    return _optional_diagnostics(component, 'asset_provenance') or {'status': 'not_reported'}


def validate_config(config: Dict[str, Any], load_dataset: bool = True) -> Dict[str, Any]:
    """Check configuration/dataset without importing backend or policy modules."""
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a JSON object')
    for kind in ('dataset', 'backend', 'policy'):
        if kind not in config:
            raise ValueError('Missing configuration section: ' + kind)
        component_classpath(kind, config[kind])
    settings = config.get('run', {})
    if not isinstance(settings, dict):
        raise ValueError('run must be an object')
    if type(settings.get('max_steps', 48)) is not int or settings.get('max_steps', 48) <= 0:
        raise ValueError('run.max_steps must be a positive integer')
    if type(settings.get('seed', 20260915)) is not int:
        raise ValueError('run.seed must be an integer')
    if type(settings.get('fail_fast', False)) is not bool:
        raise ValueError('run.fail_fast must be a boolean')
    result = {'valid': True, 'benchmark': False,
              'validation_scope': 'config and dataset; backend/model runtime is not initialized'}
    if load_dataset:
        dataset = create_component('dataset', config['dataset'])
        episodes = validate_episodes(list(dataset.load()))
        result['episodes'] = len(episodes)
        result['scene_count'] = len({episode.scene_id for episode in episodes})
    return result


def run_config(config: Dict[str, Any], output_dir) -> Dict[str, Any]:
    """Run every episode in dataset order, with a fresh stable seed at reset.

    The output directory must not exist, even if empty. This runner does not
    resume legacy benchmarks or publish official benchmark scores.
    """
    validate_config(config, load_dataset=False)
    output = Path(output_dir)
    settings = dict(config.get('run', {}))
    max_steps = settings.get('max_steps', 48)
    base_seed = settings.get('seed', 20260915)
    label = settings.get('label', output.name)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                               allow_nan=False).encode('utf-8')).hexdigest()
    _json_value(config)  # Reject non-JSON programmatic configs before creating output.
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / 'config.json', config)
    started = time.perf_counter()
    backend = policy = None
    episodes = []
    records = []
    lifecycle_errors = []
    interruptions = []
    active_row = None
    phase = 'setup'
    synthetic = None
    component_sources = {}
    component_assets = {}
    data_provenance = {}
    with (output / 'episodes.jsonl').open('w', encoding='utf-8') as results, \
         (output / 'events.jsonl').open('w', encoding='utf-8') as events:
        try:
            dataset = create_component('dataset', config['dataset'])
            component_sources['dataset'] = _component_source(dataset)
            component_assets['dataset'] = _asset_provenance(dataset)
            episodes = validate_episodes(list(dataset.load()))
            data_provenance = _dataset_provenance(dataset, episodes)
            backend = create_component('backend', config['backend'])
            component_sources['backend'] = _component_source(backend)
            component_assets['backend'] = _asset_provenance(backend)
            synthetic = getattr(backend, 'synthetic', None)
            policy = create_component('policy', config['policy'])
            component_sources['policy'] = _component_source(policy)
            component_assets['policy'] = _asset_provenance(policy)
            _write_json(output / 'provenance.json', {'config_fingerprint': signature,
                        'component_sources': component_sources,
                        'component_assets': component_assets, 'asset_provenance_scope': ASSET_PROVENANCE_SCOPE,
                        'data_provenance': data_provenance, 'seed_protocol': SEED_PROTOCOL,
                        'config_fingerprint_scope': 'configuration only; dataset/source identities recorded separately',
                        'benchmark': False})
            for index, episode in enumerate(episodes):
                seed = stable_episode_seed(base_seed, episode)
                row = {'episode_id': episode.episode_id, 'scene_id': episode.scene_id,
                       'instruction': episode.instruction, 'episode_index': index,
                       'seed': seed, 'benchmark': False, 'synthetic': synthetic,
                       'actions': [], 'steps': 0, 'terminated': False, 'truncated': False,
                       'config_fingerprint': signature, 'metrics': {}}
                phase = 'backend_reset'
                requested_action = None
                episode_started = time.perf_counter()
                end_notified = False
                record_offset = results.tell()
                active_row = row
                try:
                    # The backend receives the full episode; the policy never does.
                    observation = _observation(backend.reset(copy.deepcopy(episode), seed), 0)
                    phase = 'backend_asset_provenance'
                    row['backend_assets'] = _asset_provenance(backend)
                    phase = 'policy_reset'
                    policy.reset(Task(episode.episode_id, episode.instruction), seed)
                    _append(events, {'episode_id': episode.episode_id, 'event': 'reset',
                            'seed': seed, 'observation_step': observation.step,
                            'sensor_names': sorted(observation.sensors),
                            'sensor_summary': _sensor_summary(observation), 'benchmark': False})
                    for action_index in range(max_steps):
                        requested_action = None
                        phase = 'policy_act'
                        requested_action = Action(policy.act(copy.deepcopy(observation)))
                        diagnostics = _optional_diagnostics(policy, 'last_diagnostics')
                        phase = 'backend_step'
                        transition = backend.step(requested_action)
                        if not isinstance(transition, Transition):
                            raise TypeError('Backend.step() must return Transition')
                        observation = _observation(transition.observation, action_index + 1)
                        if type(transition.terminated) is not bool or type(transition.truncated) is not bool:
                            raise TypeError('Transition termination flags must be booleans')
                        row['actions'].append(requested_action.value)
                        row['steps'] += 1
                        row['terminated'] = transition.terminated or requested_action == Action.STOP
                        row['truncated'] = transition.truncated
                        if requested_action == Action.STOP:
                            reason = 'stop'
                        elif transition.terminated:
                            reason = 'backend_terminated'
                        elif transition.truncated:
                            reason = 'backend_truncated'
                        elif row['steps'] == max_steps:
                            row['truncated'] = True
                            reason = 'max_steps'
                        else:
                            reason = None
                        _append(events, {'episode_id': episode.episode_id, 'event': 'action',
                            'step': row['steps'], 'action': requested_action.value,
                            'observation_step': observation.step,
                            'sensor_names': sorted(observation.sensors),
                            'sensor_summary': _sensor_summary(observation),
                            'terminated': row['terminated'], 'truncated': row['truncated'],
                            'policy_diagnostics': diagnostics, 'backend_info': transition.info,
                            'benchmark': False})
                        if row['terminated'] or row['truncated']:
                            row['termination_reason'] = reason
                            break
                    phase = 'end_episode'
                    end_notified = True
                    _end_episode(backend, row['termination_reason'])
                    phase = 'metrics'
                    metrics = backend.metrics()
                    if not isinstance(metrics, dict):
                        raise TypeError('Backend.metrics() must return a dictionary')
                    row['metrics'] = _json_value(metrics)
                    row['policy_stats'] = _optional_diagnostics(policy, 'stats')
                    row['status'] = 'completed'
                except KeyboardInterrupt as exc:
                    row.update(status='interrupted', interruption_phase=phase,
                               requested_action=requested_action.value if requested_action else None)
                    interruptions.append({'status': 'interrupted', 'phase': phase,
                                          'episode_id': episode.episode_id,
                                          'error_type': type(exc).__name__})
                except Exception as exc:
                    row.update(status='technical_error', error_type=type(exc).__name__,
                               error_message=str(exc), error_phase=phase,
                               requested_action=requested_action.value if requested_action else None)
                finally:
                    if not end_notified:
                        end_notified = True
                        try:
                            _end_episode(backend, row.get('status', 'interrupted'))
                        except KeyboardInterrupt as exc:
                            interruptions.append({'status': 'interrupted', 'phase': 'end_episode',
                                                  'episode_id': episode.episode_id,
                                                  'error_type': type(exc).__name__})
                        except Exception as exc:
                            error = {'status': 'technical_error', 'phase': 'end_episode',
                                     'episode_id': episode.episode_id,
                                     'error_type': type(exc).__name__, 'error_message': str(exc)}
                            lifecycle_errors.append(error)
                            row.setdefault('cleanup_errors', []).append(error)
                row['elapsed_seconds'] = time.perf_counter() - episode_started
                phase = 'recording'
                _append(results, row)
                os.fsync(results.fileno())
                records.append(row)
                active_row = None
                if interruptions:
                    break
                if row['status'] == 'technical_error' and settings.get('fail_fast', False):
                    break
        except KeyboardInterrupt as exc:
            interruptions.append({'status': 'interrupted', 'phase': phase,
                                  'error_type': type(exc).__name__})
            if active_row is not None:
                active_row['elapsed_seconds'] = time.perf_counter() - episode_started
                if not end_notified:
                    end_notified = True
                    try:
                        _end_episode(backend, 'interrupted')
                    except (Exception, KeyboardInterrupt) as cleanup_exc:
                        error = {'status': 'interrupted' if isinstance(cleanup_exc, KeyboardInterrupt) else 'technical_error',
                                 'phase': 'end_episode', 'episode_id': active_row['episode_id'],
                                 'error_type': type(cleanup_exc).__name__, 'error_message': str(cleanup_exc)}
                        (interruptions if isinstance(cleanup_exc, KeyboardInterrupt) else lifecycle_errors).append(error)
                        active_row.setdefault('cleanup_errors', []).append(error)
                _interrupted_record(results, record_offset, active_row, records)
        except Exception as exc:
            lifecycle_errors.append({'status': 'technical_error', 'phase': 'setup_or_recording',
                                     'error_type': type(exc).__name__, 'error_message': str(exc)})
            _append(events, dict(lifecycle_errors[-1], benchmark=False))
        finally:
            for name, component in (('policy', policy), ('backend', backend)):
                if component is not None:
                    try:
                        component.close()
                    except KeyboardInterrupt as exc:
                        interruptions.append({'status': 'interrupted', 'phase': name + '_close',
                                              'error_type': type(exc).__name__})
                    except Exception as exc:
                        error = {'status': 'technical_error', 'phase': name + '_close',
                                 'error_type': type(exc).__name__, 'error_message': str(exc)}
                        lifecycle_errors.append(error)
                        _append(events, dict(error, benchmark=False))
    completed = [row for row in records if row['status'] == 'completed']
    failures = sum(row['status'] == 'technical_error' for row in records)
    interrupted = sum(row['status'] == 'interrupted' for row in records)
    summary = {'label': label, 'benchmark': False, 'synthetic': synthetic,
               'scope': 'generic navigation diagnostic; not an official R2R benchmark',
               'status': 'interrupted' if interruptions else 'technical_error' if failures or lifecycle_errors else 'completed',
               'expected': len(episodes), 'attempted': len(records),
               'completed': len(completed), 'technical_error': failures,
               'interrupted': interrupted, 'interruptions': interruptions,
               'missing': len(episodes) - len(records), 'lifecycle_errors': lifecycle_errors,
               'coverage': len(completed) / len(episodes) if episodes else 0.0,
               'elapsed_seconds': time.perf_counter() - started,
               'config_fingerprint': signature, 'component_sources': component_sources,
               'component_assets': component_assets, 'asset_provenance_scope': ASSET_PROVENANCE_SCOPE,
               'data_provenance': data_provenance, 'seed_protocol': SEED_PROTOCOL,
               'config_fingerprint_scope': 'configuration only; dataset/source identities recorded separately',
               'output_dir': str(output.resolve())}
    # Backend metrics remain per episode. No generic SR/SPL aggregation is
    # presented as an official benchmark or inferred for unscored adapters.
    _write_json(output / 'summary.json', summary)
    return summary

"""CPU-only transport fixture. It does not emulate Habitat or benchmark quality."""
import base64
import json
import os
from pathlib import Path
import sys
import time

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a91UAAAAASUVORK5CYII=')
options = None
episode_index = step = 0
reason = None
path_length = 0.0
for line in sys.stdin:
    request = json.loads(line)
    operation = request['operation']
    result = {}
    if operation == 'configure':
        options = request['options']
    elif operation == 'reset':
        behavior = os.environ.get('LANGMAP_FIXTURE_BEHAVIOR')
        if behavior == 'exit':
            sys.exit(7)
        if behavior == 'timeout':
            time.sleep(5)
        episode_index += 1
        step, reason, path_length = 0, None, 0.0
        result['asset_provenance'] = {'status': 'fixture', 'evaluation_marker': 'private-answer'}
    elif operation == 'step':
        step += 1
        action = request['action']
        path_length += 0.25 if action == 'forward' else 0.0
        terminated = action == 'stop'
        truncated = not terminated and step >= options['max_steps']
        reason = 'stop' if terminated else 'max_episode_steps' if truncated else None
        result.update(terminated=terminated, truncated=truncated,
                      info={'position': [0, 0, path_length], 'evaluation_marker': 'private-answer'})
    elif operation == 'end_episode':
        reason = request['reason']
    elif operation == 'metrics':
        result = {'steps': step, 'path_length_m': path_length, 'termination_reason': reason,
                  'scope': 'synthetic transport fixture'}
    if operation in ('reset', 'step'):
        frame = Path(options['observations_dir']) / ('frame-{}-{}.png'.format(episode_index, step))
        frame.write_bytes(PNG)
        sensors = {'rgb_path': str(frame)}
        if os.environ.get('LANGMAP_FIXTURE_BEHAVIOR') == 'leak':
            sensors['goal_position'] = [1, 2, 3]
        result['observation'] = {'step': step, 'sensors': sensors}
    print(json.dumps({'id': request['id'], 'ok': True, 'result': result}), flush=True)
    if operation == 'close':
        break

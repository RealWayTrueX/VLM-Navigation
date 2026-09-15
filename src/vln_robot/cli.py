"""Command line entry point for dependency-light navigation smoke runs."""
import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from .datasets.json_dataset import expand_environment
from .registry import list_components
from .runner import run_config, validate_config


def load_config(path):
    """Expand ${ENV_VAR}; resolve options' file paths against the config folder.

    File option names are path, paths, *_path, *_paths, *_dir, and *_root.
    URI values and module:Class identifiers remain untouched.
    """
    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding='utf-8'))
    def walk(item, key='', inside_options=False):
        if isinstance(item, dict):
            return {name: walk(child, name, inside_options or name == 'options') for name, child in item.items()}
        if isinstance(item, list):
            return [walk(child, key, inside_options) for child in item]
        if not isinstance(item, str):
            return item
        result = expand_environment(item)
        file_key = key in ('path', 'paths') or key.endswith(('_path', '_paths', '_dir', '_root'))
        if inside_options and file_key and result and not urlparse(result).scheme:
            target = Path(result).expanduser()
            return str((path.parent / target).resolve() if not target.is_absolute() else target.resolve())
        return result
    return walk(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='vln-robot', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list-components', help='List built-ins without loading optional dependencies')
    validate = sub.add_parser('validate', help='Validate config and dataset; no model/simulator initialization')
    validate.add_argument('--config', required=True)
    run = sub.add_parser('run', help='Run a bounded navigation diagnostic')
    run.add_argument('--config', required=True)
    run.add_argument('--output-dir', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'list-components':
            result = list_components()
        else:
            config = load_config(args.config)
            result = validate_config(config) if args.command == 'validate' else run_config(config, args.output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if isinstance(result, dict) and result.get('status') == 'interrupted':
            return 130
        return 1 if isinstance(result, dict) and result.get('status') == 'technical_error' else 0
    except KeyboardInterrupt:
        print('Interrupted', file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, ImportError, AttributeError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

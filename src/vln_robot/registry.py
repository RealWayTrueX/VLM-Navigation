"""Lazy built-ins and module:Class extension points."""
import importlib
from typing import Any, Dict, Mapping

COMPONENTS = {
    'backend': {'grid': 'vln_robot.backends.grid:GridBackend',
                'habitat': 'vln_robot.backends.habitat:HabitatBackend',
                'langmap_habitat': 'vln_robot.backends.langmap_habitat:LangMapHabitatBackend'},
    'policy': {'scripted': 'vln_robot.policies.scripted:ScriptedPolicy',
               'streamvln': 'vln_robot.policies.streamvln:StreamVLNPolicy'},
    'dataset': {'json': 'vln_robot.datasets.json_dataset:JsonDataset',
                'r2r': 'vln_robot.datasets.r2r:R2RDataset',
                'langmap': 'vln_robot.datasets.langmap:LangMapDataset'},
}


def list_components() -> Dict[str, Dict[str, str]]:
    """List identifiers without importing any selected component."""
    return {kind: dict(entries) for kind, entries in COMPONENTS.items()}


def component_classpath(kind: str, spec: Mapping[str, Any]) -> str:
    if kind not in COMPONENTS:
        raise ValueError('Unknown component category: ' + kind)
    if not isinstance(spec, dict):
        raise ValueError(kind + ' must be a component object')
    if ('type' in spec) == ('classpath' in spec):
        raise ValueError(kind + ' requires exactly one of type or classpath')
    if not isinstance(spec.get('options', {}), dict):
        raise ValueError(kind + '.options must be an object')
    if 'classpath' in spec:
        path = spec['classpath']
    else:
        name = spec['type']
        if not isinstance(name, str) or name not in COMPONENTS[kind]:
            raise ValueError('Unknown ' + kind + ' type: ' + str(name))
        path = COMPONENTS[kind][name]
    if not isinstance(path, str) or path.count(':') != 1:
        raise ValueError('Component classpath must have the form module:Class')
    module, symbol = path.split(':')
    if not module or not symbol or any(not part.isidentifier() for part in (module + '.' + symbol).split('.')):
        raise ValueError('Invalid module:Class component classpath: ' + path)
    return path


def create_component(kind: str, spec: Mapping[str, Any]) -> Any:
    module_name, symbol = component_classpath(kind, spec).split(':')
    target = importlib.import_module(module_name)
    for part in symbol.split('.'):
        target = getattr(target, part)
    if not isinstance(target, type):
        raise TypeError('Component classpath must resolve to a class')
    return target(**dict(spec.get('options', {})))

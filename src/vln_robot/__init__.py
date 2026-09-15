"""Dataset and simulator independent navigation interfaces.

The package root imports only the Python standard library. Optional model and
simulator dependencies are loaded only when their components are selected.
"""
from .contracts import Action, Backend, Dataset, Episode, Observation, Policy, Task, Transition

__all__ = ['Action', 'Backend', 'Dataset', 'Episode', 'Observation', 'Policy', 'Task', 'Transition']
__version__ = '0.1.0'

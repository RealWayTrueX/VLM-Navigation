"""Diagnostics only: integrations/streamvln/slurm/diagnose.sbatch puts this directory on PYTHONPATH.

SIGUSR1 appends every thread's Python stack to $VLN_DIAG_DIR/pystacks_<pid>.log. The file
is created at startup, so the sampler only signals processes that have the handler.
"""
import faulthandler
import os
import signal

_directory = os.environ.get('VLN_DIAG_DIR')
if _directory:
    _stream = open(os.path.join(_directory, f'pystacks_{os.getpid()}.log'), 'a')
    faulthandler.register(signal.SIGUSR1, file=_stream, all_threads=True)

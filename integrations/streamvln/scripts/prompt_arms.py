#!/usr/bin/env python3
"""Prompt-text arms for the frozen StreamVLN evaluator (ADR 0002): exact text and call schedule.

A text arm adds fixed text to chosen model.generate calls of an episode and changes
nothing else. Calls are counted from 1 per episode and are not reset at the 32-step
sessions; call 1 is the full prompt at step 0. Text arms are reported separately from
the memory-mode ladder. Standard library only.
"""
DEFAULT_ARM = 'none'
PROTOCOL = 'streamvln-prompt-arm-v1'

ARMS = {
    'none': {
        'calls': (),
        'text': None,
        'description': 'Upstream prompt, no injected text.',
    },
    # ReInsVLN (arXiv 2610.26545) describes the reminder only as reviewing the available
    # history against the original instruction and then restating it, fired at the 2nd
    # and 13th decision calls; its wording and insertion point are not published, so this
    # wording is the project's approximation (HPC-M4 record).
    'reins_reminder_v1': {
        'calls': (2, 13),
        'text': ('Review your historical observations against the original instruction before '
                 'choosing the next actions. The instruction is: {instruction}'),
        'description': 'Approximate ReInsVLN reminder-only replication at decision calls 2 and 13.',
    },
}


def arm_spec(name):
    spec = ARMS[name]
    return {'arm': name, 'protocol': PROTOCOL, 'calls': list(spec['calls']), 'text': spec['text'],
            'description': spec['description']}


def injected_text(name, call_index, instruction):
    """Text added to decision call ``call_index`` (1-based), or None for an unchanged call."""
    spec = ARMS[name]
    if call_index not in spec['calls']:
        return None
    return spec['text'].replace('{instruction}', instruction)

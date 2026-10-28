#!/usr/bin/env python3
"""Prompts, reply parsing and the decision rule of the stop verifier (SV record).

The judge (frozen Qwen2.5-VL-7B-Instruct) answers in JSON. Parsing tolerates code
fences and text around the JSON object but is strict about the states: anything
missing or unparsable counts as unknown, never as supported. The decision rule is the
pre-registered one: any contradicted condition or arrival rejects, all conditions and
arrival supported accepts, and anything else is unresolved (more evidence, or the
unresolved policy). Standard library only.
"""
import hashlib
import json
import re

PROMPT_VERSION = 'sv-prompts-v1'
STATES = ('supported', 'contradicted', 'unknown')
MAX_CONDITIONS = 4
FALLBACK_CONDITION = 'The robot is at the final place that the instruction describes.'

CHECKLIST_PROMPT = (
    'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
    'List the conditions that must hold at the place where the robot should stop: the room or area '
    'it should be in, the objects it should be next to, and its spatial relations to them. Leave out '
    'steps that only describe the way there. Give at most 4 short conditions, each of which can be '
    'checked from pictures taken at the stopping place.\n'
    'Answer with JSON only, in the form {{"conditions": ["...", "..."]}}.')

VERIFY_PROMPT = (
    'A robot is following this navigation instruction inside a building and now proposes to stop:\n'
    '"{instruction}"\n\n'
    'Conditions for the correct stopping place:\n{conditions}\n\n'
    '{images}\n'
    'For each condition, decide from the pictures whether it is "supported", "contradicted" or '
    '"unknown". Use "unknown" when the relevant object or area is not visible, and "contradicted" only '
    'when the pictures show that the condition does not hold. Then decide whether the current view '
    'shows that the robot has arrived at the stopping place ("arrival"), with the same three answers.\n'
    'Answer with JSON only, in the form {{"conditions": [{{"id": 1, "state": "supported"}}], '
    '"arrival": "supported"}}.')

ARRIVAL_ONLY_PROMPT = (
    'A robot is following this navigation instruction inside a building and now proposes to stop:\n'
    '"{instruction}"\n\n{images}\n'
    'Has the robot arrived at the place where the instruction says to stop? Answer "supported" if the '
    'pictures show it has, "contradicted" if they show it has not, and "unknown" if they do not show '
    'enough.\nAnswer with JSON only, in the form {{"arrival": "supported"}}.')


def prompt_sha256():
    text = '\n'.join([PROMPT_VERSION, CHECKLIST_PROMPT, VERIFY_PROMPT, ARRIVAL_ONLY_PROMPT, FALLBACK_CONDITION])
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def image_legend(evidence_steps_back):
    """Text naming the pictures: the current view first, then earlier views by steps back."""
    lines = ['Picture 1 is the current view.']
    for index, back in enumerate(evidence_steps_back, start=2):
        lines.append(f'Picture {index} is an earlier view from the same trip, taken {back} steps before now.')
    return ' '.join(lines)


def checklist_prompt(instruction):
    return CHECKLIST_PROMPT.format(instruction=instruction.strip())


def verify_prompt(instruction, conditions, evidence_steps_back):
    listed = '\n'.join(f'{index}. {condition}' for index, condition in enumerate(conditions, start=1))
    return VERIFY_PROMPT.format(instruction=instruction.strip(), conditions=listed,
                                images=image_legend(evidence_steps_back))


def arrival_only_prompt(instruction, evidence_steps_back):
    return ARRIVAL_ONLY_PROMPT.format(instruction=instruction.strip(), images=image_legend(evidence_steps_back))


def extract_json(text):
    """The first JSON object in a reply, ignoring code fences and surrounding text; None if absent."""
    text = re.sub(r'```(?:json)?', '', text or '')
    start = text.find('{')
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == '{':
                depth += 1
            elif text[end] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:end + 1])
                    except ValueError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find('{', start + 1)
    return None


def parse_checklist(text):
    """Conditions from the checklist reply; the fallback condition if none can be read."""
    reply = extract_json(text) or {}
    items = reply.get('conditions')
    conditions = [item.strip() for item in items if isinstance(item, str) and item.strip()] \
        if isinstance(items, list) else []
    return (conditions[:MAX_CONDITIONS] or [FALLBACK_CONDITION]), bool(conditions)


def _state(value):
    value = value.strip().lower() if isinstance(value, str) else ''
    return value if value in STATES else 'unknown'


def parse_verdict(text, condition_count):
    """Per-condition states and arrival from a verification reply; unreadable parts are unknown."""
    reply = extract_json(text)
    states = ['unknown'] * condition_count
    if reply is None:
        return {'states': states, 'arrival': 'unknown', 'parsed': False}
    items = reply.get('conditions')
    if isinstance(items, list):
        for position, item in enumerate(items):
            if isinstance(item, dict):
                index = item.get('id', position + 1)
                state = item.get('state')
            else:
                index, state = position + 1, item
            if isinstance(index, int) and 1 <= index <= condition_count:
                states[index - 1] = _state(state)
    return {'states': states, 'arrival': _state(reply.get('arrival')), 'parsed': True}


def decide(states, arrival):
    """'accept', 'reject' or 'unresolved' under the pre-registered rule."""
    if arrival == 'contradicted' or 'contradicted' in states:
        return 'reject'
    if arrival == 'supported' and all(state == 'supported' for state in states):
        return 'accept'
    return 'unresolved'

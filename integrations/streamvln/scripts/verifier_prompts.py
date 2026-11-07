#!/usr/bin/env python3
"""Prompts, reply parsing and the decision rule of the stop verifier (SV record).

The judge (frozen Qwen2.5-VL-7B-Instruct) answers in JSON. Parsing tolerates code
fences and text around the JSON object but is strict about the states: anything
missing or unparsable counts as unknown, never as supported. The decision rule is the
pre-registered one: any contradicted condition or arrival rejects, all conditions and
arrival supported accepts, and anything else is unresolved (more evidence, or the
unresolved policy). Prompt versions differ only in the checklist prompt; earlier
versions stay here so that their checklists can be reproduced. The look-back prompt (SV2
record) has its own version and hash, so the stop verifier's hash is unchanged.
Standard library only.
"""
import hashlib
import json
import re

PROMPT_VERSION = 'sv-prompts-v6'
STATES = ('supported', 'contradicted', 'unknown')
MAX_CONDITIONS = 4
FALLBACK_CONDITION = 'The robot is at the final place that the instruction describes.'
LOOKBACK_PROMPT_VERSION = 'lb-prompts-v1'
VIEW_LETTERS = 'ABCD'

CHECKLIST_PROMPTS = {
    # GPU smoke test only: the judge padded every list to four conditions, with landmarks of the
    # route and details the instruction does not state (SV record, 2026-10-28).
    'sv-prompts-v1': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'List the conditions that must hold at the place where the robot should stop: the room or area '
        'it should be in, the objects it should be next to, and its spatial relations to them. Leave out '
        'steps that only describe the way there. Give at most 4 short conditions, each of which can be '
        'checked from pictures taken at the stopping place.\n'
        'Answer with JSON only, in the form {{"conditions": ["...", "..."]}}.'),
    'sv-prompts-v2': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'Where must the robot be when it stops? List only what the instruction says about the stopping '
        'place: the room or area it ends in, and the object, door or stairs it stops at, next to, in front '
        'of or facing. Leave out landmarks that the robot only passes or turns at on the way, add no detail '
        'that the instruction does not state, and do not use compass directions. Use as few conditions as '
        'the instruction needs, at most 4; one or two are often enough. Each condition must be checkable '
        'from pictures taken at the stopping place.\n\n'
        'Examples:\n'
        'Instruction: "Walk past the piano, go up the stairs and stop in the doorway of the bathroom."\n'
        '{{"conditions": ["The robot is in the doorway of a bathroom."]}}\n'
        'Instruction: "Leave the bedroom, turn left down the hall and wait by the white sofa in the living '
        'room."\n'
        '{{"conditions": ["The robot is in a living room.", "The robot is next to a white sofa."]}}\n'
        'Instruction: "Go through the kitchen, climb the stairs and stop at the top facing the front door."\n'
        '{{"conditions": ["The robot is at the top of the stairs.", "The robot is facing the front door."]}}\n\n'
        'Answer with JSON only, in the form {{"conditions": ["...", "..."]}}.'),
    # v2, compared on the development instructions only (no navigation): 116 of 121 lists had exactly two
    # conditions, the second often invented (a direction to face, "in a room"); the stairs example's
    # "facing the front door" was copied into other stairs instructions. v3 has the judge copy the
    # stopping part of the instruction first and rewrite only that part.
    'sv-prompts-v3': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'First copy, word for word, the part of the instruction that says where the robot should end up or '
        'stop ("stop_text"). Then rewrite only that part as the conditions that must hold at the stopping '
        'place ("conditions"): one condition for each room, area, object, door or stairs that this part '
        'names, with its relation to the robot (in, at, next to, in front of, facing) only as the part '
        'states it. Do not add anything the copied part does not say, such as a direction the robot faces '
        'or a room it does not name, and do not use compass directions. Most instructions give one or two '
        'conditions; never more than 4.\n\n'
        'Examples from other buildings:\n'
        'Instruction: "Go down the hall past the piano and wait next to the bathroom sink."\n'
        '{{"stop_text": "wait next to the bathroom sink", "conditions": ["The robot is next to a bathroom '
        'sink."]}}\n'
        'Instruction: "Turn left at the bed, leave the bedroom and stop in the doorway of the office."\n'
        '{{"stop_text": "stop in the doorway of the office", "conditions": ["The robot is in the doorway of '
        'an office."]}}\n'
        'Instruction: "Walk through the kitchen into the dining room and wait by the table."\n'
        '{{"stop_text": "into the dining room and wait by the table", "conditions": ["The robot is in a '
        'dining room.", "The robot is next to a table."]}}\n\n'
        'Answer with JSON only, in the form {{"stop_text": "...", "conditions": ["..."]}}.'),
    # v3, compared on the development instructions only (CPU preview, no navigation): two lists were empty
    # because the copied part was a bare "stop" or "Wait here" whose place came just before it, and 11
    # conditions were generic ("waiting", only "in a room"). v4 copies the place before a bare stop, asks
    # for where the robot is rather than what it does, and replaces the dining-room example.
    'sv-prompts-v4': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'First copy, word for word, the part of the instruction that says where the robot should end up '
        '("stop_text"); this is usually the last place the instruction names. If that part only says to stop '
        'or wait (such as "stop" or "wait there"), copy it together with the words just before it that name '
        'the place. Then rewrite only the copied part as the conditions that must hold at the stopping place '
        '("conditions"): one condition for each room, area, object, door or stairs that it names, with its '
        'relation to the robot (in, at, next to, in front of, facing) only as the part states it. A condition '
        'says where the robot is, never what it does, so never write that it is waiting, stopping or moving. '
        'Never write only that the robot is in a room: say which room, or what the part says is in it. Do '
        'not add anything the copied part does not say, such as a direction the robot faces or a room it '
        'does not name, and do not use compass directions. Most instructions give one or two conditions; '
        'never more than 4.\n\n'
        'Examples from other buildings:\n'
        'Instruction: "Go down the hall past the piano and wait next to the bathroom sink."\n'
        '{{"stop_text": "wait next to the bathroom sink", "conditions": ["The robot is next to a bathroom '
        'sink."]}}\n'
        'Instruction: "Turn left at the bed, leave the bedroom and stop in the doorway of the office."\n'
        '{{"stop_text": "stop in the doorway of the office", "conditions": ["The robot is in the doorway of '
        'an office."]}}\n'
        'Instruction: "Walk through the kitchen, follow the hallway into the room with the bookshelves and go '
        'to the tall clock. Wait there."\n'
        '{{"stop_text": "into the room with the bookshelves and go to the tall clock. Wait there", '
        '"conditions": ["The robot is in a room with bookshelves.", "The robot is next to a tall clock."]}}\n\n'
        'Answer with JSON only, in the form {{"stop_text": "...", "conditions": ["..."]}}.'),
    # v4, compared on the development instructions only (CPU preview, no navigation): "in a room" was gone,
    # but asking for the stopping part still made the judge copy the stop or wait verb, so "The robot is
    # waiting" stayed and a bare "Wait here." again gave an empty list. v5 asks for the words that name
    # the place only, never the words for stopping or waiting.
    'sv-prompts-v5': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'First copy, word for word, the words of the instruction that name the place where the robot should '
        'end up ("place"). This is usually the last place the instruction names; if the instruction ends with '
        'a bare "stop" or "wait here", it is the place named just before. Copy only the words for the place, '
        'not the words for stopping or waiting. Then rewrite the copied words as the conditions that must hold '
        'at that place ("conditions"): one condition for each room, area, object, door or stairs they name, '
        'with its relation to the robot (in, at, next to, in front of, facing) only as they state it. A '
        'condition says where the robot is, never what it does. Never write only that the robot is in a room: '
        'say which room, or what the words say is in it. Do not add anything the copied words do not say, '
        'such as a direction the robot faces or a room they do not name, and do not use compass directions. '
        'Most instructions give one or two conditions; never more than 4.\n\n'
        'Examples from other buildings:\n'
        'Instruction: "Go down the hall past the piano and wait next to the bathroom sink."\n'
        '{{"place": "next to the bathroom sink", "conditions": ["The robot is next to a bathroom sink."]}}\n'
        'Instruction: "Turn left at the bed, leave the bedroom and go to the doorway of the office. Stop there."\n'
        '{{"place": "the doorway of the office", "conditions": ["The robot is in the doorway of an office."]}}\n'
        'Instruction: "Walk through the kitchen, follow the hallway into the room with the bookshelves and go '
        'to the tall clock and wait."\n'
        '{{"place": "into the room with the bookshelves and go to the tall clock", "conditions": ["The robot '
        'is in a room with bookshelves.", "The robot is next to a tall clock."]}}\n\n'
        'Answer with JSON only, in the form {{"place": "...", "conditions": ["..."]}}.'),
    # v5, compared on the development instructions only (CPU preview, no navigation): every reply parsed and
    # "waiting" was gone, but "on your left" became a condition of its own ("The robot is on the left
    # side.") and the place was often tidied rather than copied. v6 keeps left and right with the thing
    # they describe and asks for an exact copy.
    'sv-prompts-v6': (
        'A robot follows this navigation instruction inside a building:\n"{instruction}"\n\n'
        'First copy the words of the instruction that name the place where the robot should end up ("place"), '
        'exactly as they are written, including any spelling mistakes: a run of consecutive words from the '
        'instruction, with nothing added or changed. This is usually the last place the instruction names; if '
        'the instruction ends with a bare "stop" or "wait here", it is the place named just before. Copy only '
        'the words for the place, not the words for stopping or waiting. Then rewrite the copied words as the '
        'conditions that must hold at that place ("conditions"): one condition for each room, area, object, '
        'door or stairs they name, with its relation to the robot (in, at, next to, in front of, facing) only '
        'as they state it. A condition says where the robot is, never what it does. Keep a word such as "left" '
        'or "right" with the thing it describes, never as a condition of its own. Never write only that the '
        'robot is in a room: say which room, or what the words say is in it. Do not add anything the copied '
        'words do not say, such as a direction the robot faces or a room they do not name, and do not use '
        'compass directions. Most instructions give one or two conditions; never more than 4.\n\n'
        'Examples from other buildings:\n'
        'Instruction: "Go down the hall past the piano and wait next to the bathroom sink."\n'
        '{{"place": "next to the bathroom sink", "conditions": ["The robot is next to a bathroom sink."]}}\n'
        'Instruction: "Turn left at the bed, leave the bedroom and go to the doorway of the office on the right. '
        'Stop there."\n'
        '{{"place": "the doorway of the office on the right", "conditions": ["The robot is in the doorway of '
        'the office on the right."]}}\n'
        'Instruction: "Walk through the kitchen, follow the hallway into the room with the bookshelves and go '
        'to the tall clock and wait."\n'
        '{{"place": "into the room with the bookshelves and go to the tall clock", "conditions": ["The robot '
        'is in a room with bookshelves.", "The robot is next to a tall clock."]}}\n\n'
        'Answer with JSON only, in the form {{"place": "...", "conditions": ["..."]}}.'),
}
CHECKLIST_PROMPT = CHECKLIST_PROMPTS[PROMPT_VERSION]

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


LOOKBACK_PROMPT = (
    'A robot followed this navigation instruction inside a building:\n"{instruction}"\n\n'
    'The {count} pictures are views from places along the robot\'s route: {legend}. '
    'Which view best matches the place where the instruction tells the robot to stop? '
    'Answer with JSON only, in the form {{"view": "<letter>"}}.')


def prompt_sha256():
    text = '\n'.join([PROMPT_VERSION, CHECKLIST_PROMPT, VERIFY_PROMPT, ARRIVAL_ONLY_PROMPT, FALLBACK_CONDITION])
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def lookback_prompt_sha256():
    text = '\n'.join([LOOKBACK_PROMPT_VERSION, LOOKBACK_PROMPT, VIEW_LETTERS])
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def image_legend(evidence_steps_back):
    """Text naming the pictures: the current view first, then earlier views by steps back."""
    lines = ['Picture 1 is the current view.']
    for index, back in enumerate(evidence_steps_back, start=2):
        lines.append(f'Picture {index} is an earlier view from the same trip, taken {back} steps before now.')
    return ' '.join(lines)


def checklist_prompt(instruction, version=PROMPT_VERSION):
    return CHECKLIST_PROMPTS[version].format(instruction=instruction.strip())


def verify_prompt(instruction, conditions, evidence_steps_back):
    listed = '\n'.join(f'{index}. {condition}' for index, condition in enumerate(conditions, start=1))
    return VERIFY_PROMPT.format(instruction=instruction.strip(), conditions=listed,
                                images=image_legend(evidence_steps_back))


def arrival_only_prompt(instruction, evidence_steps_back):
    return ARRIVAL_ONLY_PROMPT.format(instruction=instruction.strip(), images=image_legend(evidence_steps_back))


def lookback_prompt(instruction, count):
    """Look-back question over `count` views, named by letter in the order they are shown."""
    if not 2 <= count <= len(VIEW_LETTERS):
        raise ValueError(f'look-back needs 2 to {len(VIEW_LETTERS)} views, got {count}')
    legend = ', '.join(f'picture {index} is view {letter}'
                       for index, letter in enumerate(VIEW_LETTERS[:count], start=1))
    return LOOKBACK_PROMPT.format(instruction=instruction.strip(), count=count, legend=legend)


def parse_view(text, count):
    """Index of the view named in a look-back reply, or None if no single valid letter is given."""
    reply = extract_json(text)
    value = reply.get('view') if reply else None
    if not isinstance(value, str):
        return None
    letter = value.strip().upper().removeprefix('VIEW').strip()
    return VIEW_LETTERS.index(letter) if len(letter) == 1 and letter in VIEW_LETTERS[:count] else None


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

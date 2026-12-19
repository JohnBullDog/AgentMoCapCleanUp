"""Agent bridge: asks a persistent Claude Code session for per-bone cleanup settings.

- Session state lives in <project>/.mocap_refine/agent.json (session id, name).
- Requests carry the compact report plus the current table. Replies are accepted only
  if they parse and pass params.validate_table, so a bad answer cannot change a clip.
- The CLI call is injected (runner), so tests run without spending tokens.
- Quality mode sets how much detail goes to Claude. Default is the highest quality.
"""

import json
import os
import subprocess
import uuid

from .core import params as P

QUALITY_MODES = {
    # worst channels listed, and whether per-channel detail is sent
    'save': {'worst': 3, 'detail': False},
    'balanced': {'worst': 8, 'detail': True},
    'best': {'worst': 20, 'detail': True},
}
DEFAULT_QUALITY = 'best'

SYSTEM_NOTE = (
    'You tune per-bone, per-frame motion cleanup for an RGB MoCap clip. '
    'Reply with one JSON object only, shaped {"table": {"defaults": {}, "groups": {}, '
    '"bones": {}, "membership": {}, "segments": []}}. Parameter keys: ' + ', '.join(P.RANGES) + '. '
    'Keys outside those are rejected. Sections: '
    'membership sorts bones into groups (' + ', '.join(P.GROUP_NAMES) + '), overriding the name rule; '
    'groups and bones set values for all bones in a group or for one bone; '
    'segments set values for an absolute frame range, target = a bone name, "group:<name>", or "all". '
    'Later segments override earlier ones. Use segments for per-frame changes, for example less '
    'smoothing on a fast reach and more on a still hold. Raise min_cutoff to keep motion, lower it '
    'to smooth more. Use weight to limit how much a bone is changed. '
    'Do not invent bone names; use names from the report.'
)


def session_path(project_dir):
    return os.path.join(project_dir, '.mocap_refine', 'agent.json')


def load_session(project_dir):
    path = session_path(project_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_session(project_dir, session):
    path = session_path(project_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(session, f, indent=2)


def new_session(project_dir, name='MoCap Refine'):
    session = {'session_id': str(uuid.uuid4()), 'name': name}
    save_session(project_dir, session)
    return session


def build_request(report, table, prompt, quality=DEFAULT_QUALITY, video=None):
    """Compact message: report (trimmed by quality), table, prompt, and optional video.

    video: dict with path, first_frame, fps, trim_start_seconds, frame_range (animation frames).
    The agent samples the sections it needs from the full file; nothing is pre-extracted.
    """
    mode = QUALITY_MODES[quality]
    trimmed = dict(report)
    trimmed['worst'] = report.get('worst', [])[:mode['worst']]
    if not mode['detail']:
        trimmed.pop('groups', None)
    msg = {
        'instruction': prompt,
        'quality': quality,
        'report': trimmed,
        'current_table': table,
    }
    if video:
        msg['video'] = {
            'path': video['path'],
            'note': ('Full clip. Sample only the sections you need. Map animation frame F to '
                     'video time as trim_start_seconds + (F - first_frame) / fps.'),
            'first_frame': video['first_frame'],
            'fps': video['fps'],
            'trim_start_seconds': video['trim_start_seconds'],
            'frame_range': video['frame_range'],
        }
    return json.dumps(msg, separators=(',', ':'))


def parse_reply(text):
    """Extract the first JSON object from a reply and validate its table."""
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end <= start:
        raise ValueError('no JSON object in reply')
    obj = json.loads(text[start:end + 1])
    table = obj.get('table', obj)
    return P.validate_table(table)


def ask(project_dir, report, table, prompt, quality=DEFAULT_QUALITY, runner=None, video=None):
    """Send one message to the session. Returns the validated proposal table.

    video: optional dict (see build_request). Its folder is granted to Read, nothing else.
    runner(args, stdin_text) -> stdout text. Defaults to the real Claude Code CLI.
    """
    session = load_session(project_dir)
    fresh = session is None
    if fresh:
        session = new_session(project_dir)
    payload = build_request(report, table, prompt, quality, video=video)
    # A brand-new session must be created with --session-id; resuming an id that was
    # never created fails. Later messages resume it.
    if fresh:
        args = ['claude', '-p', '--session-id', session['session_id'], '--name', session['name']]
    else:
        args = ['claude', '-p', '--resume', session['session_id']]
    args += ['--output-format', 'json',
             '--append-system-prompt', SYSTEM_NOTE,
             '--allowedTools', 'Read']
    if video:
        # Grant read access only to the folder holding the video, nothing else.
        args += ['--add-dir', os.path.dirname(video['path'])]
    run = runner or _run_cli
    raw = run(args, payload)
    envelope = json.loads(raw)
    text = envelope.get('result', raw) if isinstance(envelope, dict) else raw
    return parse_reply(text)


def _run_cli(args, stdin_text):
    proc = subprocess.run(args, input=stdin_text, capture_output=True, text=True,
                          encoding='utf-8', timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f'claude exited {proc.returncode}: {proc.stderr.strip()[:300]}')
    return proc.stdout

"""Explicit reviewer answers, bound to source identity and current event review."""
import hashlib
import json

QUESTIONS = (
    ('scene', 'What happens in this video?'),
    ('actor', 'Which vehicle or road user is involved in that behavior?'),
    ('assessment', 'Which traffic violation, if any, occurs?'),
    ('evidence', 'What visible evidence supports that assessment?'),
)
SCHEMA = 'shaheen-reviewed-dialogue-v1'


def review_fingerprint(analysis, events):
    keys = ('class_id', 'explanation', 'start_frame', 'end_frame', 'key_frame',
            'object_id', 'evidence_basis', 'source_reference')
    values = [{key: event.get(key) for key in keys} for event in events]
    values.sort(key=lambda value: json.dumps(value, sort_keys=True))
    value = dict(finding=analysis['finding'], reviewed_class_id=analysis['reviewed_class_id'], events=values)
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_answers(data):
    if data.get('confirmed_visible') is not True:
        raise ValueError('Confirm that you watched the footage and checked each answer.')
    answers = data.get('answers')
    if not isinstance(answers, dict) or set(answers) != {key for key, _ in QUESTIONS}:
        raise ValueError('Provide the scene, actor, assessment and evidence answers.')
    for key, _ in QUESTIONS:
        if not isinstance(answers[key], str) or not 1 <= len(answers[key].strip()) <= 2000:
            raise ValueError('Each reviewed answer must contain 1–2,000 characters.')
    return {key: answers[key].strip() for key, _ in QUESTIONS}


def saved_review(connection, analysis, context):
    saved = connection.execute('SELECT * FROM dialogue_reviews WHERE analysis_id=?', (analysis['id'],)).fetchone()
    if not saved:
        return dict(state='missing', answers={}, reviewed_at=None)
    events = [dict(row) for row in connection.execute(
        "SELECT * FROM detections WHERE analysis_id=? AND source='reviewer'", (analysis['id'],))]
    current = (saved['source_video_sha256'] == context['source_video_sha256']
               and saved['review_sha256'] == review_fingerprint(analysis, events)
               and saved['schema_version'] == SCHEMA)
    return dict(state='saved' if current else 'stale', answers=json.loads(saved['answers']),
                reviewed_at=saved['reviewed_at'], source_video_sha256=saved['source_video_sha256'],
                review_sha256=saved['review_sha256'], schema=SCHEMA,
                annotation_source='reviewer', reviewed_by_user_id=saved['reviewed_by_user_id'])

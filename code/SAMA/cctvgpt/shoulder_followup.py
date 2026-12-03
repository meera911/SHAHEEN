"""Resolve visual references in ordinary model chat to a previously grounded shoulder sequence."""
import json
import re
from chat_policy import penalty_question
from shoulder_position import position_answer_supported, position_evidence, position_question


# Accept visual follow-ups about vehicle identity, relative position or motion.
# A closed vocabulary prevents a named new offense or another scene riding along.
WORDS = set("""
which what where when how who why does do did is are was were has have had can you
tell me show identify describe say see that this it its they their them he she driver
a an the one other two those these same vehicle vehicles car cars truck trucks bus van
suv sedan pickup motorbike motorcycle road lane lanes line side shoulder hard emergency
at in on to from of by relative between compared with during both as then after before up
start starts started starting beginning first initially end ends ended ending last finally finish finishes finished
ahead front behind lead leads leading led move moves moved moving goes going gets got get color colour
pass passed passes passing overtake overtakes overtaking overtook overtaken occurs happen happens
doesn't alongside beside visible position positioned left right cross crossed crosses crossing
and now about exactly footage video clip sequence frame moment
""".split())
VISUAL = re.compile(r'\b(?:ahead|behind|front|lead(?:s|ing)?|led|pass(?:es|ed|ing)?|overtak\w*|overtook|alongside|beside|cross\w*|left|right|relative|position\w*)\b')
ARABIC_VISUAL = re.compile(r'(?:أي (?:سيارة|مركبة) (?:كانت |هي |تكون )?(?:في (?:الأمام|المقدمة)|أمام|تتقدم|المتقدمة)'
                           r'|(?:أين|متى) (?:قام |قامت )?(?:ب?تجاوز|تجاوزت|يتجاوز|تتجاوز)(?:ت)?'
                           r'(?: (?:السيارة|المركبة|السيارة الأخرى|المركبة الأخرى|الأخرى|السائق|لهذه|تلك|هذه))*)'
                           r'(?: (?:في|عند) (?:نهاية|بداية|النهاية|البداية)(?: (?:المقطع|الفيديو|التجاوز|المشهد))?)?[؟?. ]*')
NEGATIVE = re.compile(r"\b(?:no|none|not|never|unclear|can't|cannot|unknown|insufficient|uncertain|unable|neither|without)\b|\w+n['’]t\b|(?:^|\s)(?:لا|لم|ليس|غير|دون)(?:\s|$)",re.I)
AFFIRMED_MOTION = re.compile(r'\b(?:shoulder|pass(?:es|ed|ing)?|overtak(?:e|es|en|ing)|overtook|ahead|behind|alongside|in front|lead(?:s|ing)?)\b|كتف الطريق|تجاوز|المقدمة|الأمام|أمام|خلف',re.I)
VEHICLE = re.compile(r'\b(?:vehicle|car|truck|bus|van|suv|sedan|pickup|motorcycle)\b|المركبة|السيارة|الشاحنة',re.I)
OTHER_OFFENSE = re.compile(r'\b(?:speeding|swerv\w*|park(?:ing|ed)|tailgat\w*|red light|phone|tyres?|tires?|normal driving)\b|السرعة الزائدة|الإشارة الحمراء|الهاتف',re.I)


def visual_reference(question):
    if position_question(question):
        return True
    lowered=question.strip().lower().replace('’',"'")
    tokens=set(re.findall(r"[^\W_]+(?:'[^\W_]+)?",lowered))
    if ARABIC_VISUAL.fullmatch(lowered):
        return True
    if re.search(r'\bother (?:footage|video|clip|sequence|frame|moment)\b',lowered):
        return False
    return bool(tokens and tokens <= WORDS and VISUAL.search(lowered) and
                re.search(r'\b(?:which|what|where|when|how|who|why|tell|describe|show|identify)\b',lowered))


def previous_position_supported(generation, question, event, measured, same_pair):
    """Return None for a non-position turn, False for an inconsistent measured comparison."""
    marked='position_evidence' in generation
    if not (isinstance(measured,dict) and measured.get('source')=='calibrated_vehicle_tracks'):
        return False if marked else None
    # Reconstruct the requested endpoint from the authenticated event. A
    # replaced track or flipped lead invalidates a previously generated claim.
    saved=dict(measured,kind='shoulder',actor=event['actor'],peer=event['peer'],
               initial_lead=event.get('initial_lead'),final_lead=event.get('final_lead'))
    expected=position_evidence(question,saved)
    if not expected:
        return False if marked else None
    if not same_pair or position_evidence(question,measured)!=expected:
        return False
    if marked:
        evidence=generation['position_evidence']
        if (not isinstance(evidence,dict) or type(evidence.get('answer_track')) is not int or
                any(evidence.get(key)!=expected[key] for key in ('source','answer_track','endpoint')) or
                any(evidence[key]!=expected[key] for key in evidence.keys() & expected.keys()) or
                any(type(evidence[key]) is bool for key in ('other_track','signed_lead') if key in evidence)):
            return False
    return position_answer_supported(generation['model_output'],expected)


def previous_visual_sequence(connection,analysis_id,user_id):
    # Inspect only the immediately preceding completed turn. An intervening
    # lookup, failed generation or fresh unscoped answer clears the referent.
    rows=connection.execute("""SELECT role,content,answer_source,generation FROM messages
        WHERE analysis_id=? ORDER BY id DESC LIMIT 2""",(analysis_id,)).fetchall()
    if (len(rows)!=2 or rows[1]['role']!='user' or rows[0]['role']!='assistant' or
            rows[0]['answer_source'] not in ('sama_model','sama_model_catalog')):
        return None
    try:
        generation=json.loads(rows[0]['generation'] or '{}')
    except (ValueError,TypeError):
        return None
    if (not isinstance(generation,dict) or generation.get('engine')!='SAMA' or
            generation.get('question',rows[1]['content'])!=rows[1]['content']):
        return None
    window=generation.get('visual_window')
    if not isinstance(window,dict) or window.get('source')!='shoulder_geometry':
        return None
    selector={k:window.get(k) for k in ('job_id','region','event')}
    if (not isinstance(selector['job_id'],str) or
            any(type(selector[k]) is not int or selector[k]<0 for k in ('region','event'))):
        return None
    answer=generation.get('model_output')
    if (not isinstance(answer,str) or not answer.strip() or NEGATIVE.search(answer)
            or OTHER_OFFENSE.search(answer) or OTHER_OFFENSE.search(rows[1]['content'])):
        return None
    category=generation.get('catalog_prediction')
    if isinstance(category,dict) and category.get('class_id') not in (None,'SDP-05'):
        return None
    job=connection.execute("""SELECT result FROM jobs WHERE analysis_id=? AND user_id=? AND id=?
        AND kind='shoulder' AND status='completed'""",(analysis_id,user_id,selector['job_id'])).fetchone()
    if not job:
        return None
    try:
        result=json.loads(job['result'])
        region=result['regions'][selector['region']]
        event=region['examples'][selector['event']]
    except (ValueError,KeyError,TypeError,IndexError):
        return None
    if (region.get('kind')!='shoulder' or event.get('peer') is None or event.get('actor') is None or
            any(window.get(k)!=event.get(v) for k,v in [('first','first'),('last','last'),('key_frame','evidence')])):
        return None
    measured=generation.get('track_measurements')
    used_measurements=isinstance(measured,dict) and measured.get('source')=='calibrated_vehicle_tracks'
    same_pair=(used_measurements and measured.get('kind')=='shoulder' and
               all(type(measured.get(key)) is int and measured[key]==event[key] for key in ('actor','peer')))
    question=rows[1]['content']
    position=previous_position_supported(generation,question,event,measured,same_pair)
    if position is False:
        return None
    measured_fee=(same_pair and isinstance(category,dict) and
                  category.get('source')=='calibrated_vehicle_tracks' and category.get('class_id')=='SDP-05' and
                  penalty_question(question))
    if not (position or measured_fee or AFFIRMED_MOTION.search(answer) or
            (visual_reference(question) and VEHICLE.search(answer))):
        return None
    explicit=window.get('explicit_selection') is True
    if not explicit:
        for candidate in result.get('passes',[]):
            same_pair=(event['actor'],event['peer'])==(candidate.get('actor'),candidate.get('peer'))
            if not same_pair and max(candidate['first'],event['first'])<=min(candidate['last'],event['last']):
                return None
    return selector, used_measurements, explicit

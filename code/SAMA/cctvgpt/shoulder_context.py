"""Build chat context from the completed geometry job owned by the selected analysis."""
import json
import math
import re

from chat_policy import penalty_question


def observations(event, region, calibration):
    def finite(name):
        value=event.get(name)
        if type(value) in (int,float) and math.isfinite(value):
            return round(value,3)
    return dict(source='calibrated_vehicle_tracks',kind=region['kind'],side=calibration.get('side'),
                direction=calibration.get('direction'),actor=event['actor'],peer=event.get('peer'),
                initial_lead=finite('initial_lead'),final_lead=finite('final_lead'),
                peak_overlap=finite('peak_overlap'))


def measurement_prompt(measurements):
    if not measurements or measurements.get('source')!='calibrated_vehicle_tracks':
        return ''
    kind='shoulder' if measurements['kind']=='shoulder' else 'painted island'
    text=f"The vehicle travels on the marked {kind} in this sequence."
    initial,final=measurements.get('initial_lead'),measurements.get('final_lead')
    if initial is not None and final is not None:
        def relative(value):
            return f"{abs(value):.2f} vehicle heights {'ahead of' if value>=0 else 'behind'} the adjacent vehicle"
        text+=f" Along the traffic direction, the vehicle on the {kind} starts {relative(initial)} and ends {relative(final)}."
    else:
        text+=" These measurements cover shoulder position only." if kind=='shoulder' else " These measurements cover island position only."
    return '\n'+text+' Use these measured positions and the video to answer the question. If identity or intent is unclear, say so.'


def measured_rule_question(measured, question):
    """Map a tracked pass to the catalog only when the user asks about its type or penalty."""
    if not (measured and measured.get('source')=='calibrated_vehicle_tracks' and
            measured.get('kind')=='shoulder' and measured.get('peer') is not None and
            shoulder_question_relevant(question)):
        return False
    first,last=measured.get('initial_lead'),measured.get('final_lead')
    if not all(type(v) in (float,int) and math.isfinite(v) for v in (first,last)) or last<=max(0,first):
        return False
    return bool(penalty_question(question) or re.search(r'violation|offen[cs]e|category|مخالفة',question,re.I))


def measured_rule_prompt(measured, rule, question, language):
    name=rule['name_ar'] if language=='ar' else rule['name_en']
    text=(measurement_prompt(measured).strip()+'\n'
          f'The measured maneuver matches the possible catalog category "{name}" ({rule["id"]}). ')
    if penalty_question(question):
        text+=f'The project catalog lists a fine of AED {rule["fine"]} and {rule["black_points"]} black points if confirmed. '
    text+='Answer the following question briefly using this evidence. Describe the finding as a possible violation.'
    if language=='ar':text+=' Answer in Arabic.'
    return text+'\n'+question


def shoulder_question_relevant(question):
    lowered=' '.join(question.lower().split())
    tokens=set(re.findall(r"[^\W_]+",lowered))
    generic_words=set(("what s is was are can would be how much many is there do i pay and or the a any its in for this that "
                       "type category offense offence violation traffic applicable associated corresponding penalty penalties monetary amount fee fees fine fines "
                       "black point points dirham dirhams aed impoundment does it carry tell me "
                       "ما كم هي قيمة عدد لهذه المخالفة عقوبة العقوبة غرامة الغرامة نقاط النقاط سوداء السوداء درهم").split())
    shoulder_words=set(("shoulder hard road roadside pass passes passing overtake overtakes overtaking overtook driving drove vehicle vehicles "
                        "car cars did on from use used across كتف الطريق تجاوز التجاوز المركبة على من").split())
    amount_question=penalty_question(lowered) and tokens<=generic_words|shoulder_words
    type_question=bool(re.fullmatch(
        r"(?:what(?: is| was|['’]s)? |which |identify |name |tell me )?(?:the |a |possible |traffic )*"
        r"(?:type of (?:traffic )?violation|violation(?: type| category)?|offen[cs]e)"
        r"(?: (?:is|was|occurred|happened|did you see|do you see|did the driver commit|in this (?:video|clip)|shown|here|it|this))*[ ?.]*",lowered)
        or re.fullmatch(r'(?:ما (?:هو |هي )?)?(?:نوع )?المخالفة(?: المرورية)?[؟? .]*',lowered))
    shoulder_question=bool(re.search(r'\bshoulder\b|كتف الطريق',lowered)) and tokens<=generic_words|shoulder_words
    return amount_question or type_question or shoulder_question


def initial_scene_request(connection,analysis_id,turn):
    """A neutral introductory upload prompt is camera context, not a previous chat topic."""
    words=set(re.findall(r"[^\W_]+",turn['question'].lower()))
    requests={'analyze','analyse','describe','summarize','summarise','explain','صف','لخص','حلل'}
    neutral=set(("please this that the a an some these those all any road traffic driving vehicle vehicles cars "
                 "video footage clip scene sequence events unusual visible behavior behaviour activity what happens "
                 "how move moving motions they and in on of to me "
                 "هذا هذه الفيديو المقطع المشهد حركة المرور المركبات السيارات تسلسل الأحداث وأي سلوك قيادة غير اعتيادي").split())
    if not (words & requests and words<=requests|neutral):
        return False
    return bool(connection.execute("""
        SELECT 1 FROM analyses WHERE id=? AND origin='upload'
        AND (SELECT min(id) FROM messages WHERE analysis_id=?)=?
    """,(analysis_id,analysis_id,turn['user_id'])).fetchone())


def fee_follows_sequence(connection, analysis_id, question, sequence):
    """Keep a generic follow-up fee with the topic of the preceding completed exchange."""
    shoulder = r'\bshoulder\b|كتف الطريق'
    if not penalty_question(question) or re.search(shoulder,question,re.I):
        return True
    prior=connection.execute("""
        SELECT u.id AS user_id,u.content AS question,a.content AS answer,a.generation FROM messages AS a
        JOIN messages AS u ON u.id=(SELECT id FROM messages WHERE analysis_id=a.analysis_id AND id<a.id ORDER BY id DESC LIMIT 1)
        WHERE a.analysis_id=? AND a.role='assistant' AND u.role='user'
          AND COALESCE(a.answer_source,'')!='error' AND a.content NOT LIKE 'This question could not be completed:%'
        ORDER BY a.id DESC LIMIT 1""",(analysis_id,)).fetchone()
    if not prior:
        return True
    try:
        meta=json.loads(prior['generation'] or '{}')
    except (TypeError,ValueError):
        meta={}
    if not isinstance(meta,dict):meta={}
    previous_window=meta.get('visual_window')
    scoped=isinstance(previous_window,dict) and previous_window.get('source')=='shoulder_geometry'
    if scoped and any(previous_window.get(key)!=value for key,value in sequence.items()):
        return False
    previous_question=prior['question']
    if penalty_question(previous_question) and not shoulder_question_relevant(previous_question):
        return False
    prediction=meta.get('catalog_prediction') or {}
    if isinstance(prediction,dict) and prediction.get('class_id'):
        return prediction['class_id']=='SDP-05'
    if not scoped and initial_scene_request(connection,analysis_id,prior):
        return True
    answer=meta.get('model_output') or prior['answer']
    if re.search(r"\b(?:no|not|never|unclear|cannot|can't|without)\b|\w+n['’]t\b|(?:^|\s)(?:لا|لم|ليس|غير)(?:\s|$)",answer,re.I):
        return False
    passing=r'\b(?:pass(?:es|ed|ing)?|overtak(?:e|es|en|ing)|overtook)\b|تجاوز'
    if re.search(shoulder,answer,re.I) and re.search(passing,answer,re.I):
        return True
    # A short answer such as "A pass" can inherit the same measured episode.
    return bool(scoped and re.search(passing,answer,re.I)
                and not (isinstance(meta.get('track_measurements'),dict) and meta['track_measurements'].get('kind')=='island'))


def passing_sequence_for_question(connection, analysis_id, user_id, question):
    """Use a measured pass for a general type/penalty question only when its actor is unambiguous."""
    if not shoulder_question_relevant(question):
        return None
    saved=connection.execute("SELECT id,result FROM jobs WHERE user_id=? AND analysis_id=? AND kind='shoulder' AND status='completed' ORDER BY created_at DESC LIMIT 1",
                             (user_id,analysis_id)).fetchone()
    if not saved:return None
    result=json.loads(saved['result'])
    passes=result.get('passes',[])
    actors={p.get('actor') for p in passes}
    if len(actors)!=1 or None in actors:return None
    for ri,region in enumerate(result.get('regions',[])):
        for ei,example in enumerate(region.get('examples',[])):
            if region['kind']=='shoulder' and example.get('actor') in actors and example.get('peer') is not None:
                sequence=dict(job_id=saved['id'],region=ri,event=ei)
                if fee_follows_sequence(connection,analysis_id,question,sequence):
                    return sequence
                return None
    return None

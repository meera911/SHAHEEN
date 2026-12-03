"""Only explicit saved-review, exact-frame and catalog facts bypass the model."""
import re

from review_support import evidence_label, evidence_issue
from chat_policy import penalty_question


def answer(connection, analysis, record, question, detection, events, arabic=False):
    def choose(english, translated):
        return translated if arabic else english

    penalty=penalty_question(question)
    timing=re.search(r'evidence|relevant moment|\bframe\b|timestamp|\bwhen\b|\btime\b|\bmoment\b|دليل|أدلة|الأدلة|إطار|متى|الوقت|اللحظة',question,re.I)
    summary=re.search(r'summari[sz]e|summary|لخص|ملخص',question,re.I)
    category=re.search(r'violation|category|classif|\bwhy\b|\bcaus|\breason\b|\bwrong\b|\bnormal\b|مخالف|فئة|تصنيف|لماذا|السبب|طبيعي',question,re.I) or summary
    if re.search(r'confidence|certainty|score|نسبة الثقة|درجة الثقة',question,re.I):
        return dict(answer=choose('SAMA has not returned a calibrated violation-class confidence score. No confidence value is available for this analysis.',
            'لم يقدم SAMA درجة ثقة معايرة لفئة المخالفة. لا توجد درجة ثقة متاحة لهذا التحليل.'),answer_source='capability',evidence=[])
    target=re.search(r'which (vehicle|car|track)|track id|أي مركبة|أي سيارة|مسار المركبة',question,re.I)
    explicit_review=re.search(r'reviewer|saved (?:review|assessment)|reviewed assessment|مراجع|التقييم المحفوظ',question,re.I)
    exact_saved_frame=timing and re.search(r'exact|marked|saved|دقيق|المحدد|المحفوظ',question,re.I) and bool(events)
    # Visual, causal, category, summary and actor questions go to real SAMA,
    # even when an old category/description or a reviewer finding exists.
    if not any([penalty,explicit_review,exact_saved_frame]):return None
    if not detection and len(events)==1:detection=events[0]
    if not detection and events:
        return dict(answer=choose('Which detection do you mean? Select one, then ask again.',
            'أي نتيجة تقصد؟ اختر نتيجة ثم أعد السؤال.'),answer_source='reviewer_annotations',evidence=[])
    if not detection:
        if analysis['finding']=='none':
            rule=connection.execute('SELECT * FROM rules WHERE id=?',(analysis['reviewed_class_id'],)).fetchone()
            name=(rule['name_ar'] if arabic and rule['name_ar'] else rule['name_en']) if rule else ''
            text=choose('Reviewer assessment: no potential violations detected.', 'تقييم المراجع: لم تُكتشف مخالفات محتملة.')
            if name:text+=' '+name+'.'
            if penalty:text+=' '+choose('No violation fine applies to this saved normal-driving assessment.',
                'لا توجد غرامة مخالفة لهذا التقييم المحفوظ كقيادة طبيعية.')
            text+=' '+choose('No violation interval or evidence frame has been marked. This is a saved reviewer assessment, not an automatic model verdict.',
                'لم تُحدد فترة مخالفة أو إطار دليل. هذا تقييم محفوظ من المراجع وليس حكماً تلقائياً من النموذج.')
        else:
            if penalty:return None  # The worker identifies a category from video, then retrieves its catalog row.
            text=choose('No saved reviewer assessment or exact evidence frame is available.',
                'لا يتوفر تقييم مراجع محفوظ أو إطار دليل دقيق.')
            if timing and category:text+=' '+choose('No exact event frame has been saved.','لم يُحفظ إطار حدث دقيق.')
        source='capability' if analysis['finding']!='none' else 'reviewer_annotations'
        if summary and analysis.get('summary') and analysis['finding']!='none':
            text=choose('Saved SAMA description (unverified):\n','وصف SAMA المحفوظ (غير متحقق):\n')+analysis['summary']+'\n\n'+text
            source='saved_model_description'
        return dict(answer=text,answer_source=source,evidence=[])
    event=dict(detection)
    rule=connection.execute('SELECT * FROM rules WHERE id=?',(event['class_id'],)).fetchone()
    rule=dict(rule) if rule else {}
    name=(rule.get('name_ar') if arabic and rule.get('name_ar') else rule.get('name_en')) or event['class_id']
    if penalty:
        labels=[('Fine (AED)','الغرامة (درهم)','fine'),('Black points','النقاط المرورية','black_points'),
            ('Impoundment','حجز المركبة','impoundment'),('Conditions','الشروط','conditions'),('Source','المصدر','source_title')]
        lines=[name]+[choose(en,ar)+': '+(rule.get(key) or choose('Not listed','غير مدرج')) for en,ar,key in labels]
        source='catalog'
    else:
        lines=[choose('Reviewer annotation: ','ملاحظة المراجع: ')+name+'.',event['explanation']]
        basis=event.get('evidence_basis') or 'unknown'
        translations={'unknown':'لم يُحدد الدليل الداعم','visible':'رصدها المراجع في الفيديو',
            'source_report':'مصدر خارجي منسوب؛ لم تُثبت من الفيديو وحده'}
        lines.append(choose('Evidence basis: ','أساس الدليل: ')+(translations[basis] if arabic else evidence_label(event))+'.')
        if event.get('source_reference'):lines.append(choose('Attributed source: ','المصدر المنسوب: ')+event['source_reference'])
        if evidence_issue(event):lines.append(choose('This cause/condition has not been established from the footage or an attributed source.',
            'لم تُثبت هذه الحالة أو هذا السبب من الفيديو أو مصدر منسوب.'))
        if event.get('start_frame') is not None:
            lines.append(choose('Reviewer-marked interval: ','الفترة التي حددها المراجع: ')+
                f'{event["start_frame"]}–{event["end_frame"]} '+choose('frames (inclusive)', 'إطار (شامل)')+
                f'; {event["start_frame"]/record["fps"]:.3f}–{(event["end_frame"]+1)/record["fps"]:.3f} s.')
        if event.get('key_frame') is not None:
            lines.append(choose('Exact evidence frame: ','إطار الدليل الدقيق: ')+f'{event["key_frame"]} ({event["key_frame"]/record["fps"]:.3f} s).')
        else:lines.append(choose('No exact evidence frame has been marked.','لم يُحدد إطار دليل دقيق.'))
        if event.get('object_id') is not None:lines.append(choose('Vehicle track: ','مسار المركبة: ')+str(event['object_id'])+'.')
        source='reviewer_annotations'
    evidence=[]
    if event.get('key_frame') is not None:
        evidence.append(dict(detection_id=event['id'],frame=event['key_frame'],timestamp=event['key_frame']/record['fps'],
            url=f'/media/{analysis["id"]}/frame?frame={event["key_frame"]}&masks=0',
            evidence_basis=event.get('evidence_basis') or 'unknown',source_reference=event.get('source_reference') or ''))
    return dict(answer='\n'.join(lines),answer_source=source,detection_id=event['id'],evidence=evidence)

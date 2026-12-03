"""Read-only supplied annotations, matched to exact source bytes, never model input."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path
from chat_policy import answer_for_display

SDP=Path(__file__).resolve().parents[2]
INDEX=SDP/'SDP-sama/temporal_groundtruth_v1/interface_reference.json'
SCHEMA='shaheen-supplied-reference-v1'


def checksum(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def signature(path):
    stat=Path(path).stat()
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def file_digest(path,expected_signature):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    if signature(path)!=expected_signature:raise ValueError('Source changed while reading.')
    return value.hexdigest()


@lru_cache(maxsize=4)
def document(content):
    value=json.loads(content)
    if (not isinstance(value,dict) or value.get('schema')!=SCHEMA or
        not isinstance(value.get('input_sha256'),dict) or not isinstance(value.get('records'),dict)):
        raise ValueError('Invalid supplied-reference index.')
    return value


@lru_cache(maxsize=4)
def validated_index(content,input_digests):
    value=document(content)
    for source,current_digest in input_digests:
        if current_digest!=value['input_sha256'][source]:raise ValueError('Supplied annotations changed.')
    if checksum(value['records'])!=value['records_sha256']:raise ValueError('Supplied-reference index changed.')
    return value['records']


def reference_for_source(source,index_path=INDEX):
    """No filename or video-ID fallback: renamed/replaced uploads cannot inherit labels."""
    try:
        content=Path(index_path).read_bytes();value=document(content)
        # Files can change without a distinguishable metadata timestamp. Cache
        # parsed data by content and recheck actual bytes for every lookup.
        inputs=tuple((p,file_digest(p,signature(p))) for p in sorted(value['input_sha256']))
        records=validated_index(content,inputs)
    except FileNotFoundError:
        return dict(available=False,status='unavailable')
    except (OSError,ValueError,KeyError,TypeError):
        return dict(available=False,status='stale',message='Case records changed. Refresh the record index before using them.')
    try:
        path=str(Path(source).resolve());sha=file_digest(path,signature(path))
    except (OSError,ValueError):return dict(available=False,status='source_unavailable')
    record=records.get(sha)
    if record is None:return dict(available=False,status='not_matched')
    result=deepcopy(record)
    result.update(available=True,status='matched',source_sha256=sha,
        source='user_supplied_groundtruth',match_method='exact_video_sha256',
        reference_version=value['records_sha256'],
        annotation_fingerprints={Path(p).name:h for p,h in value['input_sha256'].items()
            if Path(p).name in ('Violations.xlsx','ViolationTimestamps.xlsx')},
        model_prediction=False,reviewer_assessment=False,exact_keyframe_supplied=False)
    return result


def reference_answer(reference,question,arabic=False):
    """Explicit annotation-lookup mode; never masquerade as a neural prediction."""
    if not reference.get('available'):raise ValueError('No matching supplied annotation is available for this file.')
    choose=lambda en,ar:ar if arabic else en
    catalog=reference['catalog'];name=(catalog.get('name_ar') if arabic else None) or catalog['name_en']
    lines=[name+' ('+reference['class_id']+')']
    fee=bool(re.search(r'fine|fee|penalt|point|dirham|\baed\b|impound|غرام|عقوب|نقاط|درهم|حجز',question,re.I))
    timing=bool(re.search(r'\bwhen\b|\btime\b|moment|interval|frame|evidence|متى|توقيت|فترة|إطار|دليل|لحظة',question,re.I))
    source=bool(re.search(r'\bsource\b|\bfile\b|مصدر|ملف',question,re.I))
    if fee:
        if not reference['has_violation']:
            lines.append(choose('No fine applies: this clip shows normal driving.','لا تنطبق غرامة: يُظهر هذا الفيديو قيادة طبيعية.'))
        else:
            for en,ar,key in [('Fine (AED)','الغرامة (درهم)','fine'),('Black points','النقاط المرورية','black_points'),('Impoundment','حجز المركبة','impoundment')]:
                lines.append(choose(en,ar)+': '+str(catalog.get(key) or choose('Not listed','غير مدرج')))
    if timing:
        interval=reference.get('interval')
        if interval:
            lines.append(choose('Violation interval: ','فترة المخالفة: ')+f'{interval["start_seconds"]:.3f}–{interval["end_seconds"]:.3f} s.')
            if interval['end_was_bounded']:lines.append(choose('Playback stops at the end of the clip.','يتوقف التشغيل عند نهاية الفيديو.'))
        else:lines.append(choose('No violation interval is recorded for this clip.','لا توجد فترة مخالفة مسجلة لهذا الفيديو.'))
    if not any((fee,timing,source)):
        lines.append(choose('Case ID: ','رقم الحالة: ')+reference['video_id'])
        if re.search(r'color|plate|which (?:vehicle|car)|\bwhy\b|cause|describe|لون|لوحة|أي مركبة|لماذا|سبب|صف',question,re.I):
            lines.append(choose('The case record holds the violation, its timing and the penalty. Choose SHAHEEN AI to ask what happens in the video.',
                'يتضمن سجل الحالة المخالفة وتوقيتها والعقوبة. اختر شاهين الذكي للسؤال عما يحدث في الفيديو.'))
    return dict(answer=answer_for_display('\n'.join(lines),answer_source='supplied_reference'),answer_source='supplied_reference',response_mode='supplied_reference',
        evidence=reference.get('evidence_frames',[]) if timing else [],
        lookup=dict(engine='supplied_reference_lookup',source_sha256=reference['source_sha256'],
            reference_version=reference['reference_version'],annotation_fingerprints=reference['annotation_fingerprints'],
            model_generated=False,video_id=reference['video_id'],class_id=reference['class_id']))

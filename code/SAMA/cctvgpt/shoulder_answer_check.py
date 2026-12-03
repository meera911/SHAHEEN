"""Conservative text check for generated answers about a measured SDP-05 episode."""
import re
import unicodedata
from decimal import Decimal, InvalidOperation


def _normalize(text):
    text = unicodedata.normalize('NFKC', str(text or '')).casefold()
    text = ''.join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch
                   for ch in text if not unicodedata.combining(ch))
    text=re.sub(r'(?<!\w)و(?=[0-9])','و ',text)
    text=re.sub(r'\b(aed|dhs?)(?=\d)',r'\1 ',text)
    text=re.sub(r'(?<=\d)(?=aed|dhs?\b|درهم|نقطة|نقاط)',' ',text)
    return text.translate(str.maketrans({'أ':'ا','إ':'ا','آ':'ا','ى':'ي','ـ':'','٬':',','٫':'.','’':"'",'*':'','_':' '}))


FEE = r'(?:\b(?:fines?|fees?|amount|pay(?:able)?|cost)\b|غرام[ةهت]|مبلغ|رسوم|يدفع|دفع)'
MONEY = r'(?:\b(?:aed|dh[ms]?|dirhams?)\b|در(?:اهم|هم|هما)|د\s*\.\s*ا\b)'
POINTS = r'(?:\b(?:black\s+|demerit\s+|penalty\s+)?points?\b|(?:ال)?نق(?:اط|ط[ةهتان]+)(?:\s+(?:ال)?(?:سوداء|سود|مرورية))?)'
PENALTY = r'\b(?:penalt(?:y|ies)|sanctions?)\b|عقوب[ةهت]'
TYPE = r'\b(?:type|category|which offense|which violation|what (?:is|was) the violation)\b|نوع المخالفة|ما هي المخالفة'
SHOULDER = r'\b(?:hard[ -]+|road(?:side)?[ -]+|highway[ -]+)?shoulder\b|\bemergency lane\b|كتف\s+(?:ال)?طريق|مسار\s+الطوارئ'
PASS = r'\b(?:pass(?:es|ed|ing)?|overtak(?:e|es|ing|en)|overtook)\b|تجاوز|تخطي'
ID = re.compile(r'\bsdp\s*[-‐‑–—:#]?\s*(\d+)\b')
OTHER = re.compile(
    r'\b(?:speeding|tailgating|swerving|red[ -]light|distracted driving|using a mobile phone|'
    r'(?:unsafe|unfit) (?:tires|tyres)|illegal u.turn|failure to yield|normal driving)\b'
    r'|\b(?:exceed(?:ing|ed) the speed limit|ran a red light|drunk driving|illegal parking|illegal lane change|'
    r'unsafe lane change|littering|reckless driving|failure to stop|blocking traffic|unsafe road entry)\b'
    r'|تجاوز السرعة|السرعة الزائدة|الاشارة الحمراء|كتابة الرسائل|استخدام الهاتف|عدم ترك مسافة|الانحراف المفاجئ')
NEGATIVE = re.compile(
    r"\b(?:no (?:traffic )?(?:violation|offen[cs]e)|(?:did not|didn't|never|no) (?:pass|overtak)|"
    r"not (?:an? |the )?(?:shoulder pass|overtaking|passing)|no (?:fine|fee)(?:\s|$))|"
    r"\b(?:did not|didn't|never|failed to)\s+(?:use|drive on|enter)\s+.{0,32}shoulder|"
    r"\b(?:not|isn't|wasn't|never)\s+(?:(?:an?|the)\s+)?(?:sdp[- ]?0?5|aed|[0-9])|"
    r"\bsdp[- ]?0?5\s+(?:is|was)\s+(?:wrong|incorrect)|"
    r'عدم (?:ال)?تجاوز|لم (?:يستخدم|تستخدم) .{0,25}كتف|(?:ليست?|ليس) .{0,15}(?:درهم|غرامة|[0-9])|'
    r'لا توجد مخالفة|لا مخالفة|لم (?:يتجاوز|تتجاوز)|لم (?:يتم|يحدث) (?:ال)?تجاوز|لا (?:توجد )?غرامة')
FOREIGN = re.compile(r'[$€£]|\b(?:usd|sar|eur|gbp|qar|dollars?|euros?|pounds?|riyals?)\b|دولار|ريال|يورو|جنيه')
WORDS = {'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,
         'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,'fifteen':15,'sixteen':16,
         'seventeen':17,'eighteen':18,'nineteen':19,'صفر':0,'واحد':1,'اثنان':2,'ثلاث':3,'ثلاثة':3,'اربع':4,'اربعة':4,'خمس':5,
         'خمسة':5,'ست':6,'ستة':6,'سبع':7,'سبعة':7,'ثمان':8,'ثمانية':8,'تسع':9,'تسعة':9,
         'one thousand':1000,'الف':1000,'الفا':1000}
# Unknown number phrases fail closed. Only accept a complete recognized phrase when expressed in words.
NUMBER = re.compile(r'(?<![\w.])(?:\d+(?:[, ]\d{3})*(?:\.\d+)?|(?:و)?(?:' +
                    '|'.join(sorted(WORDS,key=len,reverse=True)) + r'))(?!\w)')
BRIDGE = r"[\s:=()\-–]*(?:(?:is|are|of|would be|may be|could be|will be|amounts? to|is usually|هي|هو|تبلغ|قدرها|بقيمة|مقدارها|عددها|تساوي)\s+)?"
DISALLOWED_VALUE = re.compile(r'\b(?:hundred|thousands|million|billion|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b'
                              r'|مئة|مائة|مليون|الاف|الفين|الفان|مئتين|مائتين')


def _decimal(text):
    try:
        return Decimal(text.replace(',','').replace(' ',''))
    except InvalidOperation:
        return None


def _value(token):
    if token[0].isdigit():
        return _decimal(token)
    return WORDS.get(token, WORDS.get(token.removeprefix('و')))


def _claims(text, requested):
    amounts = {'fine':[], 'black_points':[]}
    labelled = {'fine':f'(?:{FEE}|{MONEY})', 'black_points':POINTS}
    if (FOREIGN.search(text) or DISALLOWED_VALUE.search(text) or re.search(r'(?:[−-]\s*\d|\d\s*[%٪])',text)):
        return None
    for match in NUMBER.finditer(text):
        left,right = text[:match.start()],text[match.end():]
        field = next((k for k,label in [('fine',MONEY),('black_points',POINTS)]
                      if re.match(r'\s*'+label,right)),None)
        if field is None:
            field = next((k for k,label in labelled.items() if re.search(label+BRIDGE+r'$',left)),None)
        if field is None:
            if len(requested)==1 and not (left.strip(' .:') or right.strip(' .:')):
                field=requested[0]
            elif match.group()[0].isdigit() or _value(match.group()) not in (0,1):
                return None
            else:
                continue
        amounts[field].append(_value(match.group()))
    for key,label in labelled.items():
        if re.search(r'(?:\bno\s+|بدون\s+|لا\s+توجد\s+)'+label,text):
            amounts[key].append(0)
    return amounts


def measured_answer_supported(answer, question, rule, language='en'):
    """Check a generated answer against the selected project row without changing its wording."""
    if not isinstance(rule,dict) or rule.get('id')!='SDP-05' or not isinstance(answer,str) or not answer.strip():
        return False
    text,q = _normalize(answer),_normalize(question)
    ids = ID.findall(text)
    if any(code.lstrip('0')!='5' for code in ids) or NEGATIVE.search(text) or FOREIGN.search(text):
        return False
    for match in OTHER.finditer(text):
        if not re.search(r"(?:\bnot\s+(?:a |an )?|rather than\s+|وليس(?:ت)?\s+)$",text[:match.start()]):
            return False
    named = bool(ids) or any(re.search(SHOULDER,part) and re.search(PASS,part)
                             for part in re.split(r'[.!?؛;\n]',text))
    points = bool(re.search(POINTS,q))
    fee = bool(re.search(FEE+'|'+MONEY,q) or (not points and re.search(r'how much|كم (?:تبلغ|قيمة|مقدار|ادفع)',q)))
    requested = (['fine'] if fee or (not points and re.search(PENALTY,q)) else [])+(['black_points'] if points else [])
    if (not requested or re.search(TYPE,q)) and not named:
        return False
    clean=ID.sub('',text)
    if not requested and not re.search(f'(?:{MONEY}|{FEE}|{POINTS})',clean):
        return True
    claims=_claims(clean,requested)
    if claims is None or re.search(r'\b(?:up to|at least|minimum of|maximum of|or more)\b|علي الاقل|تصل الي',clean):
        return False
    # Extra enforcement actions require independent support. This check covers the fine and points only.
    if re.search(r'\b(?:impounded|suspension|suspended|jail|prison)\b|حبس|سجن|تعليق الرخصة',clean):
        return False
    if re.search(r'\bimpound(?:ment)?\b|حجز',clean):
        none=str(rule.get('impoundment') or '').casefold() in {'none','0'}
        if not none or not re.search(r'\bno impound(?:ment)?\b|impoundment\s*:\s*none\b|بدون حجز|لا يوجد حجز',clean):
            return False
    for field,values in claims.items():
        expected=_decimal(_normalize(rule.get(field)))
        unit=MONEY if field=='fine' else POINTS
        if (field in requested or re.search(unit,clean)) and (not values or expected is None):
            return False
        if any(expected is None or value!=expected for value in values):
            return False
    return True

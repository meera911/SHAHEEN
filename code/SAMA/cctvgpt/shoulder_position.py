"""Ground a two-vehicle endpoint question in calibrated longitudinal measurements."""
import math
import re
import unicodedata


def _text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).lower()
    value = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else c
        for c in value
        if not unicodedata.combining(c)
    )
    value = value.translate(
        str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ـ": "", "’": "'"})
    )
    return " ".join(value.split())


START = r"(?:\b(?:(?:at|in|by|from) (?:the )?(?:start|beginning|first frame)|initially|at first)\b(?: of (?:the|this) (?:sequence|clip|video|maneuver|event))?|(?:في|عند) (?:ال)?بداية(?: (?:المقطع|المشهد|التجاوز|الفيديو|التسلسل))?|في الاطار الاول)"
END = r"(?:\b(?:(?:at|in|by) (?:the )?(?:end|finish|last frame|final frame)|finally)\b(?: of (?:the|this) (?:sequence|clip|video|maneuver|event))?|(?:في|عند) (?:ال)?نهاية(?: (?:المقطع|المشهد|التجاوز|الفيديو|التسلسل))?|في الاطار الاخير)"
WHO = r"(?:(?:which|what) (?:(?:one|car|vehicle)|of (?:these |the )?(?:two |2 )?(?:cars|vehicles))|who|which one of (?:the |these )?two (?:cars|vehicles))"
EN_REL = r"(?:ahead(?: of the other(?: vehicle| car)?)?|in (?:the )?front|in the lead|lead(?:s|ing)?|led|behind(?: the other(?: vehicle| car)?)?|in (?:the )?back|trail(?:s|ing)?|trailed)"
EN_QUESTION = re.compile(
    WHO + r" (?:is |was |were |had been |ended up )?(?P<relation>" + EN_REL + r")"
)
AR_QUESTION = re.compile(
    r"(?:اي (?:من (?:السيارتين|المركبتين)|سيارة|مركبة)|من) (?:كانت? |هي |هو |تكون |يكون )*"
    r"(?P<relation>(?:في (?:الامام|المقدمة|الخلف)|(?:ال)?(?:متقدم|متاخر)[ةه]?|امام|خلف|تتقدم|يتقدم|تتاخر|يتاخر)"
    r"(?: (?:السيارة|المركبة) الاخري)?)"
)
VERB_QUESTION = re.compile(
    WHO
    + r" (?P<verb>start(?:s|ed)?|began|begins?|finish(?:es|ed)?|end(?:s|ed)?) (?P<relation>"
    + EN_REL
    + r")"
)
BEHIND = re.compile(r"\b(?:behind|back|trail\w*)\b|خلف|تاخر")
ID = re.compile(
    r"(?:\b(?:track|id|tracked vehicle|vehicle)\s*(?:(?:id|number|no)\.?\s*)?[:#-]?\s*|"
    r"(?:معرف التتبع|معرف المسار|التتبع|المسار|المركبة رقم|السيارة رقم)\s*(?:رقم\s*)?[:#-]?\s*)(\d+)\b"
)
SHOULDER = re.compile(r"\b(?:hard[ -]+|road[ -]+)?shoulder\b|كتف الطريق|علي الكتف")
ADJACENT = re.compile(
    r"\badjacent\b|\b(?:in[- ]lane|(?:traffic|travel|through|main|regular|driving|normal) lane)\b|"
    r"(?:المركبة|السيارة|الحارة|المسار|الطريق) المجاور[ةه]?|مسار (?:السير|المرور)|المسار (?:العادي|الرئيسي)"
)
AHEAD = re.compile(
    r"\b(?:ahead|in (?:the )?front|lead(?:s|ing)?|led)\b|في الامام|المقدمة|(?:ال)?متقدم[ةه]?|تتقدم|امام"
)
BACK = re.compile(
    r"\b(?:behind|trails?|trailing|in (?:the )?back)\b|(?:في ال)?خلف|(?:ال)?متاخر[ةه]?|تتاخر"
)
UNSUPPORTED = re.compile(
    r"\b(?:white|black|red|blue|green|brown|silver|grey|gray|yellow|orange|beige|gold|pink|purple|tan|colou?red|"
    r"truck|suv|sedan|van|motorcycle|bus|taxi|pickup|tesla|toyota|honda|"
    r"unknown|unclear|unidentified|either|neither|or|no|not|cannot|can't|isn't|wasn't|maybe|unsure)\b|"
    r"ابيض|بيضاء|اسود|سوداء|احمر|حمراء|ازرق|زرقاء|اخضر|خضراء|اصفر|صفراء|رمادي|فضي|بني|ذهبي|برتقالي|"
    r"شاحنة|حافلة|دراجة|(?:^|\s)(?:لا|لم|ليس|ليست|ربما|غير|او)(?:\s|$)"
)


def position_question(question):
    """Parse the endpoint and relation of a single start/end identity question."""
    q = _text(question).strip(" .,?!،؟")
    endpoints = [
        (key, m)
        for key, pat in [("start", START), ("end", END)]
        for m in re.finditer(pat, q)
    ]
    if len(endpoints) > 1:
        return None
    if endpoints:
        endpoint, match = endpoints[0]
        remainder = " ".join(
            (q[: match.start()] + " " + q[match.end() :]).strip(" .,?!،؟").split()
        )
        who = EN_QUESTION.fullmatch(remainder) or AR_QUESTION.fullmatch(remainder)
    else:
        who = VERB_QUESTION.fullmatch(q)
        endpoint = (
            "start" if who and who["verb"].startswith(("start", "beg")) else "end"
        )
    if not who:
        return None
    return {
        "endpoint": endpoint,
        "relation": "behind" if BEHIND.search(who["relation"]) else "ahead",
    }


def position_evidence(question, measurements):
    """Resolve the requested endpoint from its finite signed longitudinal offset."""
    intent = position_question(question)
    if (
        not intent
        or not isinstance(measurements, dict)
        or measurements.get("source") != "calibrated_vehicle_tracks"
        or measurements.get("kind") != "shoulder"
    ):
        return None
    endpoint = intent["endpoint"]
    actor, peer = measurements.get("actor"), measurements.get("peer")
    lead = measurements.get("initial_lead" if endpoint == "start" else "final_lead")
    if (
        any(type(i) is not int or i < 0 for i in (actor, peer))
        or actor == peer
        or type(lead) not in (int, float)
        or not math.isfinite(lead)
        or abs(lead) < 0.06
    ):
        return None
    behind = intent["relation"] == "behind"
    shoulder = (lead < 0) if behind else (lead > 0)
    return dict(
        source="calibrated_vehicle_tracks",
        endpoint=endpoint,
        answer_track=actor if shoulder else peer,
        other_track=peer if shoulder else actor,
        role="shoulder" if shoulder else "adjacent",
        relation="behind" if behind else "ahead",
        signed_lead=lead,
    )


def position_prompt(question, evidence, language="en"):
    """Give the model the measured subject, role and endpoint, followed by the user's question."""
    if not evidence:
        return ""
    track = evidence["answer_track"]
    slight = abs(evidence["signed_lead"]) < 0.35
    if str(language).lower().startswith("ar"):
        when = "في بداية" if evidence["endpoint"] == "start" else "في نهاية"
        role = (
            "على كتف الطريق" if evidence["role"] == "shoulder" else "في المسار المجاور"
        )
        relation = "في المقدمة" if evidence["relation"] == "ahead" else "في الخلف"
        return (
            f"{when} التسلسل المحدد، كانت المركبة {role} (معرف التتبع {track}) {relation}"
            + (" بفارق طفيف" if slight else "")
            + ". أجب بجملة واحدة تتضمن موضع المركبة ومعرف تتبعها. تجنب التخمين بشأن لونها أو طرازها.\n"
            + question
        )
    when = "start" if evidence["endpoint"] == "start" else "end"
    role = (
        "on the shoulder" if evidence["role"] == "shoulder" else "in the adjacent lane"
    )
    return (
        f"At the {when} of this measured sequence, the vehicle {role} (track {track}) is "
        + ("slightly " if slight else "")
        + evidence["relation"]
        + ". Answer in one sentence with this vehicle’s road position and track ID. Omit color and model guesses.\n"
        + question
    )


def _identities(text, e):
    ids = [int(n) for n in ID.findall(text)]
    if not ids and re.fullmatch(r"#?\d+", text.strip(" .")):
        ids = [int(text.strip(" .#"))]
    identities = set()
    for track in ids:
        identities.add(
            "answer"
            if track == e["answer_track"]
            else "other"
            if track == e["other_track"]
            else "unknown"
        )
    for role, pattern in [("shoulder", SHOULDER), ("adjacent", ADJACENT)]:
        if pattern.search(text):
            identities.add("answer" if e["role"] == role else "other")
    return identities


def position_answer_supported(answer, evidence):
    """Require the measured track or role as the subject; reject color, reversal and mixed identity."""
    text = _text(answer)
    if (
        not evidence
        or not text
        or UNSUPPORTED.search(text)
        or re.search(END if evidence["endpoint"] == "start" else START, text)
    ):
        return False
    wanted, other = (AHEAD, BACK) if evidence["relation"] == "ahead" else (BACK, AHEAD)
    if other.search(text):
        return False
    relation = wanted.search(text)
    if not relation:
        if re.search(
            r"\b(?:next to|beside|alongside|other than|except)\b|بجانب|بمحاذاة|باستثناء",
            text,
        ):
            return False
        return _identities(text, evidence) == {"answer"}
    subject = _identities(text[: relation.start()], evidence)
    after = text[relation.end() :]
    remaining = _identities(after, evidence)
    comparative = re.match(
        r"\s*(?:of\b|than\b|compared (?:with|to)\b|the |track |#|من |(?:ال)?مركبة|(?:ال)?سيارة)",
        after,
    )
    if subject == {"answer"}:
        if comparative:
            return remaining in ({"other"}, set())
        return remaining in (set(), {"answer"})
    return not subject and not comparative and remaining == {"answer"}

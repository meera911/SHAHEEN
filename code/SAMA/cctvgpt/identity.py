"""Shared project identity from SHAHEEN_Concise_Interface_Guide.pdf."""
from copy import deepcopy
from chat_policy import answer_for_display

NAME = 'SHAHEEN'
BRAND_VERSION = 'shaheen-logo-v2'
IDENTITY = dict(
    name_en=NAME,
    name_ar='شاهين',
    slogan_en='Sharp Vision. Safer Roads.',
    slogan_ar='رؤية ثاقبة، طرق أكثر أمانًا.',
    descriptor_en='AI-assisted traffic analysis & decision support',
    descriptor_ar='تحليل مروري بمساعدة الذكاء الاصطناعي ودعم اتخاذ القرار',
    description_en=(
        'Inspired by the falcon’s sharp vision and its place in Emirati heritage, SHAHEEN is an AI-assisted traffic '
        'analysis and decision-support system. Through an interactive chatbot, users can upload traffic videos, '
        'identify potential violations, review visual evidence, and explore relevant traffic regulations to support '
        'informed human review.'),
    description_ar=(
        'مستوحى من رؤية الصقر الثاقبة ومكانته في التراث الإماراتي، شاهين نظام لتحليل المرور ودعم اتخاذ القرار '
        'بمساعدة الذكاء الاصطناعي. يتيح للمستخدمين، من خلال مساعد حواري تفاعلي، رفع مقاطع الفيديو المرورية '
        'وتحديد المخالفات المحتملة ومراجعة الأدلة المرئية واستكشاف الأنظمة المرورية ذات الصلة لدعم مراجعة بشرية مستنيرة.'),
    inspiration_en=(
        'SHAHEEN is the name of a falcon. It connects the project’s focus on careful observation with the Emirati '
        'heritage that inspired the name. It is the name of the whole system, including the interface and its AI assistant.'),
    inspiration_ar=(
        'شاهين اسم صقر. يربط تركيز المشروع على الملاحظة الدقيقة بالتراث الإماراتي الذي ألهم الاسم. '
        'وهو اسم النظام بأكمله، بما في ذلك الواجهة ومساعد الذكاء الاصطناعي.'),
)


def report_presentation(snapshot):
    """Rebrand presentation while preserving the original stored report and its findings."""
    value = deepcopy(snapshot)
    value.update(brand=NAME, brand_version=BRAND_VERSION)
    value['note'] = value.get('note', '').replace('CCTVGPT', NAME)
    if isinstance(value.get('analysis'),dict):
        value['analysis']['summary']=answer_for_display(value['analysis'].get('summary'))
    return value

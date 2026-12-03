"""Saved report PDFs use the same snapshot and section order as the HTML preview."""
import html
import re
from pathlib import Path

from store import NOTE
from identity import NAME


def create_pdf(snapshot, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether, Flowable
    import arabic_reshaper
    from bidi.algorithm import get_display
    font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if 'CCTV' not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont('CCTV', str(font)))
    def text(value):
        value = str(value)
        if re.search('[\u0600-\u06ff]', value):
            value = get_display(arabic_reshaper.reshape(value))
        return html.escape(value).replace('\n', '<br/>')
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = 'CCTV'
        style.textColor = colors.HexColor('#14213D')
    styles['Normal'].fontSize = 9
    styles['Normal'].leading = 14
    styles['Heading1'].fontSize = 19
    styles['Heading2'].fontSize = 13
    styles['Heading2'].spaceBefore = 14
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=22*mm, bottomMargin=20*mm,
        leftMargin=19*mm, rightMargin=19*mm, title=NAME + ' Report ' + snapshot['id'])
    story = []
    def p(value, style='Normal'):
        return Paragraph(text(value), styles[style])
    def section(title, value):
        story.extend([p(title, 'Heading2'), p(value), Spacer(1, 5*mm)])
    analysis = snapshot['analysis']
    class Logo(Flowable):
        """Trim the source artwork's whitespace without altering logo pixels."""
        def __init__(self):
            super().__init__();self.width=23*mm;self.height=self.width*925/750
        def draw(self):
            canvas=self.canv;canvas.saveState()
            clip=canvas.beginPath();clip.rect(0,0,self.width,self.height);canvas.clipPath(clip,stroke=0)
            scale=self.width/750
            canvas.drawImage(str(Path(__file__).resolve().parent/'static/branding/shaheen-original.png'),
                -350*scale,-(1086-70-925)*scale,width=1448*scale,height=1086*scale)
            canvas.restoreState()
    header=Table([[Logo(),[p(NAME,'Heading1'),p('AI-Assisted Traffic Violation Analysis Report','Heading2'),
        p(snapshot['id']+'  |  '+snapshot['created_at_display'])]]],colWidths=[30*mm,140*mm])
    header.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),
        ('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    story.extend([header,Spacer(1,8*mm)])
    section('Video information', '\n'.join([analysis['filename'], 'Analysis: ' + analysis['id'],
        'Model: ' + (analysis.get('model') or 'Not recorded'),
        f'Duration: {analysis["duration"]:.2f} s', 'Status: Completed', 'Added: ' + analysis['created_at_display']]))
    section('Analysis summary', snapshot['finding_label'] + ('\n\n' + analysis['summary'] if snapshot['options'].get('explanation') else ''))
    supplied=analysis.get('supplied_reference') or {}
    if supplied.get('available'):
        catalog=supplied['catalog'];interval=supplied.get('interval')
        detail=(catalog['name_en']+'\n'+
            (catalog.get('name_ar') or '')+'\nCase '+supplied['video_id']+' | '+supplied['class_id'])
        if interval:
            detail+=f'\nViolation interval: {interval["start_seconds"]:.3f}–{interval["end_seconds"]:.3f} s.'
            if interval['end_was_bounded']:detail+='\nPlayback ends at the end of the clip.'
        else:detail+='\nNo violation is recorded for this clip.'
        if snapshot['options'].get('regulations') and supplied['has_violation']:
            detail+='\nFine (AED): '+str(catalog.get('fine') or 'Not listed')+'\nBlack points: '+str(catalog.get('black_points') or 'Not listed')+'\nImpoundment: '+str(catalog.get('impoundment') or 'Not listed')
        section('Violation details (case record)',detail)
    for i, event in enumerate(analysis['detections'], 1):
        rule = event.get('rule') or {}
        detail = f'{i}. {rule.get("name_en", "Not listed")}'
        if snapshot['options'].get('explanation'):
            detail += '\n' + event['explanation']
        detail += '\nSource: reviewer assessment'
        detail += '\nEvidence basis: ' + event.get('evidence_basis_label', 'Supporting evidence not established')
        if event.get('source_reference'):
            detail += '\nAttributed source: ' + event['source_reference']
        if event.get('evidence_issue'):
            detail += '\n' + event['evidence_issue']
        if event.get('start_time') is not None:
            detail += f'\nInterval: {event["start_time"]:.2f}–{event["end_time"]:.2f} s'
        if event.get('object_id') is not None:
            detail += '\nTrack: ' + str(event['object_id'])
        section('Potential violation', detail)
    if snapshot['options'].get('visual'):
        story.append(p('Visual evidence', 'Heading2'))
        for evidence in snapshot['evidence']:
            image = Image(evidence['path'], width=170*mm, height=95.6*mm, kind='proportional')
            story.append(KeepTogether([image, p(evidence['caption']), Spacer(1, 6*mm)]))
    if snapshot['options'].get('regulations'):
        for event in analysis['detections']:
            rule = event.get('rule') or {}
            section('Regulation and penalties', '\n'.join([
                rule.get('name_en') or 'Not listed', rule.get('name_ar') or 'Arabic name: Not listed',
                'Official code: ' + (rule.get('official_code') or 'Not listed'),
                'Fine (AED): ' + (rule.get('fine') or 'Not listed'),
                'Black points: ' + (rule.get('black_points') or 'Not listed'),
                'Impoundment: ' + (rule.get('impoundment') or 'Not listed'),
                'Licence suspension: ' + (rule.get('suspension') or 'Not listed'),
                'Conditions: ' + (rule.get('conditions') or 'Not listed'),
                'Source: ' + (rule.get('source_title') or 'Not listed'),
                'Last verified: ' + (rule.get('verified_at') or 'Not listed')]))
    section('Authorized review', NOTE)
    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor('#0A4D8C'))
        canvas.line(19*mm, 15*mm, 191*mm, 15*mm)
        canvas.setFont('CCTV', 8)
        canvas.drawString(19*mm, 11*mm, NAME + ' | AI-Assisted Traffic Analysis')
        canvas.drawRightString(191*mm, 11*mm, str(document.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)

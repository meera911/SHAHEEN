"""Evidence attribution shared by saved reviews, exports, reports and chat."""

CAUSE_CATEGORIES = {'SDP-02', 'SDP-08'}
EVIDENCE_BASES = {'unknown', 'visible', 'source_report'}
EVIDENCE_LABELS = {
    'unknown': 'Supporting evidence not established',
    'visible': 'Reviewer observed in the footage',
    'source_report': 'Attributed external source; not established from footage alone',
}


def attributed_evidence(event):
    basis = event.get('evidence_basis') or 'unknown'
    return basis == 'visible' or (basis == 'source_report' and bool((event.get('source_reference') or '').strip()))


def evidence_label(event):
    return EVIDENCE_LABELS.get(event.get('evidence_basis'), EVIDENCE_LABELS['unknown'])


def evidence_issue(event):
    if event['class_id'] in CAUSE_CATEGORIES and not attributed_evidence(event):
        return 'Confirm visible support or cite a source for this cause/condition label.'
    return None

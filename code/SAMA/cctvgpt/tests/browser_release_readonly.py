"""Verify the deployed localhost build without changing project records or running CUDA."""
import hashlib
import json
from pathlib import Path
import sqlite3

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / 'reports/shaheen/final_delivery_20261201'
BASE = 'http://127.0.0.1:8787'
TABLES = ('analyses', 'detections', 'messages', 'dialogue_reviews', 'reports', 'jobs')


def snapshot():
    path = ROOT / 'cctvgpt/var/cctvgpt.sqlite3'
    with sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True) as connection:
        result = {}
        for table in TABLES:
            rows = connection.execute('SELECT * FROM ' + table + ' ORDER BY 1').fetchall()
            digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            result[table] = dict(count=len(rows), sha256=digest)
        return result


def run():
    before = snapshot()
    assert before == json.loads((OUT / 'before_deploy.json').read_text())['tables']
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True,
            args=['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'])
        context = browser.new_context(viewport=dict(width=1440, height=1050))
        token = context.request.get(BASE + '/api/session').json()['csrf']
        login = context.request.post(BASE + '/api/login', data=dict(email='demo', password='DemoCCTV2026!'),
            headers={'X-CSRF-Token': token})
        assert login.ok
        session = context.request.get(BASE + '/api/session').json()
        assert session['config']['supplied_reference_chat']
        system = context.request.get(BASE + '/api/system').json()
        v6 = next(row for row in system['models'] if row['id'] == 'sama-8b-shaheen-v6')
        assert v6['testable'] and not v6['ready']
        assert system['finetuning']['state'] == 'completed' and system['active_job'] is None
        assert system['gpu']['physical_gpu'] == 1 and system['gpu']['power_limit_w'] <= 200
        assert system['gpu']['cooling_ready']
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(BASE + '/#/assistant', wait_until='networkidle')
        expect(page.locator('#upload-model')).to_have_value('sama-8b')
        page.goto(BASE + '/#/assistant?analysis=AN8-001-004', wait_until='networkidle')
        expect(page.locator('#chat-answer-mode')).to_have_value('model')
        expect(page.locator('#supplied-reference')).to_be_visible()
        reference = context.request.get(BASE + '/api/analyses/AN8-001-004').json()['supplied_reference']
        assert reference['available'] and reference['match_method'] == 'exact_video_sha256'
        assert reference['class_id'] == 'SDP-01' and not reference['model_prediction']
        page.screenshot(path=str(OUT / 'deployed-assistant.png'), full_page=True)
        page.goto(BASE + '/#/analysis/AN8-001-004', wait_until='networkidle')
        expect(page.locator('#exact-frame-number')).to_be_visible()
        page.locator('#exact-frame-number').fill(str(reference['start_frame']))
        page.locator('[data-action=inspect-frame]').click()
        expect(page.locator('#exact-frame-caption')).to_contain_text(str(reference['start_frame']), timeout=30000)
        assert page.locator('#exact-frame-image').evaluate('i=>i.complete&&i.naturalWidth>0')
        response = context.request.get(BASE + '/media/AN8-001-004/frame?frame=' + str(reference['start_frame']) + '&masks=1&ids=1')
        assert response.ok and response.headers['content-type'].startswith('image/')
        page.screenshot(path=str(OUT / 'deployed-source-evidence.png'), full_page=True)
        page.goto(BASE + '/#/about', wait_until='networkidle')
        expect(page.locator('#model-evaluation-summary')).to_be_visible()
        assert 'Stopped; resume required' not in page.locator('body').inner_text()
        overview = context.request.get(BASE + '/model-evaluation/overview')
        assert overview.ok and '31.7%' in overview.text()
        assert 'not independent deployment accuracy' in overview.text()
        assert not errors, errors
        browser.close()
    after = snapshot()
    assert before == after, 'Project records changed during deployment verification.'
    result = dict(passed=True, production_workspace=True, browser_errors=errors,
        project_tables_unchanged=True, model_jobs_started=0, supplied_reference_enabled=True,
        default_upload_model='sama-8b', v6_research_only=True, training_state='completed',
        exact_source_frame=reference['start_frame'], gpu=system['gpu'], tables=after)
    (OUT / 'live_acceptance.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PASS: deployed build, reference lookup control, source evidence, V6 research gate and metrics; project records unchanged; no GPU jobs.')


if __name__ == '__main__':
    run()

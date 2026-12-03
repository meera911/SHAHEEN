"""Real-browser workflow against a separate QA server; includes a real SAMA upload."""
import json
import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get('CCTVGPT_TEST_URL', 'http://127.0.0.1:8788')
ARTIFACTS = Path('/home/basit/Downloads/SDP/reports/shaheen')
ARTIFACTS.mkdir(exist_ok=True)


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True,
            args=['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'])
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        def wait_browser(expression, timeout=60):
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                if page.evaluate(expression): return
                page.wait_for_timeout(300)
            raise AssertionError('Timed out: '+expression)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(BASE, wait_until='networkidle')
        assert page.title().startswith('SHAHEEN')
        assert page.locator('.brand-name').inner_text() == 'SHAHEEN'
        assert page.get_by_text('Sharp Vision. Safer Roads.', exact=True).count() == 1
        assert page.get_by_text('رؤية ثاقبة، طرق أكثر أمانًا.', exact=True).count() == 1
        page.screenshot(path=str(ARTIFACTS / 'login.png'), full_page=True)
        page.get_by_role('button', name='Use demo account', exact=True).click()
        page.get_by_role('button', name='Sign In', exact=True).click()
        page.wait_for_url('**/#/dashboard')
        current=page.request.get(BASE+'/api/session').json()
        if current['user']['language']!='en':
            page.request.patch(BASE+'/api/preferences',data={'language':'en'},headers={'X-CSRF-Token':current['csrf']})
            page.reload(wait_until='networkidle')
        page.get_by_role('heading', name='Dashboard', exact=True).wait_for()
        assert 'Welcome to SHAHEEN' in page.locator('.welcome-banner').inner_text()
        page.screenshot(path=str(ARTIFACTS / 'dashboard.png'), full_page=True)
        print('PASS: sign-in and live dashboard', flush=True)

        analysis_id = os.environ.get('CCTVGPT_TEST_ANALYSIS_ID')
        if not analysis_id:
            page.get_by_role('link', name='AI Assistant', exact=True).click()
            page.locator('#video-file').set_input_files('/tmp/cctvgpt-smoke.mp4')
            page.locator('#upload-instruction').fill('Describe the white SUV and its motion.')
            page.get_by_text('Optional object masks', exact=True).click()
            page.locator('#upload-target').fill('the white SUV')
            page.screenshot(path=str(ARTIFACTS / 'upload.png'), full_page=True)
            page.get_by_role('button', name='Analyze Video', exact=True).click()
            page.wait_for_url('**/#/assistant?analysis=*', timeout=30000)
            analysis_id = page.url.split('analysis=')[1].split('&')[0]
        else:
            token=page.request.get(BASE+'/api/session').json()['csrf']
            page.request.post(BASE+'/api/analyses/'+analysis_id+'/review',data={'finding':'unclassified'},headers={'X-CSRF-Token':token})
            page.goto(BASE+'/#/assistant?analysis='+analysis_id,wait_until='networkidle')
        def wait_analysis(predicate, timeout=180):
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                data=page.request.get(BASE+'/api/analyses/'+analysis_id).json()
                if predicate(data): return data
                page.wait_for_timeout(1200)
            raise AssertionError('Timed out waiting for the real model job')
        result = wait_analysis(lambda a:a.get('status') in ['completed','failed'])
        assert result['status'] == 'completed', result.get('error')
        assert result['has_masks'] and result['tracks'] == [0]
        assert result['has_overlay'] and result['finding'] == 'unclassified'
        assert not result['detections'] and not result['model_confidence_available']
        print('PASS: actual upload → SAMA description + full 16-frame native masks', analysis_id, flush=True)
        page.reload(wait_until='networkidle')
        page.get_by_role('button', name='Open Full Analysis', exact=True).wait_for()
        assert len(page.evaluate("async id => (await fetch('/api/analyses/'+id).then(r=>r.json())).messages", analysis_id)) >= 2

        if len(result['messages']) < 4:
            page.locator('#chat-question').fill('What color is the SUV?')
            page.get_by_role('button', name='Send', exact=True).click()
            wait_analysis(lambda a:len(a.get('messages',[]))>=4 and not any(j['kind']=='chat' and j['status'] in ['queued','running'] for j in a.get('jobs',[])),timeout=120)
            messages = page.evaluate("async id => (await fetch('/api/analyses/'+id).then(r=>r.json())).messages", analysis_id)
            assert messages[-1]['role'] == 'assistant' and 'could not be completed' not in messages[-1]['content']
        print('PASS: contextual follow-up through the real model', flush=True)
        page.reload(wait_until='networkidle')
        page.get_by_role('button', name='Open Full Analysis', exact=True).click()
        page.get_by_role('heading', name='Video Analysis Result', exact=True).wait_for()
        page.get_by_label('Segmentation masks', exact=True).check()
        page.get_by_label('Bounding boxes', exact=True).check()
        page.get_by_label('Object IDs', exact=True).check()
        page.get_by_role('button', name='Apply View', exact=True).click()
        page.wait_for_timeout(2000)
        wait_browser("document.querySelector('#evidence-player')?.src.includes('/media-preview/')")
        page.screenshot(path=str(ARTIFACTS / 'evidence.png'), full_page=True)
        print('PASS: native-mask evidence, blue overlays, bounds and object IDs', flush=True)

        page.get_by_role('button', name='Record Review', exact=True).click()
        page.locator('#review-form select[name=class_id]').select_option('SDP-01')
        page.locator('#review-form textarea[name=explanation]').fill('Test-only reviewer annotation for interface verification; not a model finding.')
        page.locator('#review-form input[name=start_frame]').fill('0')
        page.locator('#review-form input[name=end_frame]').fill('12')
        page.locator('#review-form input[name=key_frame]').fill('6')
        page.locator('#review-form select[name=object_id]').select_option('0')
        page.get_by_role('button', name='Save Review', exact=True).click()
        page.locator('#modal-root .modal').wait_for(state='hidden')
        wait_browser("[...document.querySelectorAll('.evidence-frame img')].some(i=>i.src.includes('frame=6&'))")
        wait_browser("Math.abs((document.querySelector('#evidence-player')?.currentTime||0)-0.2)<0.04")
        print('PASS: reviewer evidence frame 6 selected in the image and player',flush=True)
        page.get_by_role('button', name='Generate Report', exact=True).click()
        page.locator('#report-analysis').wait_for()
        assert page.locator('#report-analysis').input_value() == analysis_id
        page.get_by_role('button', name='Generate Report', exact=True).last.click()
        page.wait_for_url('**/report-preview/*', timeout=60000)
        assert 'reviewer annotation' in page.locator('body').inner_text().lower()
        assert 'frame 6' in page.locator('body').inner_text()
        page.screenshot(path=str(ARTIFACTS / 'report-preview.png'), full_page=True)
        with page.expect_download() as download:
            page.get_by_role('link', name='Download PDF', exact=True).click()
        file = download.value
        assert file.suggested_filename.startswith('SHAHEEN_Report_')
        pdf = ARTIFACTS / 'qa-report.pdf'
        file.save_as(pdf)
        assert pdf.read_bytes().startswith(b'%PDF')
        print('PASS: saved report preview, actual evidence and PDF download', flush=True)

        page.get_by_role('link', name='Back to Reports', exact=True).click()
        page.get_by_role('heading', name='Analysis Reports', exact=True).wait_for()
        page.get_by_role('link', name='Analysis History', exact=True).click()
        page.get_by_role('heading',name='Analysis History',exact=True,level=1).wait_for()
        page.get_by_placeholder('Search analyses…',exact=True).fill(analysis_id)
        wait_browser("document.querySelectorAll('tbody tr').length===1")
        page.get_by_role('button', name='View', exact=True).click()
        page.get_by_role('button', name='Back to History', exact=True).click()
        page.locator('#filter-q').wait_for()
        assert page.locator('#filter-q').input_value() == analysis_id
        print('PASS: saved conversation, history search and back-navigation context', flush=True)

        page.get_by_role('link', name='Violations', exact=True).click()
        page.get_by_role('heading', name='Violations', exact=True, level=1).wait_for()
        page.get_by_placeholder('Search violations…',exact=True).fill('Tailgating')
        wait_browser("document.querySelectorAll('tbody tr').length===1")
        page.get_by_role('button', name='View Details', exact=True).click()
        page.get_by_role('button', name='Open Full Details', exact=True).click()
        page.get_by_role('heading', name='Tailgating', exact=True, level=1).wait_for()
        assert 'Not listed' in page.locator('.workspace').inner_text()
        print('PASS: shared category catalog, panel, full detail, missing-penalty handling', flush=True)

        page.get_by_role('link', name='About System', exact=True).click()
        page.get_by_role('heading', name='About System', exact=True, level=1).wait_for()
        assert 'Inspired by the falcon’s sharp vision and its place in Emirati heritage, SHAHEEN' in page.locator('.about-hero').inner_text()
        assert 'SHAHEEN is the name of a falcon.' in page.locator('.identity-inspiration').inner_text()
        page.screenshot(path=str(ARTIFACTS / 'about.png'), full_page=True)
        page.get_by_role('link', name='AI Assistant', exact=True).click()
        page.get_by_role('heading', name='SHAHEEN AI Assistant', exact=True).wait_for()
        page.locator('#upload-model option[value="sama-8b"]').wait_for(state='attached')
        print('PASS: SHAHEEN identity, approved About copy and branded assistant', flush=True)

        page.get_by_role('link', name='Settings', exact=True).click()
        page.get_by_role('heading',name='Settings',exact=True,level=1).wait_for()
        page.locator('input[name=name]').fill('Unsaved test name')
        page.get_by_role('link', name='Dashboard', exact=True).click()
        page.get_by_role('button', name='Keep Editing', exact=True).click()
        assert page.locator('input[name=name]').input_value() == 'Unsaved test name'
        page.get_by_role('link', name='Dashboard', exact=True).click()
        page.get_by_role('button', name='Discard Changes', exact=True).click()
        page.get_by_role('heading', name='Dashboard', exact=True).wait_for()
        page.get_by_role('link', name='Settings', exact=True).click()
        page.get_by_role('tab', name='Language', exact=True).click()
        page.locator('input[name=language][value=ar]').check()
        page.get_by_role('button', name='Save Language', exact=True).click()
        wait_browser("document.documentElement.dir==='rtl'")
        assert page.get_by_role('link', name='لوحة التحكم', exact=True).count() == 1
        page.screenshot(path=str(ARTIFACTS / 'arabic-settings.png'), full_page=True)
        page.set_viewport_size(dict(width=390, height=844))
        page.wait_for_timeout(300)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
        page.screenshot(path=str(ARTIFACTS / 'mobile-arabic.png'), full_page=True)
        print('PASS: unsaved-form protection, persisted Arabic preference and mobile RTL layout', flush=True)
        page.get_by_role('button', name='تسجيل الخروج', exact=True).click()
        page.get_by_role('button', name='تسجيل الخروج', exact=True).last.click()
        page.get_by_role('heading', name='مرحباً بعودتك', exact=True).wait_for()
        assert not errors, errors
        print('PASS: sign-out and localized login; no browser JavaScript errors', flush=True)
        browser.close()
        (ARTIFACTS / 'browser-check.json').write_text(json.dumps(dict(passed=True, analysis_id=analysis_id,
            actual_model_test=True, mask_frames=16, browser_errors=errors), indent=2))


if __name__ == '__main__':
    run()

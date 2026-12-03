"""Inspect actual candidate outputs in the main app; no fabricated event and no new GPU job."""
import json
import os
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8787'
ARTIFACTS=Path('/home/basit/Downloads/SDP/reports/shaheen')
CANDIDATE=os.environ.get('CCTVGPT_TEST_RESEARCH_MODEL','sama-8b-shaheen')
PREFIX='v4-' if CANDIDATE.endswith('-v4') else ''


def main():
    example=json.loads((ARTIFACTS/('v4_research_example.json' if PREFIX else 'research_example.json')).read_text());identifier=example['analysis_id']
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        page=browser.new_page(viewport=dict(width=1440,height=1000));errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(BASE,wait_until='networkidle');page.get_by_role('button',name='Use demo account',exact=True).click()
        page.get_by_role('button',name='Sign In',exact=True).click();page.wait_for_url('**/#/dashboard')
        system=page.request.get(BASE+'/api/system').json();candidate=next(model for model in system['models'] if model['id']==CANDIDATE)
        assert candidate['testable'] and not candidate['ready']
        page.goto(BASE+'/#/assistant',wait_until='networkidle')
        assert page.locator('#upload-model').input_value()=='sama-4b'
        assert not page.locator(f'#upload-model option[value="{CANDIDATE}"]').is_disabled()
        if PREFIX:
            page.locator('#upload-model').select_option(CANDIDATE)
            assert 'development-validation' in page.locator('#model-status').inner_text()
            assert 'unsupported violations' in page.locator('#model-status').inner_text()
            page.get_by_role('link',name='Analysis History',exact=True).click()
            page.get_by_role('button',name='Discard Changes',exact=True).click()
            page.get_by_role('heading',name='Analysis History',exact=True,level=1).wait_for()
        page.goto(BASE+'/#/analysis/'+identifier,wait_until='networkidle')
        page.get_by_role('heading',name='Video Analysis Result',exact=True).wait_for()
        with page.expect_popup() as popup:page.get_by_role('link',name='View development results' if PREFIX else 'View test results',exact=True).click()
        report_page=popup.value;report_page.wait_for_load_state('networkidle')
        assert ('Conversational grounding review' if PREFIX else 'Quality review failed.') in report_page.locator('body').inner_text()
        if PREFIX:
            assert report_page.locator('img').count()==6
            assert report_page.locator('img').evaluate_all('images=>images.every(image=>image.complete&&image.naturalWidth>0)')
            report_page.screenshot(path=str(ARTIFACTS/'v4-evaluation-page.png'))
        report_page.close()
        actual=page.request.get(BASE+'/api/analyses/'+identifier).json()
        assert actual['frame_count']==16 and actual['has_masks'] and actual['has_overlay']
        assert actual['finding']=='unclassified' and not actual['detections']
        assert actual['class_predictions_available'] and not actual['model_confidence_available']
        assert actual['adapter_sha256']==example['adapter_sha256']
        page.get_by_role('button',name='Review suggestion',exact=True).click()
        assert page.locator('#review-form select[name=class_id]').input_value()==actual['model_suggestion']['class_id']
        for field in ['start_frame','end_frame','key_frame']:
            assert page.locator('#review-form input[name='+field+']').input_value()==''
        page.get_by_role('button',name='Cancel',exact=True).click()
        page.get_by_label('Segmentation masks',exact=True).check();page.get_by_label('Bounding boxes',exact=True).check()
        page.get_by_role('button',name='Apply View',exact=True).click()
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            if page.locator('#evidence-player').get_attribute('src').startswith('/media-preview/'):break
            page.wait_for_timeout(400)
        else:raise AssertionError('The CPU evidence preview did not complete.')
        page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(200)
        page.screenshot(path=str(ARTIFACTS/(PREFIX+'actual-candidate.png')),full_page=True)
        previous=ARTIFACTS/(PREFIX+'actual-candidate-qa.json')
        prior=json.loads(previous.read_text()) if previous.exists() else {}
        if prior.get('analysis_id')==identifier and page.request.get(BASE+'/api/reports/'+prior['report_id']).ok:
            report_id=prior['report_id'];page.goto(BASE+'/report-preview/'+report_id,wait_until='networkidle')
        else:
            page.get_by_role('button',name='Generate Report',exact=True).click()
            page.locator('#report-analysis').wait_for()
            page.get_by_role('button',name='Generate Report',exact=True).last.click()
            page.wait_for_url('**/report-preview/*',timeout=60000)
            report_id=page.url.rsplit('/',1)[-1]
        with page.expect_download() as download:page.get_by_role('link',name='Download PDF',exact=True).click()
        download.value.save_as(ARTIFACTS/(PREFIX+'actual-candidate-report.pdf'))
        assert (ARTIFACTS/(PREFIX+'actual-candidate-report.pdf')).read_bytes().startswith(b'%PDF')
        unchanged=page.request.get(BASE+'/api/analyses/'+identifier).json()
        assert unchanged['finding']=='unclassified' and not unchanged['detections']
        assert not errors,errors
        previous.write_text(json.dumps(dict(passed=True,actual_model_output=True,model_key=CANDIDATE,
            analysis_id=identifier,report_id=report_id,source_frames=16,native_masks=16,
            category_suggestion=actual['model_suggestion'],reviewer_events_created=0,
            new_gpu_jobs_started=0,browser_errors=errors),indent=2)+'\n')
        browser.close();print('PASS: real candidate suggestion, native masks, CPU preview and actual report; no event fabricated.')


if __name__=='__main__':main()

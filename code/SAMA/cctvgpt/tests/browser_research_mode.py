"""Browser-only candidate fixture: explicit research mode, without submitting a GPU job."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8788'
CANDIDATE=os.environ.get('CCTVGPT_TEST_RESEARCH_MODEL','sama-8b-shaheen')
ANALYSIS='AN8-001-004'


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        page=browser.new_page();errors=[];requests=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        def availability(route):
            response=route.fetch();value=response.json()
            model=next((model for model in value['models'] if model['id']==CANDIDATE),None)
            if model is None:model=dict(id=CANDIDATE);value['models'].append(model)
            model.update(ready=False,testable=True,experimental=True,label='QA ONLY experimental candidate',
                evaluation_scope='development_validation' if CANDIDATE.endswith('-v4') else 'fresh_test',
                evaluation=dict(adapted=dict(correct=6,videos=15)) if CANDIDATE.endswith('-v4') else None)
            route.fulfill(response=response,json=value)
        def no_gpu_upload(route):
            requests.append(route.request.post_data_buffer.decode('latin1'))
            route.fulfill(status=422,content_type='application/json',body=json.dumps(dict(error='QA: no GPU job was created.')))
        def suggestion_fixture(route):
            response=route.fetch();value=response.json()
            value.update(finding='unclassified',detections=[],model_key=CANDIDATE,model_suggestion=dict(class_id='SDP-01',name_en='Sudden vehicle swerving',
                suggested_finding='potential',source='experimental_model',event_interval_available=False,confidence=None))
            route.fulfill(response=response,json=value)
        page.route('**/api/system',availability)
        page.route('**/api/upload',no_gpu_upload)
        page.goto(BASE,wait_until='networkidle')
        page.get_by_role('button',name='Use demo account',exact=True).click()
        page.get_by_role('button',name='Sign In',exact=True).click();page.wait_for_url('**/#/dashboard')
        session=page.request.get(BASE+'/api/session').json()
        page.request.patch(BASE+'/api/preferences',data=dict(language='en'),headers={'X-CSRF-Token':session['csrf']})
        page.goto(BASE+'/#/assistant',wait_until='networkidle');page.reload(wait_until='networkidle')
        option=page.locator(f'#upload-model option[value="{CANDIDATE}"]')
        assert not option.is_disabled()
        page.locator('#upload-model').select_option(CANDIDATE)
        assert 'not approved for normal use' in page.locator('#model-status').inner_text()
        if CANDIDATE.endswith('-v4'):assert 'development-validation' in page.locator('#model-status').inner_text()
        source=next(path for path in Path('/home/basit/Downloads/SDP/SDP-Dataset').glob('5. 16.*') if path.suffix.lower() in ['.mp4','.mov','.avi'])
        page.locator('#video-file').set_input_files(str(source))
        page.get_by_role('button',name='Analyze Video',exact=True).click()
        page.locator('.error-box').filter(has_text='QA: no GPU job was created.').wait_for()
        assert requests and 'name="experimental_test"\r\n\r\n1' in requests[0]
        assert 'name="model"\r\n\r\n'+CANDIDATE+'\r\n' in requests[0]
        page.get_by_role('link',name='Analysis History',exact=True).click()
        page.get_by_role('button',name='Discard Changes',exact=True).click()
        page.get_by_role('heading',name='Analysis History',exact=True,level=1).wait_for()
        page.route('**/api/analyses/'+ANALYSIS,suggestion_fixture)
        page.goto(BASE+'/#/analysis/'+ANALYSIS,wait_until='networkidle')
        page.get_by_role('button',name='Review suggestion',exact=True).click()
        assert page.locator('#review-form select[name=class_id]').input_value()=='SDP-01'
        assert page.locator('#review-form input[name=key_frame]').input_value()==''
        assert page.locator('#review-form input[name=start_frame]').input_value()==''
        page.get_by_role('button',name='Cancel',exact=True).click()
        assert not errors,errors
        filename='v4-research-mode-qa.json' if CANDIDATE.endswith('-v4') else 'research-mode-qa.json'
        Path('/home/basit/Downloads/SDP/reports/shaheen',filename).write_text(json.dumps(dict(passed=True,model_key=CANDIDATE,
            fixture_only=True,candidate_availability_mocked=True,real_gpu_jobs_started=0,browser_errors=errors),indent=2)+'\n')
        browser.close();print('PASS: explicit research test choice and upload flag; fixture only, no GPU job.')


if __name__=='__main__':main()

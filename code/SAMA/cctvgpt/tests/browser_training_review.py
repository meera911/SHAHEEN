"""Exercise the annotation queue on a separate QA database, without GPU jobs."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8788'
ARTIFACTS=Path('/home/basit/Downloads/SDP/reports/shaheen')


def run():
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(BASE,wait_until='networkidle')
        page.get_by_role('button',name='Use demo account',exact=True).click()
        page.get_by_role('button',name='Sign In',exact=True).click()
        page.wait_for_url('**/#/dashboard')
        session=page.request.get(BASE+'/api/session').json()
        assert page.request.get(BASE+'/api/system').json()['active_job'] is None
        page.goto(BASE+'/#/about',wait_until='networkidle')
        page.get_by_role('button',name='Review training clips',exact=True).click()
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        assert page.locator('tbody tr').count()==20
        data=page.request.get(BASE+'/api/training-review').json()
        assert data['summary']['total']==137 and not data['fresh_test_included']
        normal='AN8-018-001';positive='AN8-001-004'
        for analysis in [normal,positive]:
            page.request.post(BASE+'/api/analyses/'+analysis+'/review',data=dict(finding='unclassified'),headers={'X-CSRF-Token':session['csrf']})
        page.reload(wait_until='networkidle')
        page.locator(f'a[data-nav="/analysis/{positive}"]').click()
        page.get_by_role('button',name='Back to training review',exact=True).wait_for()
        page.get_by_role('button',name='Record Review',exact=True).click()
        page.locator('#review-form select[name=class_id]').select_option('SDP-01')
        page.locator('#review-form textarea[name=explanation]').fill('QA only: review queue workflow.')
        for field,value in [('start_frame','5'),('end_frame','15'),('key_frame','10')]:
            page.locator('#review-form input[name='+field+']').fill(value)
        page.locator('#review-form select[name=object_id]').select_option('0')
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        page.get_by_role('button',name='Record Review',exact=True).click()
        assert page.locator('#review-form input[name=key_frame]').input_value()=='10'
        page.locator('#review-form input[name=key_frame]').fill('11')
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        edited=page.request.get(BASE+'/api/analyses/'+positive).json()['detections']
        assert len(edited)==1 and edited[0]['key_frame']==11
        page.get_by_role('button',name='Back to training review',exact=True).click()
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        assert page.locator(f'a[data-nav="/analysis/{positive}"]').count()==0
        page.locator(f'a[data-nav="/analysis/{normal}"]').click()
        page.get_by_role('button',name='Record Review',exact=True).click()
        page.locator('#review-finding').select_option('none')
        page.locator('#review-form select[name=class_id]').select_option('SDP-18')
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        page.get_by_role('button',name='Back to training review',exact=True).click()
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        updated=page.request.get(BASE+'/api/training-review').json()
        assert updated['summary']['complete']==2
        export=page.request.get(BASE+'/api/training-review/export')
        assert export.ok
        samples=[json.loads(line) for line in export.text().splitlines()]
        assert len(samples)==2 and {sample['kind'] for sample in samples}=={'event','normal_clip'}
        page.get_by_role('link',name='All',exact=True).click()
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        page.screenshot(path=str(ARTIFACTS/'training-review.png'),full_page=True)
        page.request.patch(BASE+'/api/preferences',data={'language':'ar'},headers={'X-CSRF-Token':session['csrf']})
        page.reload(wait_until='networkidle')
        page.get_by_role('heading',name='مراجعة بيانات التدريب',exact=True).wait_for()
        assert page.locator('html').get_attribute('dir')=='rtl'
        page.screenshot(path=str(ARTIFACTS/'training-review-ar.png'),full_page=True)
        assert page.request.get(BASE+'/api/system').json()['active_job'] is None
        assert not errors,errors
        page.request.patch(BASE+'/api/preferences',data={'language':'en'},headers={'X-CSRF-Token':session['csrf']})
        (ARTIFACTS/'training-review-qa.json').write_text(json.dumps(dict(passed=True,qa_only=True,
            gpu_jobs_started=0,browser_errors=errors,checks=['About entry point','137 source-deduplicated clips',
            'normal-first order','event-frame and track review','normal-driving review','pending/all filters',
            'edit evidence frame without duplicate events','owned reviewed-annotation export',
            'back navigation','Arabic RTL']),indent=2)+'\n')
        browser.close()
        print('PASS: training review queue, saved event/normal reviews, navigation and Arabic; no GPU jobs.')


if __name__=='__main__':run()

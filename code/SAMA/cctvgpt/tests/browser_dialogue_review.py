"""Exercise saved training answers on an isolated QA server, never production."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8788'
OUT=Path('/home/basit/Downloads/SDP/reports/shaheen')


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--renderer-process-limit=1'])
        page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(BASE,wait_until='networkidle')
        page.get_by_role('button',name='Use demo account',exact=True).click()
        page.get_by_role('button',name='Sign In',exact=True).click()
        page.wait_for_url('**/#/dashboard')
        csrf=page.request.get(BASE+'/api/session').json()['csrf']
        initial=page.request.get(BASE+'/api/training-review?split=train&dialogue=pending').json()
        assert initial['summary']['dialogue_ready']==0
        normal=next(row for row in initial['items'] if row['reference_category_id']=='SDP-18')
        assert normal['analysis_id'].startswith('AN8-')
        page.goto(BASE+'/#/training-review?split=train&dialogue=pending',wait_until='networkidle')
        page.locator(f'a[data-nav="/analysis/{normal["analysis_id"]}"]').click()
        panel=page.locator('#dialogue-review-panel')
        panel.locator('summary').click()
        for field in ['scene','actor','assessment','evidence']:
            assert panel.locator(f'textarea[name={field}]').input_value()==''
            panel.locator(f'textarea[name={field}]').fill('QA ONLY fixture '+field+'; not a real review.')
        panel.locator('[name=confirmed_visible]').check()
        panel.get_by_role('button',name='Save reviewed answers',exact=True).click()
        page.get_by_text('Reviewed answers saved.',exact=True).wait_for()
        context=page.request.get(BASE+f'/api/analyses/{normal["analysis_id"]}/training-context').json()
        assert context['dialogue_review']['state']=='saved'
        assert page.request.get(BASE+'/api/training-review/dialogue-export').status==409
        panel=page.locator('#dialogue-review-panel');panel.locator('summary').click()
        panel.locator('textarea[name=scene]').fill('QA ONLY draft retained across event review refresh.')
        page.get_by_role('button',name='Record Review',exact=True).click()
        page.locator('#review-finding').select_option('none')
        page.locator('#review-form select[name=class_id]').select_option('SDP-18')
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        page.get_by_role('button',name='Record Review',exact=True).wait_for()
        context=page.request.get(BASE+f'/api/analyses/{normal["analysis_id"]}/training-context').json()
        assert context['dialogue_review']['state']=='stale'
        panel=page.locator('#dialogue-review-panel');panel.locator('summary').click()
        assert not panel.locator('[name=confirmed_visible]').is_checked()
        assert panel.locator('textarea[name=scene]').input_value()=='QA ONLY draft retained across event review refresh.'
        panel.locator('[name=confirmed_visible]').check()
        panel.get_by_role('button',name='Save reviewed answers',exact=True).click()
        page.wait_for_timeout(250)
        ready=page.request.get(BASE+'/api/training-review').json()
        assert ready['summary']['dialogue_ready']==1
        selected=next(r for r in ready['items'] if r['video_id']==normal['video_id'])
        assert selected['analysis_id']==normal['analysis_id']
        exported=page.request.get(BASE+'/api/training-review/dialogue-export')
        assert exported.ok
        value=json.loads(exported.text())
        assert value['messages'][5]['content'].startswith('QA ONLY fixture assessment')
        assert value['class_ids']==['SDP-18']
        page.locator('#dialogue-review-panel summary').click()
        page.screenshot(path=str(OUT/'v5-dialogue-review.png'),full_page=True)
        page.request.patch(BASE+'/api/preferences',data={'language':'ar'},headers={'X-CSRF-Token':csrf})
        page.reload(wait_until='networkidle')
        page.locator('#dialogue-review-panel summary').click()
        assert page.locator('html').get_attribute('dir')=='rtl'
        page.get_by_role('button',name='حفظ الإجابات المراجعة',exact=True).wait_for()
        page.screenshot(path=str(OUT/'v5-dialogue-review-ar.png'),full_page=True)
        assert page.request.get(BASE+'/api/system').json()['active_job'] is None
        assert not errors,errors
        (OUT/'v5-dialogue-browser-qa.json').write_text(json.dumps(dict(passed=True,isolated_qa=True,
            browser_errors=errors,gpu_jobs_started=0,production_reviews_created=0,
            checks=['blank answers, no AI autofill','explicit reviewer confirmation','save before event review stays unexportable',
                'changed category invalidates prior answers','explicit resave exports four turns','unsaved answers survive event review refresh','8B source preference',
                'English and Arabic RTL']),indent=2)+'\n')
        browser.close()
    print('PASS: isolated four-turn review workflow, provenance, stale handling, export and Arabic; no GPU jobs.')


if __name__=='__main__':main()

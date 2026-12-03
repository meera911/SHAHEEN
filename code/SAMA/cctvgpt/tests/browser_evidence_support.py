"""Exercise exact source frames, evidence attribution and grounded chat without CUDA."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

BASE='http://127.0.0.1:8788'
OUT=Path('/home/basit/Downloads/SDP/reports/shaheen')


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
        session=page.request.get(BASE+'/api/session').json();headers={'X-CSRF-Token':session['csrf']}
        analysis='AN8-002-001'
        page.request.post(BASE+'/api/analyses/'+analysis+'/review',data={'finding':'unclassified'},headers=headers)
        page.goto(BASE+'/#/training-review?pending=1&evidence=flagged',wait_until='networkidle')
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        page.locator(f'a[data-nav="/analysis/{analysis}"]').click()
        expect(page.locator('#training-context')).to_contain_text('source of this cause/condition label is unknown')
        for frame,mark in [(5,'Mark Event Start'),(15,'Mark Event End'),(10,'Mark Evidence Frame')]:
            page.locator('#exact-frame-number').fill(str(frame))
            page.get_by_role('button',name='Load exact frame',exact=True).click()
            expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame '+str(frame),timeout=30000)
            assert page.locator('#exact-frame-image').evaluate('(image)=>image.complete&&image.naturalWidth>0')
            page.get_by_role('button',name=mark,exact=True).click()
        page.locator('#review-form select[name=class_id]').select_option('SDP-02')
        page.locator('#review-form textarea[name=explanation]').fill('QA only: attribution workflow, not a real review.')
        page.locator('#review-form select[name=object_id]').select_option('0')
        assert page.locator('#review-evidence-basis').input_value()=='unknown'
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        assert page.request.get(BASE+'/api/training-review').json()['summary']['partial']==1
        page.get_by_role('button',name='Record Review',exact=True).click()
        assert page.locator('#review-form input[name=key_frame]').input_value()=='10'
        page.locator('#review-evidence-basis').select_option('source_report')
        page.get_by_role('button',name='Save Review',exact=True).click()
        expect(page.locator('#modal-error')).to_contain_text('Cite the report')
        reference='QA fixture source R-123; no real police record supplied.'
        page.locator('#review-source-field textarea').fill(reference)
        page.get_by_role('button',name='Save Review',exact=True).click()
        page.locator('#review-form').wait_for(state='detached')
        saved=page.request.get(BASE+'/api/analyses/'+analysis).json()['detections']
        assert len(saved)==1 and saved[0]['evidence_basis']=='source_report'
        assert saved[0]['key_frame']==10 and saved[0]['source_reference']==reference
        page.locator('#exact-frame-number').fill('10')
        page.get_by_role('button',name='Load exact frame',exact=True).click()
        expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame 10')
        page.get_by_role('button',name='Next frame',exact=True).click()
        expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame 11')
        page.get_by_role('button',name='Previous frame',exact=True).click()
        expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame 10')
        page.screenshot(path=str(OUT/'evidence-support.png'),full_page=True)
        page.get_by_role('button',name='Ask AI Assistant',exact=True).click()
        expect(page.locator('#chat-question')).to_be_visible()
        for question,expected in [('Why was this detected?',reference),('Which exact frame?', 'Exact evidence frame: 10'),('And the fine?', 'Fine (AED):')]:
            before=page.locator('.message').count()
            page.locator('#chat-question').fill(question)
            page.get_by_role('button',name='Send',exact=True).click()
            expect(page.locator('.message')).to_have_count(before+2)
            expect(page.locator('.message .bubble').last).to_contain_text(expected)
        expect(page.locator('.message-meta').last).to_contain_text('SHAHEEN')
        page.screenshot(path=str(OUT/'grounded-chat.png'),full_page=True)
        report=page.request.post(BASE+'/api/reports',data=dict(analysis_id=analysis,options=dict(visual=False)),headers=headers)
        assert report.ok,report.text()
        page.goto(BASE+'/report-preview/'+report.json()['id'],wait_until='networkidle')
        expect(page.locator('.report-event')).to_contain_text(reference)
        with page.expect_download() as download:page.get_by_role('link',name='Download PDF',exact=True).click()
        download.value.save_as(str(OUT/'evidence-support-qa.pdf'))
        page.request.patch(BASE+'/api/preferences',data={'language':'ar'},headers=headers)
        page.goto(BASE+'/#/training-review?pending=1&evidence=flagged',wait_until='networkidle')
        page.get_by_role('heading',name='مراجعة بيانات التدريب',exact=True).wait_for()
        assert page.locator('html').get_attribute('dir')=='rtl'
        page.screenshot(path=str(OUT/'evidence-support-ar.png'),full_page=True)
        page.request.patch(BASE+'/api/preferences',data={'language':'en'},headers=headers)
        assert page.request.get(BASE+'/api/system').json()['active_job'] is None
        assert not errors,errors
        summary=dict(passed=True,qa_only=True,gpu_jobs_started=0,browser_errors=errors,
            checks=['flagged annotation queue','unknown cause source warning','exact decoded source frame inspector',
            'one-frame navigation','mark start/end/key frame','partial cause annotation',
            'external source required','edit preserves attribution','grounded multi-turn chat',
            'catalog lookup','report/PDF attribution','Arabic RTL'])
        (OUT/'evidence-support-qa.json').write_text(json.dumps(summary,indent=2)+'\n')
        browser.close();print('PASS: evidence attribution, exact source frames, grounded chat, reports and Arabic; no GPU jobs.')


if __name__=='__main__':run()

"""Full release acceptance on an isolated database; actual one-GPU model jobs."""
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright,expect

BASE='http://127.0.0.1:8788'
OUT=Path('/home/basit/Downloads/SDP/reports/shaheen/final_delivery_20261201')


def run(reuse_analysis=None):
    assert BASE.endswith(':8788')
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        context=browser.new_context(viewport=dict(width=1440,height=1050));page=context.new_page();errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        def get(path):
            response=context.request.get(BASE+path);assert response.ok,response.text();return response.json()
        def wait_model(identifier,minimum_messages=0):
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                value=get('/api/analyses/'+identifier)
                if value['status']=='failed':raise AssertionError(value['error'])
                if value['status']=='completed' and len(value['messages'])>=minimum_messages and not any(j['status'] in ('running','queued') for j in value['jobs']):return value
                page.wait_for_timeout(1200)
            raise AssertionError('Timed out waiting for the bounded model job.')
        try:
            token=get('/api/session')['csrf']
            login=context.request.post(BASE+'/api/login',data=dict(email='demo',password='DemoCCTV2026!'),headers={'X-CSRF-Token':token})
            assert login.ok;headers={'X-CSRF-Token':login.json()['csrf']}
            context.request.patch(BASE+'/api/preferences',data=dict(language='en'),headers=headers)
            page.goto(BASE+'/#/dashboard',wait_until='networkidle')
            expect(page.get_by_role('heading',name='Dashboard',exact=True)).to_be_visible()
            system=get('/api/system');v6=next(m for m in system['models'] if m['id']=='sama-8b-shaheen-v6')
            assert v6['testable'] and not v6['ready'];assert system['finetuning']['state']=='completed'
            known='AN8-001-004'
            if reuse_analysis:
                # Continue UI acceptance after the already-completed real GPU checks.
                identifier=reuse_analysis;result=wait_model(identifier,4)
                assert result['model_key']=='sama-8b-shaheen-v6' and result['experimental_test']
                assert result['frame_count']==16 and result['has_masks'] and result['has_overlay']
                assert result['tracks']==[0] and not result['detections'] and result['finding']=='unclassified'
                generations=[m.get('generation') or {} for m in result['messages'] if m['role']=='assistant']
                assert len(generations)>=2 and all(g['engine']=='SAMA' and not g['cached_response'] for g in generations[-2:])
                assert generations[-1]['history_messages_used']>=2
                known_result=get('/api/analyses/'+known)
                real=[m['generation'] for m in known_result['messages'] if (m.get('generation') or {}).get('engine')=='SAMA'][-1]
                reference_ids=[m['id'] for m in known_result['messages'] if (m.get('generation') or {}).get('engine')=='supplied_reference_lookup']
                assert reference_ids and not set(reference_ids)&set(real['history_message_ids'])
                assert not real['cached_response']
                page.goto(BASE+'/#/assistant?analysis='+identifier,wait_until='networkidle')
                expect(page.get_by_role('button',name='Open Full Analysis',exact=True)).to_be_visible()
                print('PASS: reused completed real GPU jobs; continuing remaining interface checks.',flush=True)
            else:
                known='AN8-001-004';page.goto(BASE+'/#/assistant?analysis='+known,wait_until='networkidle')
                expect(page.locator('#supplied-reference')).to_be_visible()
                assert page.locator('#chat-answer-mode').input_value()=='model'
                page.locator('#chat-answer-mode').select_option('supplied_reference')
                before_jobs=get('/api/analyses/'+known)['jobs'];reference_ids=[]
                for question,expected in [('What is the violation type?','Sudden vehicle swerving'),('And the fine?','1000'),('When does it occur?','12.800')]:
                    previous=len(get('/api/analyses/'+known)['messages'])
                    page.locator('#chat-question').fill(question);page.get_by_role('button',name='Send',exact=True).click()
                    expect(page.locator('.message')).to_have_count(previous+2)
                    expect(page.locator('.message .bubble').last).to_contain_text(expected)
                    expect(page.locator('.message-meta').last).to_contain_text('SHAHEEN')
                    value=get('/api/analyses/'+known);reference_ids.extend(m['id'] for m in value['messages'][-2:])
                    assert value['messages'][-1]['generation']['engine']=='supplied_reference_lookup'
                assert len(get('/api/analyses/'+known)['jobs'])==len(before_jobs)
                page.screenshot(path=str(OUT/'reference-chat.png'),full_page=True)
                page.locator('#chat-answer-mode').select_option('model')
                previous=len(get('/api/analyses/'+known)['messages'])
                page.locator('#chat-question').fill('Describe only the visible movement of the vehicles.')
                page.get_by_role('button',name='Send',exact=True).click()
                actual=wait_model(known,previous+2);generation=actual['messages'][-1]['generation']
                assert generation['engine']=='SAMA' and generation['cached_response'] is False
                assert not set(reference_ids)&set(generation['history_message_ids'])
                assert 'Supplied annotation (retrieved' not in generation['model_output']
                print('PASS: reference chat and real SAMA inference have separate histories.',flush=True)
                fixture=json.loads((OUT/'runtime_fixture.json').read_text())
                page.goto(BASE+'/#/assistant',wait_until='networkidle')
                assert page.locator('#upload-model').input_value()=='sama-8b'
                page.locator('#upload-model').select_option('sama-8b-shaheen-v6')
                expect(page.locator('#model-status')).to_contain_text('6/15')
                page.locator('#video-file').set_input_files(fixture['source'])
                page.locator('#upload-instruction').fill('Describe the white SUV and its motion.')
                page.get_by_text('Optional object masks',exact=True).click();page.locator('#upload-target').fill('the white SUV')
                page.get_by_role('button',name='Analyze Video',exact=True).click()
                page.wait_for_url('**/#/assistant?analysis=*');identifier=page.url.split('analysis=')[1].split('&')[0]
                result=wait_model(identifier,2)
                assert result['frame_count']==16 and result['has_masks'] and result['has_overlay'] and result['tracks']==[0]
                assert result['model_key']=='sama-8b-shaheen-v6' and result['experimental_test']
                assert not result['detections'] and result['finding']=='unclassified'
                page.reload(wait_until='networkidle');expect(page.get_by_text('Experimental model suggestion',exact=False).first).to_be_visible()
                page.locator('#chat-question').fill('What does the white SUV do?');page.get_by_role('button',name='Send',exact=True).click()
                result=wait_model(identifier,4);followup=result['messages'][-1]['generation']
                assert followup['history_messages_used']>=2 and followup['model_key']=='sama-8b-shaheen-v6'
            page.reload(wait_until='networkidle');page.get_by_role('button',name='Open Full Analysis',exact=True).click()
            expect(page.get_by_role('heading',name='Video Analysis Result',exact=True)).to_be_visible()
            page.locator('#exact-frame-number').fill('6');page.get_by_role('button',name='Load exact frame',exact=True).click()
            expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame 6',timeout=30000)
            assert page.locator('#exact-frame-image').evaluate('(i)=>i.complete&&i.naturalWidth>0')
            page.get_by_label('Segmentation masks',exact=True).check();page.get_by_label('Bounding boxes',exact=True).check()
            page.get_by_role('button',name='Apply View',exact=True).click()
            expect(page.locator('#evidence-player')).to_have_attribute('src',__import__('re').compile('/media-preview/'),timeout=60000)
            page.screenshot(path=str(OUT/'v6-native-result.png'),full_page=True)
            print('PASS: V6 upload, native masks, real follow-up, source frame and playable overlay.',flush=True)
            page.get_by_role('button',name='Generate Report',exact=True).click()
            expect(page.locator('#report-analysis')).to_have_value(identifier)
            page.get_by_role('button',name='Generate Report',exact=True).last.click();page.wait_for_url('**/report-preview/*',timeout=60000)
            with page.expect_download() as download:page.get_by_role('link',name='Download PDF',exact=True).click()
            download.value.save_as(str(OUT/'v6-qa-report.pdf'))
            assert (OUT/'v6-qa-report.pdf').read_bytes().startswith(b'%PDF')
            report_id=page.url.rsplit('/',1)[-1]
            page.goto(BASE+'/#/history',wait_until='networkidle')
            page.get_by_placeholder('Search analyses…',exact=True).fill(identifier)
            expect(page.locator('tbody tr')).to_have_count(1)
            page.get_by_role('button',name='View',exact=True).click();page.get_by_role('button',name='Back to History',exact=True).click()
            expect(page.locator('#filter-q')).to_have_value(identifier)
            page.goto(BASE+'/#/violations',wait_until='networkidle')
            page.get_by_placeholder('Search violations…',exact=True).fill('Sudden vehicle swerving')
            expect(page.locator('tbody tr')).to_have_count(1);page.get_by_role('button',name='View Details',exact=True).click()
            page.get_by_role('button',name='Open Full Details',exact=True).click()
            expect(page.get_by_role('heading',name='Sudden vehicle swerving',exact=True,level=1)).to_be_visible()
            assert 'fine-tuning has not been performed' not in page.locator('body').inner_text()
            page.goto(BASE+'/#/about',wait_until='networkidle');expect(page.locator('#model-evaluation-summary')).to_be_visible()
            assert 'Stopped; resume required' not in page.locator('body').inner_text()
            evaluation=context.request.get(BASE+'/model-evaluation/overview');assert evaluation.ok
            assert '31.7%' in evaluation.text() and 'not independent deployment accuracy' in evaluation.text()
            page.screenshot(path=str(OUT/'about-evaluation.png'),full_page=True)
            page.goto(BASE+'/#/settings',wait_until='networkidle');page.locator('input[name=name]').fill('Unsaved QA name')
            page.get_by_role('link',name='Dashboard',exact=True).click();page.get_by_role('button',name='Keep Editing',exact=True).click()
            expect(page.locator('input[name=name]')).to_have_value('Unsaved QA name')
            page.get_by_role('link',name='Dashboard',exact=True).click();page.get_by_role('button',name='Discard Changes',exact=True).click()
            page.goto(BASE+'/#/settings?tab=language',wait_until='networkidle')
            page.locator('input[name=language][value=ar]').check()
            page.get_by_role('button',name='Save Language',exact=True).click()
            expect(page.locator('html')).to_have_attribute('dir','rtl')
            page.goto(BASE+'/#/assistant?analysis='+known,wait_until='networkidle')
            expect(page.locator('#chat-answer-mode')).to_be_visible()
            expect(page.locator('html')).to_have_attribute('dir','rtl')
            page.locator('#chat-answer-mode').select_option('supplied_reference')
            previous=len(get('/api/analyses/'+known)['messages']);page.locator('#chat-question').fill('ما الغرامة؟')
            page.get_by_role('button',name='إرسال',exact=True).click();expect(page.locator('.message')).to_have_count(previous+2)
            expect(page.locator('.message-meta').last).to_contain_text('SHAHEEN')
            page.set_viewport_size(dict(width=390,height=844));page.wait_for_timeout(300)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            page.screenshot(path=str(OUT/'mobile-reference-arabic.png'),full_page=True)
            assert not errors,errors
            assert get('/api/system')['active_job'] is None
            summary=dict(passed=True,isolated_qa=True,actual_model_jobs=3,model_key='sama-8b-shaheen-v6',
                research_quality_approved=False,analysis_id=identifier,report_id=report_id,native_mask_frames=16,
                reference_messages_excluded_from_model_history=True,browser_errors=errors,
                checks=['reference/model source switch','real base-model request','V6 opt-in upload','native masks','real V6 follow-up',
                        'source frames','CPU playable overlay','report/PDF','history context','catalog/detail','About metrics',
                        'unsaved form protection','Arabic reference mode','mobile RTL'])
            (OUT/'browser_acceptance.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
        except BaseException:
            page.screenshot(path=str(OUT/'acceptance-failure.png'),full_page=True);raise
        finally:browser.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-analysis')
    run(parser.parse_args().reuse_analysis)

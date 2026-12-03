"""Isolated browser QA of supplied references and exact source-frame navigation."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

BASE='http://127.0.0.1:8788'
OUT=Path('/home/basit/Downloads/SDP/reports/shaheen/reference_evidence_20261201')


def run():
    assert BASE.endswith(':8788'),'Mutating QA must use the isolated server.'
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        context=browser.new_context(viewport=dict(width=1440,height=1050));page=context.new_page();errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        try:
            token=context.request.get(BASE+'/api/session').json()['csrf']
            login=context.request.post(BASE+'/api/login',data=dict(email='demo',password='DemoCCTV2026!'),headers={'X-CSRF-Token':token})
            assert login.ok,login.text();headers={'X-CSRF-Token':login.json()['csrf']}
            context.request.patch(BASE+'/api/preferences',data=dict(language='en'),headers=headers)
            def analysis(key):
                response=context.request.get(BASE+'/api/analyses/'+key)
                assert response.ok,response.text();return response.json()
            shoulder='AN8-005-002'
            page.goto(BASE+'/#/analysis/'+shoulder,wait_until='networkidle')
            expect(page.locator('#exact-frame-caption')).to_contain_text('63 · 2.100 s · Visually reviewed by Codex',timeout=30000)
            image=page.locator('#exact-frame-image')
            assert 'object_id=1' in image.get_attribute('src') and 'masks=1' in image.get_attribute('src')
            page.locator('[data-overlay="masks"]').uncheck()
            assert 'masks=0' in image.get_attribute('src')
            page.locator('#supplied-reference').get_by_role('button',name='Open annotated interval',exact=True).click()
            expect(page.locator('#exact-frame-caption')).to_contain_text('18 · 0.600 s',timeout=30000)
            positive='AN8-001-004';a=analysis(positive);ref=a['supplied_reference'];assert ref['available']
            key=10 if ref['start_frame']!=10 else 20
            saved=context.request.post(BASE+'/api/analyses/'+positive+'/review',data=dict(finding='potential',class_id='SDP-01',
                explanation='Isolated QA reviewer precedence check.',start_frame=key-1,end_frame=key+1,key_frame=key,evidence_basis='visible'),headers=headers)
            assert saved.ok,saved.text()
            page.goto(BASE+'/#/analysis/'+positive,wait_until='networkidle')
            expect(page.locator('#supplied-reference')).to_contain_text('Sudden vehicle swerving')
            expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame '+str(key),timeout=30000)
            page.locator('#supplied-reference').get_by_role('button',name='Open annotated interval',exact=True).click()
            frame=ref['start_frame'];expected=ref['frame_timestamps'][frame]
            expect(page.locator('#exact-frame-caption')).to_contain_text(f'Source frame {frame} · {expected:.3f} s',timeout=30000)
            assert page.locator('#exact-frame-image').evaluate('(i)=>i.complete&&i.naturalWidth>0')
            page.get_by_role('button',name='Next frame',exact=True).click()
            expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame '+str(frame+1),timeout=30000)
            assert analysis(positive)['detections'][0]['key_frame']==key
            page.screenshot(path=str(OUT/'reference-positive.png'),full_page=True)
            page.goto(BASE+'/#/assistant?analysis='+positive,wait_until='networkidle')
            expect(page.locator('#supplied-reference')).to_contain_text('Provided annotation')
            page.locator('#supplied-reference').get_by_role('button',name='Open annotated interval',exact=True).click()
            page.wait_for_url('**/#/analysis/'+positive)
            expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame '+str(frame),timeout=30000)
            variable='AN8-004-015';v=analysis(variable);vr=v['supplied_reference'];vf=vr['start_frame']
            page.goto(BASE+'/#/analysis/'+variable,wait_until='networkidle')
            page.locator('#supplied-reference').get_by_role('button',name='Open annotated interval',exact=True).click()
            expect(page.locator('#exact-frame-caption')).to_contain_text(f'Source frame {vf} · {vr["frame_timestamps"][vf]:.3f} s',timeout=30000)
            clocks=page.evaluate("""()=>{const a={id:'test',fps:30,frame_count:3,supplied_reference:{frame_timestamps:[0,.2,.8]}};return [sourceFrameTime(a,2),frameAtPlaybackTime(a,.6,'/media/test/source'),playbackFrameTime(a,2,'/media-preview/test/cfr')]}""")
            assert clocks==[.8,1,2/30],clocks
            page.screenshot(path=str(OUT/'reference-source-clock.png'),full_page=True)
            normal='AN8-018-001';page.goto(BASE+'/#/analysis/'+normal,wait_until='networkidle')
            expect(page.locator('#supplied-reference')).to_contain_text('No violation is annotated')
            assert page.locator('#supplied-reference').get_by_role('button',name='Open annotated interval',exact=True).count()==0
            page.screenshot(path=str(OUT/'reference-normal.png'),full_page=True)
            context.request.post(BASE+'/api/analyses/'+variable+'/review',data=dict(finding='unclassified'),headers=headers)
            response=context.request.post(BASE+'/api/reports',data=dict(analysis_id=variable,options=dict(visual=True,regulations=True)),headers=headers)
            assert response.ok,response.text();report_id=response.json()['id']
            report=context.request.get(BASE+'/api/reports/'+report_id).json()
            assert [e['frame'] for e in report['evidence']]==[p['frame'] for p in vr['evidence_frames']]
            assert all('supplied' in e['caption'].lower() for e in report['evidence'])
            page.goto(BASE+'/report-preview/'+report_id,wait_until='networkidle')
            expect(page.get_by_role('heading',name='Supplied reference annotation',exact=True)).to_be_visible()
            pdf=context.request.get(BASE+'/reports/'+report_id+'.pdf');assert pdf.ok and pdf.body().startswith(b'%PDF')
            (OUT/'reference-qa.pdf').write_bytes(pdf.body())
            context.request.patch(BASE+'/api/preferences',data=dict(language='ar'),headers=headers)
            page.goto(BASE+'/#/analysis/'+positive,wait_until='networkidle')
            assert page.locator('html').get_attribute('dir')=='rtl'
            expect(page.locator('#supplied-reference')).to_contain_text(ref['catalog']['name_ar'])
            page.screenshot(path=str(OUT/'reference-arabic.png'),full_page=True)
            assert not errors,errors
            assert context.request.get(BASE+'/api/system').json()['active_job'] is None
            result=dict(passed=True,isolated_qa=True,gpu_jobs_started=0,browser_errors=errors,
                checks=['reference separate from predictions and reviews','reviewer frame remains default','explicit reference jump',
                        'one-frame navigation','assistant-to-evidence link','source PTS and CFR preview clocks',
                        'normal no-event annotation','report evidence frames and supplied catalog','PDF','Arabic RTL'])
            (OUT/'browser_qa.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
        except BaseException:
            page.screenshot(path=str(OUT/'browser-failure.png'),full_page=True);raise
        finally:browser.close()


if __name__=='__main__':run()

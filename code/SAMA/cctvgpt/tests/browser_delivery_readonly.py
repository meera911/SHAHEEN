"""Check the delivered real workspace without writing annotations or starting model jobs."""
import json
import sqlite3
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parent/'reports/shaheen'
BASE='http://127.0.0.1:8787'


def counts():
    with sqlite3.connect('file:'+str(ROOT/'cctvgpt/var/cctvgpt.sqlite3')+'?mode=ro',uri=True) as connection:
        return dict(reviewer_events=connection.execute("SELECT COUNT(*) FROM detections WHERE source='reviewer'").fetchone()[0],
            model_jobs=connection.execute("SELECT COUNT(*) FROM jobs WHERE kind IN ('analysis','chat')").fetchone()[0])


def run():
    before=counts();result=json.loads((OUT/'unboxed_video_result.json').read_text());analysis=result['analysis_id']
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        page=browser.new_page(viewport=dict(width=1440,height=1000));errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(BASE,wait_until='networkidle')
        page.get_by_role('button',name='Use demo account',exact=True).click()
        page.get_by_role('button',name='Sign In',exact=True).click();page.wait_for_url('**/#/dashboard')
        data=page.request.get(BASE+'/api/analyses/'+analysis).json()
        assert data['status']=='completed' and data['has_masks'] and data['has_overlay']
        assert data['frame_count']==235 and data['tracks']==[0] and data['finding']=='unclassified'
        assert not data['detections'] and not data['model_confidence_available']
        page.goto(BASE+'/#/analysis/'+analysis,wait_until='networkidle')
        page.locator('#exact-frame-number').fill('100')
        page.get_by_role('button',name='Load exact frame',exact=True).click()
        expect(page.locator('#exact-frame-caption')).to_contain_text('Source frame 100',timeout=30000)
        assert page.locator('#exact-frame-image').evaluate('image=>image.complete&&image.naturalWidth>0')
        native=page.request.get(BASE+'/media/'+analysis+'/frame?frame=100&masks=1&ids=1')
        assert native.ok and native.headers['content-type'].startswith('image/')
        page.screenshot(path=str(OUT/'delivered-unboxed-result.png'),full_page=True)
        page.goto(BASE+'/#/training-review?pending=1&evidence=flagged',wait_until='networkidle')
        page.get_by_role('heading',name='Training Review',exact=True).wait_for()
        queue=page.request.get(BASE+'/api/training-review?evidence=flagged').json()
        assert queue['summary']['total']==137 and queue['total']==37 and queue['summary']['complete']==0
        assert not queue['fresh_test_included']
        page.screenshot(path=str(OUT/'delivered-evidence-queue.png'),full_page=True)
        models=page.request.get(BASE+'/api/system').json()
        candidate=next(model for model in models['models'] if model['id']=='sama-8b-shaheen')
        assert candidate['testable'] and not candidate['ready'] and models['active_job'] is None
        assert not errors,errors;browser.close()
    after=counts();assert before==after,(before,after)
    summary=dict(passed=True,production_workspace=True,reviewer_events_unchanged=True,model_jobs_started=0,
        browser_errors=errors,analysis_id=analysis,native_mask_frames=235,flagged_sources=37,
        reviewed_sources=0,candidate_research_only=True)
    (OUT/'delivery-browser-qa.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PASS: real 235-frame mask result, exact source inspector, review queue, research gate; no annotation writes or model jobs.')


if __name__=='__main__':run()

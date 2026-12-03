"""Inspect the finished local audit without adding model jobs or project rows."""
import hashlib
import json
from pathlib import Path
import sqlite3

from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parent/'reports/shaheen/all_examples_20261202'
BASE='http://127.0.0.1:8787'
TABLES=('analyses','detections','messages','dialogue_reviews','reports','jobs')


def snapshot():
    with sqlite3.connect('file:'+str(ROOT/'cctvgpt/var/cctvgpt.sqlite3')+'?mode=ro',uri=True) as connection:
        result={}
        for table in TABLES:
            rows=connection.execute('SELECT * FROM '+table+' ORDER BY 1').fetchall()
            result[table]=dict(count=len(rows),sha256=hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
        return result


def run():
    before=snapshot();errors=[];console=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
        context=browser.new_context(viewport=dict(width=1440,height=1050))
        token=context.request.get(BASE+'/api/session').json()['csrf']
        assert context.request.post(BASE+'/api/login',data=dict(email='demo',password='DemoCCTV2026!'),headers={'X-CSRF-Token':token}).ok
        system=context.request.get(BASE+'/api/system').json()
        summary=system['evaluation']['all_examples']
        assert summary['technical_checks_passed'] and summary['videos']==171
        assert summary['fresh_model_replies']==1560 and summary['reused_model_replies']==150
        assert summary['production_approved'] is False and system['active_job'] is None
        assert 'sama-8b-shaheen-v8' not in [m['id'] for m in system['models']]
        page=context.new_page();page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('console',lambda message:console.append(message.text) if message.type=='error' else None)
        page.goto(BASE+'/model-evaluation/overview',wait_until='networkidle')
        expect(page.locator('#all-examples')).to_be_visible()
        assert page.locator('#all-examples tbody tr').count()==8
        page.screenshot(path=str(OUT/'live-all-examples-overview.png'),full_page=True)
        page.goto(BASE+'/model-evaluation/all-examples-v6-v8/report.html',wait_until='networkidle')
        assert page.locator('details').count()==342
        page.locator('#search').fill('1.6 · train · v6 · reference SDP-01')
        expect(page.locator('details:visible')).to_have_count(1)
        page.locator('details:visible summary').click()
        assert 'Constrained ID:' in page.locator('details:visible').inner_text()
        page.screenshot(path=str(OUT/'live-all-examples-filter.png'),full_page=True)
        assert context.request.get(BASE+'/model-evaluation/all-examples-v6-v8/predictions.csv').ok
        assert context.request.get(BASE+'/model-evaluation/all-examples-v6-v8/references.json').status==404
        assert not errors and not console,(errors,console)
        browser.close()
    assert before==snapshot(),'Protected project tables changed during read-only acceptance.'
    result=dict(passed=True,project_records_unchanged=True,tables=before,browser_errors=errors,console_errors=console,
        gpu_jobs_started=0,all_videos=171,model_video_records=342,search_works_under_csp=True,v8_inference_not_exposed=True,
        fresh_model_replies=1560,reused_model_replies=150)
    (OUT/'live_acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: all-example metrics, 342 records, functional filtering, CSV, auth boundaries; no model jobs or project writes.')


if __name__=='__main__':run()

"""Two REAL SAMA turns on the isolated QA service; never posts to production."""
import json
from pathlib import Path
import subprocess
import time
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8788'
ANALYSIS='AN-906E6B2FDF3A'
SDP=Path('/home/basit/Downloads/SDP')
OUT=SDP/'reports/shaheen'


def fans_ready():
    path=SDP/'logs/sama_8b_training_fans.json'
    try:value=json.loads(path.read_text())
    except (OSError,ValueError):return False
    return (value.get('mode')=='full' and time.time()-value.get('updated_at',0)<15
        and value.get('fans') and all(f['target']==100 for f in value['fans']))


def main():
    deadline=time.monotonic()+20
    while not fans_ready():
        if time.monotonic()>deadline:raise RuntimeError('GPU 1 fans are not at 100% target; no inference was started.')
        time.sleep(1)
    results=[];errors=[];readings=[]
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
                args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--renderer-process-limit=1'])
            page=browser.new_page(viewport={'width':1440,'height':1000})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(BASE,wait_until='networkidle')
            page.get_by_role('button',name='Use demo account',exact=True).click()
            page.get_by_role('button',name='Sign In',exact=True).click();page.wait_for_url('**/#/dashboard')
            csrf=page.request.get(BASE+'/api/session').json()['csrf']
            page.request.patch(BASE+'/api/preferences',data={'language':'en'},headers={'X-CSRF-Token':csrf})
            page.goto(BASE+'/#/assistant?analysis='+ANALYSIS,wait_until='networkidle')
            for question in ['What is the violation type? Answer from this video.','What is the fine for that violation?']:
                assert fans_ready(),'Fan guard stopped the test.'
                page.locator('#chat-question').fill(question)
                with page.expect_response(lambda r:'/api/analyses/'+ANALYSIS+'/chat' in r.url and r.request.method=='POST') as response:
                    page.locator('form[data-form="chat"] button[type="submit"]').click()
                assert response.value.status==202,response.value.text()
                queued=response.value.json();assert queued['response_mode']=='sama_model'
                job_id=queued['job_id'];until=time.monotonic()+360;previous=''
                while True:
                    job=page.request.get(BASE+'/api/jobs/'+job_id).json()
                    if job['stage']!=previous:
                        previous=job['stage'];print(question,':',previous,flush=True)
                    if job['status']=='failed':raise RuntimeError(job.get('error'))
                    if job['status']=='completed':break
                    if time.monotonic()>until:raise RuntimeError('Real SAMA turn timed out.')
                    reading=page.request.get(BASE+'/api/system').json().get('gpu',{})
                    readings.append(reading)
                    assert fans_ready(),'Fan target changed during inference.'
                    page.wait_for_timeout(1500)
                analysis=page.request.get(BASE+'/api/analyses/'+ANALYSIS).json()
                message=next(m for m in reversed(analysis['messages']) if m['role']=='assistant')
                generation=message['generation']
                assert generation['engine']=='SAMA' and generation['cached_response'] is False
                assert generation['model_key']=='sama-8b-shaheen-v4' and generation['physical_gpu']==1
                assert generation['question']==question and generation['model_output'].strip()
                assert generation['history_messages_used']>=2
                assert message['content'].startswith(generation['model_output'])
                assert 'Possible violation type from the SAMA description:' not in message['content']
                if results:
                    assert results[-1]['message_id'] in generation['history_message_ids']
                    assert message['answer_source']=='sama_model_catalog'
                    assert message['content']==generation['model_output']
                    assert generation['catalog_reference']
                results.append(dict(question=question,job_id=job_id,message_id=message['id'],
                    answer=message['content'],generation=generation,answer_source=message['answer_source']))
                page.reload(wait_until='networkidle')
                print('REAL MODEL OUTPUT:',generation['model_output'],flush=True)
            page.locator('.message-meta').filter(has_text='SHAHEEN').last.wait_for()
            page.screenshot(path=str(OUT/'live-multiturn-model.png'),full_page=True)
            assert not errors,errors
            (OUT/'live_multiturn_verification.json').write_text(json.dumps(dict(passed=True,
                isolated_qa=True,production_chat_modified=False,real_gpu_inference=True,
                physical_gpu=1,power_limit_w=200,fan_target_percent=100,
                results=results,browser_errors=errors,gpu_readings=readings),ensure_ascii=False,indent=2)+'\n')
            browser.close()
        print('PASS: two real video-conditioned SAMA turns, genuine prior answer in turn two, and separate catalog provenance.',flush=True)
    finally:
        subprocess.run(['systemctl','--user','stop','sdp-sama-8b-finetune.service'],check=False)


if __name__=='__main__':main()

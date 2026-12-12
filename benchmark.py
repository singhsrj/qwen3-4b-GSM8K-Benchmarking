"""Run with python benchmark.py --limit 5. Increase limit to resume."""
import argparse, csv, json, random, re, threading, time
from decimal import Decimal
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

def api(route, body=None):
    return urlopen(Request('http://127.0.0.1:11434/api/'+route,
        data=json.dumps(body).encode() if body else None,
        headers={'Content-Type':'application/json'}), timeout=900)

def number(s):
    s=s.strip().replace('−','-')
    if re.fullmatch(r'\$?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\.?',s):
        return Decimal(s.replace(',','').replace('$','').removesuffix('.'))
    return None

def predict(q, mode, config):
    body=dict(config,think=mode,stream=True,messages=[dict(role='user',
        content=q+'\nSolve the problem. End with a separate line containing #### followed by only the numeric answer, without units.')])
    body["options"] = {
        **config["options"],
        "temperature": 0.6 if mode else 0.7,
        "top_p": 0.95 if mode else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "num_predict": 4096
    }

    start=time.perf_counter()
    first=visible=None
    answer=''
    chars=0
    last={}
    with api('chat',body) as stream:
        for line in stream:
            last=json.loads(line)
            if 'error' in last:
                raise RuntimeError(last['error'])
            msg=last.get('message',{})
            part=msg.get('content') or ''
            thought=msg.get('thinking') or ''
            elapsed=time.perf_counter()-start
            if part or thought:
                first=first or elapsed
            if part.strip():
                visible=visible or elapsed
            chars+=len(thought)
            answer+=part
    if not last.get('done'):
        raise RuntimeError('Incomplete stream. Rerun to resume.')
    if mode != bool(chars):
        raise RuntimeError('Unexpected thinking mode. Check Ollama version and qwen3:4b tag.')
    n=last['eval_count']
    duration=last['eval_duration']/1e9
    match = re.search(
        r'####\s*([+-]?[\d,]+(?:\.\d+)?)\s*$',
        answer.strip()
    )
    pred = number(match.group(1)) if match else None
    return dict(answer=answer,prediction=str(pred) if pred is not None else None,
        seconds=time.perf_counter()-start,ttft=first,visible_s=visible,
        tokens=n,thinking_chars=chars,tps=n/duration if duration else None,
        truncated=last.get('done_reason')=='length')

def monitor(stop, samples):
    try:
        import pynvml as nv
        nv.nvmlInit()
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        while not stop.is_set():
            samples.append(round(nv.nvmlDeviceGetMemoryInfo(gpu).used/2**20))
            stop.wait(.2)
    except Exception:
        pass

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=5)
    size=p.parse_args().limit
    model='qwen3:4b'
    with api('tags') as f:
        tag=next((m for m in json.load(f)['models'] if m['name']==model),None)
    if not tag:
        raise SystemExit('Run ollama pull qwen3:4b first.')
    from datasets import load_dataset
    ds=load_dataset('openai/gsm8k','main',split='test')
    if not 1<=size<=len(ds):
        p.error(f'Choose 1 to {len(ds)} questions')
    ids=list(range(len(ds)))
    random.Random(42).shuffle(ids)
    config=dict(model=model,options=dict(num_ctx=8192,num_predict=2048,temperature=0,seed=42))
    out=Path('results_budget_4096_fixed_parser_all100ques')/(tag['digest'][:12]+'-'+ds._fingerprint)
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(dict(config,tag=tag,sample_seed=42),indent=2))
    rows=[]
    warm=False
    for i,k in enumerate(ids[:size]):
        item=ds[k]
        gold=number(item['answer'].split('####')[-1])
        if gold is None:
            raise ValueError(item['answer'])
        for mode in ([True,False] if i%2 else [False,True]):
            path=out/f'{k}-{mode}.json'
            if path.exists():
                r=json.loads(path.read_text(encoding='utf8'))
            else:
                if not warm:
                    print('Warming up...')
                    with api('chat',dict(config,stream=False,think=False,messages=[dict(role='user',content='Say OK')])) as f:
                        json.load(f)
                    warm=True
                print(f'{i+1}/{size} thinking={mode}',flush=True)
                stop=threading.Event()
                samples=[]
                thread=threading.Thread(target=monitor,args=(stop,samples),daemon=True)
                thread.start()
                try:
                    r=predict(item['question'],mode,config)
                finally:
                    stop.set()
                    thread.join(1)
                r.update(id=k,thinking=mode,question=item['question'],gold=str(gold),
                    correct=number(r['prediction'] or '')==gold,peak_gpu_mib=max(samples,default=None))
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(r,indent=2),encoding='utf8')
                tmp.replace(path)
                print(f"  predicted {r['prediction']} | gold {gold} | {r['seconds']:.1f}s")
            rows.append(r)
    summary=[]
    for mode in [False,True]:
        group=[r for r in rows if r['thinking']==mode]
        s=dict(thinking=mode,questions=size,accuracy_pct=round(100*mean(r['correct'] for r in group),2),
               unparsed=sum(r['prediction'] is None for r in group),truncated=sum(r['truncated'] for r in group))
        for key in ['seconds','ttft','visible_s','tokens','thinking_chars','tps','peak_gpu_mib']:
            values=[r[key] for r in group if r[key] is not None]
            s[('max_' if key=='peak_gpu_mib' else 'mean_')+key]=round((max if key=='peak_gpu_mib' else mean)(values),3) if values else None
        summary.append(s)
        print(s)
    for name,data in [('metrics',summary),('predictions',rows)]:
        with (out/f'{name}-{size}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(out.resolve())

if __name__=='__main__':
    try:
        main()
    except HTTPError as e:
        raise SystemExit(e.read().decode(errors='replace'))
    except URLError as e:
        raise SystemExit(f'{e}. Check Ollama is running on localhost:11434.')

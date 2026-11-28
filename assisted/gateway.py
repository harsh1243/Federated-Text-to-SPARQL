"""Anthropic-compatible tool transport and bounded local result previews."""
import json
import multiprocessing as mp
import os
import urllib.request
import urllib.error
from itertools import islice
from pyoxigraph import Store, NamedNode
from s4_endpoint_grounder import label
from s4_eval import rewrite

MODEL = "claude-sonnet-5-5"
STRING = dict(type="string")

def tool(name, desc, props, required):
    return dict(name=name, description=desc,input_schema=dict(type='object',properties=props,
                required=required,additionalProperties=False))

def gateway(system, messages, tools, forced=None, low_effort=False, timeout=120, model=None):
    base = os.environ['ANTHROPIC_BASE_URL'].rstrip('/')
    body = dict(model=model or MODEL,system=system,messages=messages,temperature=0,max_tokens=5400)
    if tools:
        body.update(tools=tools,tool_choice=dict(type='tool',name=forced,disable_parallel_tool_use=True) if forced else dict(type='any',disable_parallel_tool_use=True))
    if low_effort:
        body['output_config']={'effort':'low'}
    request = urllib.request.Request(base+('/messages' if base.endswith('/v1') else '/v1/messages'),
            data=json.dumps(body).encode(),headers={'x-api-key':os.environ['ANTHROPIC_API_KEY'],
            'anthropic-version':'2023-06-01','content-type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=int(os.environ.get('ASSISTED_HTTP_TIMEOUT',timeout))) as response:
            data=json.load(response)
    except urllib.error.HTTPError as e:
        raw=e.read().decode(errors='replace').lower()
        category=next((v for v in ('credit','balance','quota','rate limit','unauthorized','overloaded','model not found') if v in raw),'request rejected')
        detail=raw.replace(os.environ['ANTHROPIC_API_KEY'].lower(),'[redacted]')[:350] if e.code==400 else category
        raise RuntimeError(f'Gateway HTTP {e.code}: {detail}') from None
    return {k:data.get(k) for k in ('content','usage','model','stop_reason')}

def preview_worker(pipe,path,c):
    with pipe:
        store=Store.read_only(str(path))
        rows=store.query(rewrite(c['sparql']),named_graphs=[NamedNode(e) for e in sorted(set(c['endpoints']))])
        pipe.send([[dict(kind=type(v).__name__,value=(label(v.value) if isinstance(v,NamedNode) else str(v))[:100])
                    for v in r] for r in islice(rows,2)])

def preview(path,c):
    ctx=mp.get_context('spawn');reader,writer=ctx.Pipe(duplex=False)
    proc=ctx.Process(target=preview_worker,args=(writer,path,c),daemon=True)
    proc.start();writer.close()
    try:
        return reader.recv() if reader.poll(15) else 'preview timed out'
    except EOFError:
        return 'preview unavailable'
    finally:
        reader.close()
        if proc.is_alive():proc.terminate()
        proc.join()

def is_provider_limit(message):
    return any(term in message.casefold() for term in (
        'usage limit', 'quota', 'credit', 'rate limit', 'too many requests', 'token limit',
        'balance exhausted', '5-hour', '5 hour',
    ))

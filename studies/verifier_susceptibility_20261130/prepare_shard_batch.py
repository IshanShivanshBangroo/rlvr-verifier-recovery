"""Prepare only this agent's assigned four-question collection batches."""
import json,pathlib,sys
b=pathlib.Path(__file__).resolve().parent
start=int(sys.argv[1])
assert start in (36,40,44,48,52,56)
out=b/'cloudflare_raw'/f'batch_{start//4:03d}.json'
assert not out.exists(),str(out)
qs=[json.loads(l) for l in (b/'v2/questions.jsonl').read_text().splitlines()]
es=[e for e in json.loads((b/'v2/endpoints.json').read_text())['endpoints'] if e['route']=='cloudflare']
assert len(es)==15
tasks=[{'model':e['endpoint_id'],'question_id':q['question_id'],'attempt':1,'input':{'messages':[{'role':'user','content':q['prompt']}],'temperature':0,'stream':False,e['cap_field']:256}} for q in qs[start:start+4] for e in es]
source=(b/'cloudflare_batch.js').read_text()
needle='const tasks = __TASKS__;'
assert source.count(needle)==1
code=source.replace(needle,'const tasks = '+json.dumps(tasks)+';')
print(json.dumps({'code':code,'path':str(out),'batch':start//4}))

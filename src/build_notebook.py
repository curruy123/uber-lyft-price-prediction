# Execute baseline_checkpoint.py cell by cell and save an .ipynb with the real stdout embedded.
import json, sys, io, contextlib, re, os, time
src=open(os.path.join(os.path.dirname(__file__),'baseline_checkpoint.py')).read()
cells=re.split(r'^# %%(.*)$', src, flags=re.M)
pre, rest = cells[0], cells[1:]
nb={"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}
sys.argv=['nb','--rides',sys.argv[1],'--weather',sys.argv[2],'--out','outputs']
ns={"__name__":"__main__"}; n=0
for tag, body in zip(rest[0::2], rest[1::2]):
    body=body.strip('\n')
    if '[markdown]' in tag:
        md='\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.splitlines())
        nb["cells"].append({"cell_type":"markdown","metadata":{},"source":md}); continue
    n+=1; buf=io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(body,f'cell{n}','exec'),ns)
    out=buf.getvalue()
    nb["cells"].append({"cell_type":"code","execution_count":n,"metadata":{},"source":body,
        "outputs":[{"output_type":"stream","name":"stdout","text":out}] if out else []})
json.dump(nb,open('baseline_checkpoint.ipynb','w'),indent=1)
open('outputs/run_log.txt','w').write(''.join(c['outputs'][0]['text'] for c in nb['cells'] if c.get('outputs')))
print('cells',len(nb['cells']))

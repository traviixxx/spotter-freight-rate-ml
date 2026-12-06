"""Compare clean-snapshot rerun and reproduce artifact verification bypass in scratch only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd

source, snapshot, out = [Path(x).resolve() for x in sys.argv[1:4]]
sys.path.insert(0, str(snapshot))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
result={'same_bytes':{p:sha(source/p)==sha(snapshot/p) for p in
        ['validation_predictions.csv','data/december_chart_inputs.csv','models/freight_rate_model.joblib']}}
before=json.loads((source/'reports/validation_metrics.json').read_text())
after=json.loads((snapshot/'reports/validation_metrics.json').read_text())
diff=[]
def compare(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in a.keys()|b.keys():compare(a.get(k),b.get(k),path+'/'+k)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):diff.append([path,'list length differs'])
        else:
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif a!=b:diff.append([path,a,b])
compare(before,after)
result['metric_differences']=diff

for label,cmd in [('invariants',['tests/test_invariants.py']),
                  ('scorer',['score.py','--predictions','validation_predictions.csv','--december-predictions','data/december_chart_inputs.csv'])]:
    run=subprocess.run([sys.executable,*cmd],cwd=snapshot,capture_output=True,text=True)
    (out/f'a03_{label}.txt').write_text(run.stdout+run.stderr)
    result[label+'_exit_code']=run.returncode

scratch=Path(tempfile.mkdtemp(prefix='manifest-probe-',dir='/tmp'))
model=joblib.load(snapshot/'models/freight_rate_model.joblib')
model.smearing_ *= 2
alt=scratch/'alternate.joblib'
joblib.dump(model,alt)
cmd=[sys.executable,'predict.py','--model',str(alt),'--output',str(scratch/'pred.csv'),
     '--decisions-out',str(scratch/'decisions.csv'),'--summary-out',str(scratch/'summary.json'),
     '--december-output',str(scratch/'december.csv')]
run=subprocess.run(cmd,cwd=snapshot,capture_output=True,text=True)
(out/'a03_alternate_model.txt').write_text(run.stdout+run.stderr)
result['alternate_model']={'exit_code':run.returncode,'actual_artifact_sha256':sha(alt)}
if run.returncode==0:
    declared=json.loads((scratch/'summary.json').read_text())['manifest_sha256']
    ratio=pd.read_csv(scratch/'pred.csv').predicted_rate/pd.read_csv(snapshot/'validation_predictions.csv').predicted_rate
    result['alternate_model'].update(reported_artifact_sha256=declared,median_price_ratio=float(ratio.median()),
                                     hash_matches_loaded_file=declared==sha(alt))
(out/'a03_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

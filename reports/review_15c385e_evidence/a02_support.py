"""Measure historical support with dashboard default filters, using only earlier days."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root,out=map(Path,sys.argv[1:3])
df=pd.read_csv(root/'data/train_test.csv')
df['dt']=pd.to_datetime(df.date)
# Fixed rule used by dashboard. This is label eligibility, not a pre-quote input filter.
history=df[(df.posted_rate/df.distance).between(1.3,3.8,inclusive='neither')]
queries=df[df.date.between('2025-09-01','2025-10-31')]
groups={k:v for k,v in history.groupby(['pickup','delivery','equipment'])}
records=[]
for row in queries.itertuples():
    hist=groups.get((row.pickup,row.delivery,row.equipment),history.iloc[:0])
    hist=hist[(hist.dt<row.dt)&((hist.distance-row.distance).abs()<=.20*row.distance)]
    records.append({'load_id':row.load_id,
                    'D1':int((hist.dt==row.dt-pd.Timedelta(days=1)).sum()),
                    'D7':int((hist.dt==row.dt-pd.Timedelta(days=7)).sum()),
                    'prior7':int((hist.dt>=row.dt-pd.Timedelta(days=7)).sum()),
                    'prior30':int((hist.dt>=row.dt-pd.Timedelta(days=30)).sum())})
r=pd.DataFrame(records)
counts=history.groupby(['pickup','delivery','equipment']).size()
result={'query_n':len(queries),'filters':'exact directional lane, same equipment, distance ±20%, weight/index unrestricted',
        'all_10_months':{'eligible':len(history),'occupied_cells':len(counts),'median_rows_per_cell':float(counts.median())},
        'support':{c:{'zero_pct':float(100*(r[c]==0).mean()),'at_least3_pct':float(100*(r[c]>=3).mean()),
                      'median_n':float(r[c].median())} for c in ['D1','D7','prior7','prior30']}}
out.mkdir(parents=True,exist_ok=True)
r.to_csv(out/'reference_support.csv.gz',index=False)
(out/'a02_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

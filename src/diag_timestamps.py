import pandas as pd
import os
U=os.environ.get('DATA_DIR','data')+'/'
a=pd.read_csv(U+'cab_rides.csv'); b=pd.read_csv(U+'cab_rides_1.txt',encoding='utf-16')
for n,d in [('csv',a),('txt',b)]:
    t=pd.to_datetime(d.time_stamp,unit='ms',utc=True)
    print(n,'unique ts',d.time_stamp.nunique(),'min',t.min(),'max',t.max())
    print(d.time_stamp.value_counts().head(3))
    print(t.dt.tz_convert('America/New_York').dt.date.value_counts().sort_index().to_string())
# txt: does timestamp only change at certain row boundaries (block-filled)?
runs=(b.time_stamp!=b.time_stamp.shift()).sum(); print('txt runs of identical consecutive ts:',runs)
runs=(a.time_stamp!=a.time_stamp.shift()).sum(); print('csv runs:',runs)
# do the txt timestamps exist in csv set?
print('txt ts values present in csv ts set:', b.time_stamp.isin(set(a.time_stamp)).mean())
# Is txt grouped by (source,destination,distance)?
g=b.groupby(['source','destination','distance']).time_stamp.nunique().describe(); print(g)

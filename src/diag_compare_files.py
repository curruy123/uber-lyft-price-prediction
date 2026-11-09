import pandas as pd, numpy as np
import os
U=os.environ.get('DATA_DIR','data')+'/'
a=pd.read_csv(U+'cab_rides.csv'); b=pd.read_csv(U+'cab_rides_1.txt',encoding='utf-16')
print(a.shape,b.shape); print(a.dtypes); print(b.dtypes)
print('ids equal set:', set(a.id)==set(b.id), a.id.is_unique, b.id.is_unique)
m=a.merge(b,on='id',suffixes=('_a','_b'))
for c in ['distance','cab_type','time_stamp','destination','source','price','surge_multiplier','product_id','name']:
    x,y=m[c+'_a'],m[c+'_b']
    diff=~((x==y)|(x.isna()&y.isna()))
    print(c,'n_diff=',diff.sum())
    if diff.sum(): print(m.loc[diff,[c+'_a',c+'_b']].head(5))
wa=pd.read_csv(U+'weather.csv',encoding='utf-8-sig'); wb=pd.read_csv(U+'weather.txt')
print(wa.shape,wb.shape,list(wa.columns),list(wb.columns))
print('weather identical:', wa.equals(wb), (wa.fillna(-9)==wb.fillna(-9)).all().to_dict())

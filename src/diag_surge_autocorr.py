import pandas as pd, numpy as np
import os
U=os.environ.get('DATA_DIR','data')+'/'
a=pd.read_csv(U+'cab_rides.csv'); b=pd.read_csv(U+'cab_rides_1.txt',encoding='utf-16')
for n,d in [('csv',a),('txt',b)]:
    L=d[(d.cab_type=='Lyft')&(d.product_id=='lyft')].copy()
    L['s']=(L.surge_multiplier>1).astype(int)
    L=L.sort_values(['source','time_stamp'])
    L['prev']=L.groupby('source').s.shift(); L['gap']=L.groupby('source').time_stamp.diff()/6e4
    x=L.dropna(subset=['prev'])
    print(n,'lag-1 surge autocorr (same source, std Lyft):',round(np.corrcoef(x.s,x.prev)[0,1],4),'median gap min',x.gap.median())
    # within-ts agreement of surge across Lyft products on same route
    M=d[d.cab_type=='Lyft'].copy(); M['s']=M.surge_multiplier>1
    g=M.groupby(['time_stamp','source','destination']).s.agg(['mean','size']); g=g[g['size']>1]
    print(n,'among multi-product Lyft groups with any surge, share where all products agree:',
          round(((g['mean']==1)).sum()/ (g['mean']>0).sum(),4))

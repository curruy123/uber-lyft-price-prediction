import pandas as pd
import os
U=os.environ.get('DATA_DIR','data')+'/'
a=pd.read_csv(U+'cab_rides.csv'); b=pd.read_csv(U+'cab_rides_1.txt',encoding='utf-16')
print('same row order (id):', (a.id.values==b.id.values).mean())
print('txt ts monotonic?', b.time_stamp.is_monotonic_increasing, ' csv monotonic?', a.time_stamp.is_monotonic_increasing)
for n,d in [('csv',a),('txt',b)]:
    g=d.groupby('time_stamp')
    pure=(g[['source','destination']].nunique().max(axis=1)==1).mean()
    print(n,'share of timestamps whose rows all have one route:',round(pure,4),
          ' mean platforms per ts:',round(g.cab_type.nunique().mean(),3),
          ' mean distinct distances per ts:', round(g.distance.nunique().mean(),3))
    # products repeated within the same timestamp (impossible in one quote call)
    dup=d.duplicated(['time_stamp','source','destination','product_id']).sum()
    print(n,'rows duplicating (ts,route,product):',dup)

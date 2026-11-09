import pandas as pd, numpy as np
import os
U=os.environ.get('DATA_DIR','data')+'/'
r=pd.read_csv(U+'cab_rides_1.txt',encoding='utf-16'); w=pd.read_csv(U+'weather.csv',encoding='utf-8-sig')
r=r[r.price.notna()]; r=r[~r.drop(columns='id').duplicated()]
r['ts']=pd.to_datetime(r.time_stamp,unit='ms',utc=True).astype('datetime64[ns, UTC]'); loc=r.ts.dt.tz_convert('America/New_York')
r['date']=loc.dt.strftime('%Y-%m-%d'); r['hour']=loc.dt.hour.astype(str); r['dow']=loc.dt.day_name()
w['w_ts']=pd.to_datetime(w.time_stamp,unit='s',utc=True).astype('datetime64[ns, UTC]')
w=w.rename(columns={'location':'source'}).drop(columns='time_stamp').sort_values('w_ts')
r=pd.merge_asof(r.sort_values('ts'),w,left_on='ts',right_on='w_ts',by='source',tolerance=pd.Timedelta('2h'))
dev=r[r.date<'2018-12-12'].copy(); val=r[r.date.between('2018-12-12','2018-12-15')].copy()
num=['distance','temp','clouds','pressure','humidity','wind','rain']
dev['rain']=dev.rain.fillna(0); val['rain']=val.rain.fillna(0)
med=dev[num].median(); dev[num]=dev[num].fillna(med); val[num]=val[num].fillna(med)
cat=['name','source','destination','hour','dow']
X=pd.get_dummies(pd.concat([dev,val])[num+cat],columns=cat,drop_first=True,dtype=float)
Xd,Xv=X.iloc[:len(dev)].values,X.iloc[len(dev):].values
Xd=np.c_[np.ones(len(Xd)),Xd]; Xv=np.c_[np.ones(len(Xv)),Xv]
b=np.linalg.lstsq(Xd,dev.price.values,rcond=None)[0]; p=Xv@b
e=val.price.values-p; print('cols',X.shape[1],'OLS val RMSE',np.sqrt((e**2).mean()).round(4),'MAE',np.abs(e).mean().round(4),
 'R2',(1-(e**2).sum()/((val.price-val.price.mean())**2).sum()).round(4))
print('surge dev+val', ((pd.concat([dev,val]).surge_multiplier>1)).sum())

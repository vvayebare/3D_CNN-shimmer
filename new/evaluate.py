from engine import *
import pandas as pd
torch.set_num_threads(2)
d,net,offset=load()
l=dict(np.load('labels.npz'))
rows=[]
for j,b in enumerate(d['B'][512:],512):
    t=l['table'][j]
    order=rank(b,d['mask'],net,offset)
    ix=check_shortlist(b,d,order[:12])
    assert ix==choose(t[0],t,order[:12])
    for method,i in [('cnn_raw',order[0]),('cnn_checked',ix),('fixed_shortlist',choose(t[0],t,offset.argsort()[:12])),('search_all',l['oracle'][j])]:
        g=(1-t[i,1:]/t[0,1:])*100
        rows.append([j,d['split'][j],method,i,*t[0],*t[i],*g,(t[i,0]/t[0,0]-1)*100,bool(min(g)>0 and abs(t[i,0]/t[0,0]-1)<=.01)])
df=pd.DataFrame(rows,columns='case split method design before_mT before_RMS_ppm before_PP_ppm after_mT after_RMS_ppm after_PP_ppm RMS_gain_pct PP_gain_pct mean_shift_pct success'.split())
df.to_csv('evaluation.csv',index=False)
summary=df.groupby(['split','method']).agg(n=('case','size'),passed=('success','sum'),median_RMS_gain_pct=('RMS_gain_pct','median'),median_PP_gain_pct=('PP_gain_pct','median'))
print(summary.to_string())
summary.to_csv('summary.csv')

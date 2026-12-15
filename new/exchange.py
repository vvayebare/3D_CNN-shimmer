import io
import numpy as np
import pandas as pd
from engine import load,rank,check_shortlist,metrics
def design(d,net,offset,k):
    b=d['B'][k]
    order=rank(b,d['mask'],net,offset)
    i=check_shortlist(b,d,order[:12])
    c=d['states'][i]
    s=np.einsum('i,ijk->jk',c,d['A'])
    rows=[]
    for j in np.flatnonzero(c):
        a=j%12*np.pi/6
        rows.append([j,*d['positions'][j],.012,.012,.012,j%12*30,0,1.41*c[j]*np.cos(a),1.41*c[j]*np.sin(a),c[j]])
    df=pd.DataFrame(rows,columns='slot x_m y_m z_m dx_m dy_m dz_m rotation_X_deg Jx_T Jy_T Jz_T state'.split())
    return i,b,s,df
def csv_map(x,v):
    return pd.DataFrame(np.c_[x,v],columns='x_m y_m z_m Bx_T By_T Bz_T'.split()).to_csv(index=False,float_format='%.14g')
def read_shim(text,xyz):
    lines=[s.strip() for s in text.splitlines() if s.strip() and not s.strip().startswith(('%','#'))]
    if lines and lines[0].replace(' ','')=='x_m,y_m,z_m,Bx_T,By_T,Bz_T':lines.pop(0)
    z=np.loadtxt([s.replace(',',' ') for s in lines],ndmin=2)
    if z.shape!=(925,6) or not np.isfinite(z).all():raise ValueError('Expected 925 rows with six finite SI numbers.')
    ix=np.rint(z[:,:3]/.0005).astype(int)
    z=z[np.lexsort(ix[:,::-1].T)]
    if not np.allclose(z[:,:3],xyz,atol=1e-8,rtol=0):raise ValueError('Check coordinate units, grid, duplicates and origin.')
    if abs(z[:,3:]).max()>.02:raise ValueError('Use the shim-only field in tesla.')
    return z[:,3:]
if __name__=='__main__':
    d,net,offset=load()
    i,b,s,df=design(d,net,offset,512)
    df.to_csv('case512_magnets.csv',index=False)
    np.savetxt('points_m.txt',d['xyz'],fmt='%.7f')
    for name,v in [('base',b),('shim',s),('combined',b+s)]:
        open('case512_'+name+'.csv','w').write(csv_map(d['xyz'],v))
    np.testing.assert_allclose(read_shim(csv_map(d['xyz'][::-1],s[::-1]),d['xyz']),s,atol=1e-13)
    print('Case 512, candidate',i,'mean mT, RMS ppm, peak-to-peak ppm')
    print(metrics(b),metrics(b+s))

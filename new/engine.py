from pathlib import Path
import numpy as np, torch
from torch import nn
def network():
    return nn.Sequential(nn.Conv3d(1,6,3,2),nn.LeakyReLU(.2),nn.Conv3d(6,10,3,2),
                         nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(80,32),nn.LeakyReLU(.2),nn.Linear(32,673))
def features(mag,mask):
    x=np.zeros((len(mag),1,13,13,13),dtype='f')
    x[:,0,mask]=(mag-mag.mean(1,keepdims=True))*1e4
    return torch.from_numpy(x)
def metrics(v):
    m=np.sqrt(v[...,0]**2+v[...,1]**2+v[...,2]**2)
    mu=m.mean(-1)
    return np.stack([mu*1000,m.std(-1)*1e6/mu,np.ptp(m,axis=-1)*1e6/mu],-1)
def choose(base,table,options):
    # Full vector check requires a simulated or validated vector baseline.
    t=table[options]
    ok=(abs(t[:,0]/base[0]-1)<=.01)&(t[:,1]<base[1])&(t[:,2]<base[2])
    if not ok.any():return 0
    return options[np.argmin(np.where(ok,t[:,1]/base[1]+t[:,2]/base[2],np.inf))]
def load():
    folder = Path(__file__).resolve().parent
    with np.load(folder / 'simulation.npz') as archive:
        d = dict(archive)
    cp=torch.load(folder / 'model.pt',map_location='cpu',weights_only=True)
    net=network()
    net.load_state_dict(cp['weights'])
    net.eval()
    return d,net,cp['offset'].numpy()
def rank(b,mask,net,offset):
    with torch.no_grad():
        return (net(features(np.linalg.norm(b,axis=-1)[None],mask)).numpy()[0]+offset).argsort()
def check_shortlist(b,d,ids):
    F=d['states'][ids]@d['A'].reshape(96,-1)
    t=metrics(b+F.reshape(len(ids),925,3))
    options=np.arange(1,len(ids)+1)
    i=choose(metrics(b),np.vstack([metrics(b),t]),options)
    return int(ids[i-1]) if i else 0

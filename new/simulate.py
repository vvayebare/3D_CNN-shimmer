import numpy as np, pandas as pd, magpylib as mag
from scipy.spatial.transform import Rotation
from pathlib import Path
# All simulator coordinates in metres, polarization and B in tesla.
rng=np.random.default_rng(103)
a=np.arange(-6,7)*.0005
grid=np.stack(np.meshgrid(a,a,a,indexing='ij'),axis=-1)
mask=np.linalg.norm(grid,axis=-1)<=.003000001
xyz=grid[mask]
assert len(xyz)==925
def cube(x,r,theta,angle):
    return mag.magnet.Cuboid(dimension=[.012]*3,position=np.array([x,r*np.cos(theta),r*np.sin(theta)])/1000,
        orientation=Rotation.from_rotvec([angle,0,0]),polarization=(0,1.41,0))
main=[]
for x in range(-100,101,25):
    layers=[(105,32)]
    if abs(x)==100:layers.append((80,25))
    for r,n in layers:
        for t in np.arange(n)*2*np.pi/n:main.append(cube(x,r,t,2*t))
assert len(main)==338
blocks=mag.getB(main,xyz)
# Transverse ideal reference +Y. Artificial disturbances are not laboratory tolerance estimates.
N=640
factors=1+rng.normal(size=(N,len(main)))*rng.uniform(.01,.05,(N,1))
for i in range(N):
    flip=rng.choice(len(main),rng.integers(1,9) if i<576 else rng.integers(9,17),replace=False)
    factors[i,flip]*=-1
B=(factors@blocks.reshape(338,-1)).reshape(N,925,3)
slots=[cube(x,47.5,t,t) for x in np.arange(-87.5,88,25) for t in np.arange(12)*np.pi/6]
A=mag.getB(slots,xyz)
positions=np.stack([s.position for s in slots])
# One candidate has zero, one or two cubes. Include opposite axial positions, adjacent axial levels and single slots.
states=[np.zeros(96,dtype='i1')]
for i in range(96):
    for u in [-1,1]:
        c=states[0].copy();c[i]=u;states.append(c)
        for j in sorted({(7-i//12)*12+i%12,i+12}):
            if i<j<96:
                for v in [-1,1]:
                    q=c.copy();q[j]=v;states.append(q)
states=np.unique(np.array(states),axis=0)
states=states[np.argsort(np.count_nonzero(states,axis=1),kind='stable')]
assert not states[0].any()
response=(states@A.reshape(96,-1)).reshape(len(states),925,3)
split=np.repeat(['train','val','test','stress'],[448,64,64,64])
np.savez_compressed('simulation.npz',xyz=xyz,mask=mask,B=B,A=A,states=states,positions=positions,factors=factors,split=split)
print(len(main),'blocks,',B.shape,'maps,',states.shape,'candidate matrix')

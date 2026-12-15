from engine import *
d=dict(np.load('simulation.npz'))
R=(d['states']@d['A'].reshape(96,-1)).reshape(-1,925,3)
table=np.stack([metrics(v+R) for v in d['B']])
base=table[:,0,:]
# Rank by residual spread plus a penalty for mean drift. Scores in microtesla equivalents.
target=(table[:,:,1]+table[:,:,2]*.2)*table[:,:,0]*.001+0.1*abs(table[:,:,0]-base[:,None,0])*1000
oracle=np.array([choose(t[0],t,np.arange(len(t))) for t in table])
np.savez_compressed('labels.npz',table=table,target=target,oracle=oracle)
print('Number of simulated cases with a feasible improvement',np.count_nonzero(oracle))

from engine import *
import pandas as pd
torch.manual_seed(42)
torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
d=dict(np.load('simulation.npz'))
y=np.load('labels.npz')['target'].astype('f')
x=features(np.linalg.norm(d['B'][:512],axis=-1),d['mask']).to(dev)
offset=torch.tensor(y[:448].mean(0))
y=(torch.tensor(y[:512])-offset).to(dev)
net=network().to(dev)
print(dev,sum(t.numel() for t in net.parameters()),'parameters')
opt=torch.optim.AdamW(net.parameters(),lr=.004)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100)
best=float('inf');rows=[]
for epoch in range(1,101):
    net.train()
    for idx in torch.randperm(448,device=dev).split(32):
        loss=(net(x[idx])-y[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    sched.step()
    net.eval()
    with torch.no_grad(): val=(net(x[448:])-y[448:]).square().mean().item()
    rows.append([epoch,val])
    if val<best:
        torch.save(dict(weights=net.state_dict(),offset=offset,epoch=epoch),'model.pt')
        best=val
    if epoch%20==0:print(epoch,val)
pd.DataFrame(rows,columns=['epoch','validation_MSE']).to_csv('loss.csv',index=False)

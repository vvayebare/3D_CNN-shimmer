from pathlib import Path
from engine import *
from exchange import design,csv_map,read_shim
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
st.set_page_config(page_title='Lab9 | Simulation',layout='wide')
@st.cache_resource
def resources():
    torch.set_num_threads(2)
    return load()
d,net,offset=resources()
st.title('Lab9 · Shim simulation')
st.caption('Synthetic nine-ring scanner | 12 mm cubes | 6 mm DSV | CPU inference | No measured-map prediction')
k=st.sidebar.selectbox('Held-out simulation',range(512,640))
st.sidebar.write('Split',str(d['split'][k]))
i,b,s,df=design(d,net,offset,k)
st.sidebar.write('Candidate',i)
st.sidebar.write('Occupied slots',len(df))
st.sidebar.download_button('Magnet CSV',df.to_csv(index=False),f'case{k}_magnets.csv')
st.sidebar.download_button('DSV points',Path(__file__).with_name('points_m.txt').read_text(encoding='utf-8'),'points_m.txt')
for title,v in [('base',b),('shim',s),('combined',b+s)]:
    st.sidebar.download_button('Download '+title,csv_map(d['xyz'],v),f'case{k}_{title}.csv')
def show(maps):
    st.dataframe(pd.DataFrame({name:metrics(v) for name,v in maps.items()},index=['Mean mT','RMS ppm','Peak-to-peak ppm']).T)
show({'Before':b,'CNN + 12-candidate check':b+s})
tray,maps,validation=st.tabs(['3D tray','Field slices','COMSOL'])
with tray:
    fig=go.Figure()
    p=d['positions']*1000
    angle=np.linspace(0,2*np.pi,100)
    for u in np.unique(p[:,0]):
        fig.add_trace(go.Scatter3d(x=np.full_like(angle,u),y=47.5*np.cos(angle),z=47.5*np.sin(angle),mode='lines',line=dict(color='#93a4b9',width=3),showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],text=[f'Slot {j}' for j in range(96)],mode='markers',marker=dict(size=3,color='#60758b'),name='Pockets'))
    for row in df.itertuples():
        a=np.deg2rad(row.rotation_X_deg)
        v=np.array(np.meshgrid([-6,6],[-6,6],[-6,6])).reshape(3,-1).T
        corners=v@np.array([[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]])+p[row.slot]
        fig.add_trace(go.Mesh3d(x=corners[:,0],y=corners[:,1],z=corners[:,2],alphahull=0,color='#008d8a' if row.state>0 else '#fb7435',name=f'Slot {row.slot}',hoverinfo='name'))
    fig.update_layout(scene=dict(aspectmode='data',xaxis_title='X mm',yaxis_title='Y mm',zaxis_title='Z mm'),margin=dict(l=0,r=0,t=0,b=0))
    st.plotly_chart(fig)
    st.caption('Teal cubes point outward, orange cubes inward. Rings indicate pocket centres. Dimensions below are in metres.')
    st.dataframe(df)
with maps:
    z=st.slider('Z index',0,12,6)
    st.write('Z (mm)',(z-6)*.5)
    V=[]
    for v in [b,b+s]:
        m=np.linalg.norm(v,axis=1)
        g=np.full((13,)*3,np.nan)
        g[d['mask']]=(m/m.mean()-1)*1e6
        V.append(g[:,:,z].T)
    lim=np.nanmax(np.abs(V))
    for col,img,label in zip(st.columns(2),V,['Before','After']):
        axis=np.arange(-6,7)*.5
        col.plotly_chart(go.Figure(go.Heatmap(x=axis,y=axis,z=img,zmin=-lim,zmax=lim,colorscale='RdBu')).update_layout(title=label+' (ppm)',xaxis_title='X mm',yaxis_title='Y mm'))
with validation:
    st.write('Import shim-only vectors at all 925 points, in metres and tesla. Match the current case and design.')
    f=st.file_uploader('COMSOL text or CSV',type=['txt','csv'],key=str(k))
    if f:
        try:
            v=read_shim(f.getvalue().decode('utf-8-sig'),d['xyz'])
            show({'Base + imported shim':b+v})
            st.write('RMS vector mismatch in µT',float(np.sqrt(np.mean(np.sum((v-s)**2,axis=1)))*1e6))
        except ValueError as exc:st.error(str(exc))

from pathlib import Path
import numpy as np
import pandas as pd
import zipfile,io,json,hashlib
from types import SimpleNamespace
from scipy.optimize import least_squares
from scipy.stats import spearmanr
from astropy.io import fits
base=Path(__file__).resolve().parent
src=base/'input'
dest=base/'replay'
dest.mkdir(exist_ok=True)
c=SimpleNamespace(ra=84.67664,dec=-69.10084)
mu0=np.array([1.654,.573])
km=4.74047046*49.59
def df(p,**kw):
 return pd.read_csv(p,dtype={'source_id':str,'transit_id':str,'solution_id':str},**kw)
def stoop():
 return df(src/'stoop.csv',skiprows=[1])
def vector(s):
    return np.fromstring(str(s).strip('()[]').lower().replace('true','1').replace('false','0'),sep=',')

def build(raw,loose=False):
 rows=[]
 for z in raw.itertuples():
  t,s,a,e,u,cf=map(vector,[z.obs_time_tcb,z.scan_pos_angle,z.centroid_pos_al,z.centroid_pos_error_al,z.used_by_agis_al,z.colour_factor_al])
  m=(e>0)&np.isfinite(a+s+e+t)
  if not loose:m&=(u==1.)
  if not m.any():continue
  psi=np.deg2rad(s[m]);w=e[m]**-2
  def avg(v):return (w@v)/w.sum()
  rows.append([str(z.source_id),str(z.transit_id),2455197.5+(avg(t[m])+z.obs_time_bary_corr)/8.64e13,avg(np.sin(psi)),avg(np.cos(psi)),z.parallax_factor_al,avg(a[m]),1./np.sqrt(w.sum()),m.sum(),avg(cf[m]),z.multipeak,z.blended,z.g_class,z.ac_rate,z.agis_source_excess_noise])
 return pd.DataFrame(rows,columns='source_id tid jd s c pf y e n cf mp blend gate ac excess'.split()).sort_values('jd').reset_index(drop=True)

def groupfit(X,y,e,g):
 inv=np.linalg.pinv(X/e[:,None])/e[None,:]
 v=inv@y
 r=y-X@v
 group,ii=np.unique(g,return_inverse=True)
 contrib=np.stack([(inv[:,ii==i]@r[ii==i]) for i in range(len(group))])
 cov=contrib.T@contrib*(len(y)/(len(y)-np.linalg.matrix_rank(X)))*(len(group)/(len(group)-1))
 return v,cov,r,contrib,inv

def geo(d):
 # Tangent-plane gnomonic positions, in arcsec.
 ra,dc=np.deg2rad([d.ra,d.dec]);ra0,dc0=np.deg2rad([84.67664,-69.10084])
 m=np.cos(dc)*np.cos(ra-ra0)
 den=np.sin(dc0)*np.sin(dc)+np.cos(dc0)*m
 return np.stack([np.cos(dc)*np.sin(ra-ra0)/den,(np.cos(dc0)*np.sin(dc)-np.sin(dc0)*m)/den],axis=-1)*(180*3600/np.pi)

def unit(ra,dec):
 r,d=np.radians([ra,dec])
 s=np.sin(r);co=np.cos(r);sd=np.sin(d);cd=np.cos(d)
 return np.stack([cd*co,cd*s,sd],axis=-1),np.stack([-s,co,np.zeros_like(d)],axis=-1),np.stack([-sd*co,-sd*s,cd],axis=-1)
def centre(pm=mu0):
 r,u,v=unit(c.ra,c.dec)
 return 268.2*r+km*(u*pm[0]+v*pm[1])
def project(a,pm=mu0):
 t=a.copy()
 r,e,n=unit(t.ra.to_numpy(),t.dec.to_numpy())
 row,u,v=unit(c.ra,c.dec)
 V=centre(pm)
 ue,un=t.pmra.to_numpy()*km-e@V,t.pmdec.to_numpy()*km-n@V
 Vrel=e*ue[:,None]+n*un[:,None]
 vel=Vrel@np.array([u,v]).T
 x=geo(t)*49.59/206.264806
 z=(x*vel).sum(axis=1)/((vel**2).sum(axis=1))
 speed=np.linalg.norm(vel,axis=1)
 rproj=np.linalg.norm(x,axis=1)
 theta=np.degrees(np.arctan2(x[:,1],-x[:,0]))%360
 miss=np.linalg.norm(x-z[:,None]*vel,axis=1)
 t['vt']=speed;t['dist']=rproj
 t['age']=z*.97779222;t['miss']=miss
 t['PA']=theta
 t['vx']=vel[:,0];t['vy']=vel[:,1]
 t['x']=x[:,0];t['y']=x[:,1]
 t['vlos_bulk']=r@V
 t['north']=(theta>=20)&(theta<150)
 err = t.pmra_error.to_numpy()*km;er2=t.pmdec_error.to_numpy()*km
 t['err']=np.sqrt((err**2+er2**2)/2)
 t['ev']=speed/t.err
 t['vrad']=(x*vel).sum(axis=1)/rproj
 t['vtan']=(x[:,0]*vel[:,1]-x[:,1]*vel[:,0])/rproj
 return t

def cluster():
 x=df(src/'central.csv')
 q=x[(x.ruwe<1.17)&(abs(x.parallax)<.076)&(x.mp<4)&(np.hypot(x.pmra-1.66,x.pmdec-.60)<.12)]
 return q

def original():
 d=df(src/"mcmc.csv")
 v=stoop()
 return d[['source_id','ra','dec','bp_rp','v_t','t_kin','t_kin_error_min','t_kin_error_plus','v_t_error_min','v_t_error_plus','angle_ejec']].merge(v[['source_id','identifier','runaway_id','spectral_type','v_r','v_r_error','mass_primary','t_evo']]).sort_values('runaway_id')


def group():
 o=original().rename(columns={'source_id':'id3'})
 q=df(src/'matched0.csv')
 m=df(src/'missing.csv').query('g<18')
 assert len(m)==2
 t=pd.concat([q,m],ignore_index=True)
 o['source_id']=o.id3.replace({'4657670347821452416':'4657670347835552256','4657732195327468800':'4657732195341402624'})
 x=o.merge(t,on='source_id',suffixes=['_old',''],validate='one_to_one').sort_values('runaway_id').reset_index(drop=True)
 sep=3600*np.hypot((x.ra-x.ra_old)*np.cos(np.radians(x.dec)),x.dec-x.dec_old)
 assert sep.max()<.05 and len(x)==55
 x['recent']=x.t_kin<1
 assert x.recent.sum()==18
 return x
def raw(sid):
 for p in sorted((src/'epoch').glob('*.zip')):
  with zipfile.ZipFile(p)as z:
   name='EPOCH_ASTROMETRY_Gaia_DR4_'+str(sid)+'.csv'
   if name in z.namelist():return df(z.open(name))
 return None
def pmfit(t,when='late',floor=.07,free=False,clean=False):
 b=t[(t.jd>2457903.) if when=='late' else (t.jd<=2457903.) if when=='early' else np.ones(len(t),bool)]
 if clean:b=b[~(b.mp|b.blend)]
 dt=b.jd.to_numpy()
 if len(b)<10 or np.ptp(dt)<365.25:return None
 dt=(dt-np.mean(dt))/365.25
 s=b.s.to_numpy();co=b.c.to_numpy()
 X=np.column_stack([dt*s,dt*co,s,co])
 y=b.y.to_numpy()-b.pf.to_numpy()*.0202
 if free:X=np.column_stack([X,b.pf.to_numpy()])
 if np.linalg.matrix_rank(X)<X.shape[1]:return None
 e=np.hypot(b.e.to_numpy(),floor)
 v,B,res,con,op=groupfit(X,y,e,np.floor(b.jd.to_numpy()))
 formal=(op*e)@(op*e).T
 return dict(N=len(b),CCD=b.n.sum(),multi=b.mp.sum(),days=len(con),span=np.ptp(dt),pmra=v[0],pmdec=v[1],pmra_error=np.sqrt(B[0,0]),pmdec_error=np.sqrt(B[1,1]),offdiag=B[0,1],fee=formal[0,0],fen=formal[0,1],fnn=formal[1,1],rms=np.std(res),cond=np.linalg.cond(X/e[:,None]))
def table(x,allraw,mode,**kw):
 out=[]
 for r in x.itertuples():
  d=allraw.get(r.source_id)
  if d is None:continue
  t=pmfit(d,mode,**kw)
  if t is not None:out.append(dict(source_id=r.source_id,**t))
 if not out:return x.iloc[:0]
 z=pd.DataFrame(out)
 # The errors and offdiag use integer JD groups. fee, fen, fnn are formal.
 z['pmra_pmdec_corr']=z.offdiag/(z.pmra_error*z.pmdec_error)
 catalog=x.rename(columns={'pmra_pmdec_corr':'catalog_pmra_pmdec_corr'})
 return catalog.drop(columns=['pmra','pmdec','pmra_error','pmdec_error']).merge(z,how='inner',on='source_id')
def arr(d):
 V=d[['vx','vy']].to_numpy()
 s=d[['x','y']].to_numpy()
 n=s/np.linalg.norm(s,axis=1)[:,None]
 U=n*d.v_t.to_numpy()[:,None]
 return V,s,n,U
def rate(V,U):
 H=U-U.mean(axis=0)
 return (V*H).sum()/(H*H).sum()
def summary(d):
 V,s,n,U=arr(d)
 a=rate(V,U)
 j=np.array([rate(np.delete(V,i,axis=0),np.delete(U,i,axis=0)) for i in range(len(V))])
 unit=rate(V,n)
 b=rate(V,s)
 vr=(V*n).sum(axis=1)
 pos=s-s.mean(axis=0)
 vel=V-V.mean(axis=0)
 t=np.sum(pos*vel)/np.sum(vel**2)
 R=np.sqrt(np.mean(np.sum(pos**2,axis=1)))
 Rmin=np.sqrt(np.mean(np.sum((pos-vel*t)**2,axis=1)))
 R18=np.sqrt(np.mean(np.sum((pos-vel*1.8/.97779222)**2,axis=1)))
 R02=np.sqrt(np.mean(np.sum((pos-vel*.2/.97779222)**2,axis=1)))
 return dict(n=len(V),slope=a,star_err=np.std(j)*np.sqrt(len(j)-1),loo_min=j.min(),loo_max=j.max(),unit=unit,unit_ratio=unit/rate(U,n),speed_median=np.median(d.vt),v_orig_median=np.median(d.v_t),radial_median=np.median(vr),rate_Myr=b/.97779222,Tmin_Myr=t*.97779222,R=R,Rmin=Rmin,R18=R18,R02=R02,fast=(d.vt>27.6).sum(),nrad=(vr>0.).sum(),impact5=((d.vt>27.6)&(d.miss<5)&(d.age>0)&(d.age<3)).sum())
def results(inputs):
 o=[]
 for key,d in inputs.items():
  for tag,mask in [('recent',d.recent),('earlier',~d.recent)]:
   t=d[mask]
   if len(t)<3:continue
   o.append(dict(which=key,cohort=tag,**summary(t)))
 return pd.DataFrame(o)
def analysis(x,allraw):
 ctr=cluster()
 pc=ctr[['pmra','pmdec']].median().to_numpy()
 p=project(x,pc)
 pri=x[x.runaway_id>2]
 cat=p[p.runaway_id>2]
 late=project(table(pri,allraw,'late'),pc)
 Z={'late':late,'all':project(table(pri,allraw,'all'),pc),'early':project(table(pri,allraw,'early'),pc),'catalog':cat,'catalog55':p,'cat_old_origin':project(pri,mu0),'late_old_origin':project(table(pri,allraw,'late'),mu0)}
 for tag,kw in [('free',dict(free=True)),('no_floor',dict(floor=0.)),('large_floor',dict(floor=.25)),('clean',dict(clean=True))]:
  Z[tag]=project(table(pri,allraw,'late',**kw),pc)
 Z['no_830']=late[late.runaway_id!=14]
 Z['omit_reference_overlap']=project(table(pri,allraw,'late'),ctr[~ctr.source_id.isin(x.source_id)][['pmra','pmdec']].median().to_numpy())
 Z['omit_relabels']=late[late.id3==late.source_id]
 Z['late_strict']=late[(late.ruwe<1.2)&(late.mp<5)]
 Z['late_velocity']=late[late.v_r.notna()]
 Z['late_bright']=late[late.g<15.5]
 Z['late_slow']=late[late.v_t<90]
 return results(Z),Z,pc

def contrast(d):
 # Use separate intercepts for both labels. The statistic is beta_earlier - beta_recent.
 rng=np.random.default_rng(2026121802)
 info=[]
 for m in [~d.recent,d.recent]:
  a=d[m].copy()
  V,s,n,U=arr(a)
  h=U-U.mean(axis=0)
  alpha=rate(V,U)
  res=(V-V.mean(axis=0))-h*alpha
  score=np.sum(h*res,axis=1)/np.sum(h*h)
  info.append((alpha,score,rng.choice([-1.,1.],size=(len(a),9999)),h,V))
 null=info[0][1]@info[0][2]-info[1][1]@info[1][2]
 observed=info[0][0]-info[1][0]
 # Unit differential injected along the old-group prediction at exactly the same sampling. Recompute the slope on perturbed vectors.
 test=[]
 for i,(alpha,score,signs,h,V) in enumerate(info):
  residual=V-V.mean(axis=0)-alpha*h
  fake=V.mean(axis=0)[None,:,None]+residual[:,:,None]*signs[:,None,:]+h[:,:,None]*(float(i==0)+.5)
  test.append(np.einsum('ijk,ij->k',fake,h)/(h*h).sum())
 inj=test[0]-test[1]
 assert np.allclose(inj,1.+null,atol=1.e-10)
 pergroup={}
 for tag,(alpha,score,signs,h,V)in zip(['earlier','recent'],info):
  # Same residual signs and star sets as the contrast. Here location is immaterial.
  scatter=score@signs
  pergroup[tag]=dict(zero_hits=int((abs(scatter)>=abs(alpha)).sum()),sd=scatter.std(ddof=1))
 return dict(observed=observed,earlier=info[0][0],recent=info[1][0],n=len(null),hits_one_tail=int((null>=observed).sum()),hits_two_tail=int((abs(null)>=abs(observed)).sum()),sd=null.std(ddof=1),injection_mean=inj.mean(),injection_sd=inj.std(ddof=1),q025=np.quantile(inj,.025),q975=np.quantile(inj,.975),marginal=pergroup)
def scalar_stats(d):
 # Fixed reference summaries are secondary. Evaluate sign counts explicitly without assigning another detection probability.
 out=[]
 for label,m in [('earlier',~d.recent),('recent',d.recent)]:
  a=d[m]
  V,s,n,U=arr(a)
  projected=(n*V).sum(axis=1)
  ratio=projected/a.v_t.to_numpy()
  du=V-U
  vt=np.linalg.norm(V,axis=1)
  rv=(a.v_r-a.vlos_bulk).to_numpy()
  out.append([label,len(a),sum(projected>0),sum(projected>27.6),sum(ratio>.5),np.median(ratio),np.mean(ratio),np.median(projected),np.median(abs(a.vtan)),np.median(np.linalg.norm(du,axis=1)),np.sum(np.isfinite(rv)),np.nanmedian(abs(rv)),np.nanmedian(np.hypot(rv,vt))])
 return pd.DataFrame(out,columns='label n positive out27 half median_fraction mean_fraction median_radial median_cross median_residual nrv median_absRV median_total'.split())
def revisit(x,Z,pc):
 rows=[]
 for k in ['late','no_830','all','early','catalog','catalog55','cat_old_origin','late_old_origin','late_strict','late_velocity']:
  a=scalar_stats(Z[k]);a['which']=k;rows.append(a)
 f=pd.concat(rows,ignore_index=True)
 f.to_csv(dest/'projections.csv',index=False)
 results=contrast(Z['late'])
 (dest/'contrast.json').write_text(json.dumps(results,indent=2,sort_keys=True),'ascii')
 return f,results
def extra():
 la=df(src/'lin_matches.csv')
 a=cluster()
 pc=a[['pmra','pmdec']].median().to_numpy()
 t=project(la,pc)
 t['prior']=t.source_id.isin(original().source_id)
 cut=(t.vt>42)&(t.ev>5)&(t.vt<440)&(t.miss<9)&(abs(t.age)<3)
 cand=t[cut].sort_values('miss').copy()
 cand.to_csv(dest/'spectral_control.csv',index=False)
 k=t[(t.vt>27.6)&(t.ev>4)&(t.vt<260)&(t.dist<225)].copy()
 k.to_csv(dest/'field.csv',index=False)
 z=t[t.name=='VFTS 328']
 r=z.iloc[0]
 rows=[]
 for name,motion in [('base',pc),('published',mu0),('mean',a[['pmra','pmdec']].mean().to_numpy())]+[(f'r{lim}',a.loc[np.linalg.norm(geo(a),axis=1)<lim,['pmra','pmdec']].median().to_numpy())for lim in (30,45,65,90)]:
  q=project(z,motion).iloc[0]
  delta=310.3-q.vlos_bulk
  rows.append([name,*motion,q.dist,q.vx,q.vy,q.vt,q.vtan,q.age,q.miss,delta,np.hypot(q.vt,delta),q.age*delta/.97779222])
 d=pd.DataFrame(rows,columns='reference east north R_pc vx vy vt cross age miss RVoffset v3 required_depth'.split())
 d.to_csv(dest/'vfts328.csv',index=False)
 # Sensitivity to formal motion errors and resampling the reference stars, no truncation on impact distance.
 rng=np.random.default_rng(310328)
 M=30000
 ma=a[['pmra','pmdec']].to_numpy()
 cc=np.median(ma[rng.integers(len(ma),size=(M,len(ma)))],axis=1)
 w=np.array([r.pmra_error,r.pmdec_error])
 B=np.outer(w,w)*np.array([[1.,r.pmra_pmdec_corr],[r.pmra_pmdec_corr,1.]])
 raw=rng.multivariate_normal([r.pmra,r.pmdec],B,size=M)
 k0=np.array([r.vx,r.vy])
 res=raw-np.array([r.pmra,r.pmdec])-(cc-pc)
 noise=rng.normal(size=res.shape)
 errors=[]
 for syst in [0.,.01,.02,.04]:
  v=k0+(res+syst*noise)*km
  p=np.array([r.x,r.y])
  dt=(v@p)/np.sum(v*v,axis=1)
  miss=np.linalg.norm(p-v*dt[:,None],axis=1)
  speeds=np.linalg.norm(v,axis=1)
  errors.append([syst,*np.quantile(dt*.97779222,[.16,.5,.84]),*np.quantile(miss,[.16,.5,.84]),*np.quantile(speeds,[.16,.5,.84]),np.mean((dt>0)&(miss<5)),np.mean((dt>0)&(miss<1))])
 ee=pd.DataFrame(errors,columns='sys t16 t50 t84 d16 d50 d84 v16 v50 v84 within5 within1'.split())
 ee.to_csv(dest/'vfts328_scatter.csv',index=False)
 return d,ee

from scipy.ndimage import gaussian_filter1d
def widths():
 # Fixed 238 km/s from the published rotational broadening measurement. No imposed orbital solution.
 q=np.arange(-1200,1201)
 x=np.sqrt(np.clip(1.-(q/238.)**2,0.,1.))
 p=gaussian_filter1d(x+np.pi*x*x/4.,44.)
 return q,p/p.max()
def measure(w,y,e,c,mask=True):
 # Both wavelengths are in air, in angstroms. The grid is heliocentric.
 v=(w/c-1.)*299792.458
 ok=(abs(v-280)<590)&np.isfinite(w+y+e)&(e>0)
 if mask:ok&=(abs(v-266)>64.)
 if ok.sum()<40:return
 scale=np.median(y[ok])
 if scale<=0:return
 f=y[ok]/scale
 u=v[ok];et=e[ok]/scale
 q,p=widths()
 def residual(x):
  b,s,h,v0=x
  return (f-b-s*(u-280)/500.+h*np.interp(u-v0,q,p))/et
 a=least_squares(residual,[1.,0.,.11,282.],bounds=([.6,-.3,0.,80.],[1.4,.3,.60,500.]),loss='soft_l1',f_scale=2.)
 B=np.linalg.pinv(a.jac.T@a.jac)
 return [a.x[-1],np.sqrt(B[-1,-1])*max(1.,np.sqrt(2*a.cost/(len(u)-4))),a.x[2]]
def rv328():
 cat=df(src/'eso.csv')
 vals=[]
 for r in cat.itertuples():
  name=r.dp_id.replace(':','')+'.fits'
  with fits.open(src/'spec'/name,memmap=False)as h:
   assert h[0].header['INSTRUME']=='GIRAFFE'
   assert h[0].header['SPECSYS']=='HELIOCEN'
   assert h[1].header['TUCD1']=='em.wl;obs.atmos'
   assert h[1].header['TTYPE1']=='WAVE' and h[1].header['TUNIT1']=='nm'
   z=h[1].data[0]
   w=z['WAVE'].astype(float)*10
   f=z['FLUX_REDUCED'].astype(float);e=z['ERR_REDUCED'].astype(float)
  for line in (4026.19,4143.76,4387.93,4471.48,4541.59,4713.15,4921.93,6678.15):
   mask=measure(w,f,e,line)
   if mask is None:continue
   raw=measure(w,f,e,line,mask=False)
   vals.append([name,r.proposal_id,(r.t_min+r.t_max)/2,r.snr,'HELIOCEN',line,*mask,*raw])
 x=pd.DataFrame(vals,columns='file run mjd snr specsys line velocity se depth unmasked se2 depth2'.split())
 x.to_csv(dest/'helium.csv',index=False)
 return x

def cond_error(d):
 V,s,n,U=arr(d)
 h=U-U.mean(axis=0)
 w=h/(h*h).sum()
 r,e,f=unit(d.ra.to_numpy(),d.dec.to_numpy())
 _,u,v=unit(c.ra,c.dec)
 a=w[:,0]*km*(e@u)+w[:,1]*km*(e@v)
 b=w[:,0]*km*(f@u)+w[:,1]*km*(f@v)
 def prop(ee,en,nn):
  return np.sqrt(np.sum(a*a*ee+2*a*b*en+b*b*nn))
 # Sensitivity to quoted speed errors, projected with unit transmission. Holding regressor fixed.
 fixed=np.sqrt(np.sum(((w*n).sum(axis=1)*(d.v_t_error_min+d.v_t_error_plus)*.5)**2))
 return dict(slope=rate(V,U),independent_fit=prop(d.fee,d.fen,d.fnn),
  day_grouped=prop(d.pmra_error**2,d.offdiag,d.pmdec_error**2),old_speed_scale=fixed)
def compare_windows(x,Z,pc):
 rows=[]
 for k in ['late','no_830','all','early','clean','late_strict','late_velocity']:
  a=Z[k]
  for label,m in [('earlier',~a.recent),('recent',a.recent)]:
   rows.append(dict(which=k,cohort=label,**cond_error(a[m])))
  if k in ['late','all','early']:a.to_csv(dest/(k+'.csv'),index=False)
 pd.DataFrame(rows).to_csv(dest/'conditional_errors.csv',index=False)
 old=df(src/'dr3.csv').rename(columns={'source_id':'id3'})
 old=pd.concat([old,df(src/'dr3extra.csv').rename(columns={'source_id':'id3'})],ignore_index=True).drop_duplicates('id3')
 pri=x[x.runaway_id>2]
 base=pri[['id3','runaway_id','identifier','source_id','t_kin','v_t','recent']].merge(old,on='id3',validate='one_to_one')
 assert len(base)==53
 out=[]
 for label,a in [('dr3',project(base,mu0)),('dr3_newref',project(base,pc)),('catalog',Z['catalog']),('early',Z['early']),('late',Z['late']),('all',Z['all'])]:
  z=a[['source_id','identifier','runaway_id','recent','v_t','t_kin','vx','vy','vrad','vtan','vt','err','age','miss','dist','pmra','pmdec','pmra_error','pmdec_error']].copy()
  z['window']=label
  out.append(z)
 allw=pd.concat(out,ignore_index=True)
 allw.to_csv(dest/'motions.csv',index=False)
 return allw
def additional_stars(pc):
 x=df(src/'lin_matches.csv')
 la=[]
 for line in (src/'lin0.txt').read_text('latin1').splitlines():
  if line[:4].isdigit():la.append([int(line[:4]),line[7:36].strip(),line[37:56].strip(),line[59:89].strip()])
 l=pd.DataFrame(la,columns='ix name source_id SpT'.split())
 matches=l.merge(pd.concat([df(src/f'linco{n}.csv')for n in range(0,len(l),400)],ignore_index=True),on='source_id')
 assert x.source_id.tolist()==matches.source_id.tolist()
 t=x[x.name.isin(['VFTS 328','VFTS 126','VFTS 607','VFTS 703'])]
 a={s:build(raw(s))for s in t.source_id}
 z=[]
 for mode in ['early','late','all']:
  d=project(table(t,a,mode),pc)
  d['window']=mode
  z.append(d)
 res=pd.concat(z,ignore_index=True)
 res.to_csv(dest/'supplementary_windows.csv',index=False)
 field=pd.concat([df(src/(k+'.csv')) for k in ['outer','fast']],ignore_index=True).drop_duplicates('source_id')
 v=project(field,pc)
 v['old']=v.source_id.isin(group().source_id)
 cut=(v.age>0)&(v.age<3.0)&(v.ev>5)&(v.vt>42)&(v.vt<440)&(v.miss<9)
 v[cut].sort_values('miss').to_csv(dest/'initial_screen.csv',index=False)
 return t,res
def hst_check(x,Z,t):
 p=src/'azhst18.tsv'
 rows=[l for l in p.read_text('utf8').splitlines() if not l.startswith('#') and '\t' in l]
 h=pd.read_csv(io.StringIO('\n'.join([rows[0]]+rows[3:])),sep='\t',skipinitialspace=True)
 assert len(h)==7505
 # The tabulated motions use east and north, despite increasing pixel X towards the west.
 # Platais+ 2018 table 4 gives (-6.30,-0.56) arcmin for westward escapee 259107.
 anchor=h[h.ID==259107].iloc[0]
 assert anchor['px-m']<0 and anchor.RAJ2000<c.ra
 out=[]
 for r in list(x.itertuples())+list(t.itertuples()):
  sep=3600.*np.hypot((h.RAJ2000-r.ra)*np.cos(np.radians(r.dec)),h.DEJ2000-r.dec)
  if sep.min()>.10:continue
  assert (sep<.10).sum()==1
  star=h.iloc[sep.argmin()]
  nearby=h[(sep>1.)&(sep<45.)]
  for col in ['m','u','a']:
   if col!='m'and star['n-'+col]==0:continue
   p,q='px-'+col,'py-'+col
   refs=nearby if col=='m'else nearby[nearby['n-'+col]>0]
   vx,vy=km*(star[[p,q]].to_numpy()-refs[[p,q]].median().to_numpy())
   out.append([r.source_id,getattr(r,'runaway_id',0),getattr(r,'identifier',getattr(r,'name','')),int(star.ID),sep.min(),col,len(refs),int(star.Flag),star[p],star[q],star['e_'+p],star['e_'+q],vx,vy])
 m=pd.DataFrame(out,columns='source_id runaway_id name ID sep mode nref flag pm_e pm_n e_pm_e e_pm_n vx vy'.split())
 z=Z['late'][['source_id','x','y','v_t','recent']].copy()
 y=m.merge(z,how='left',on='source_id')
 dist=np.hypot(y.x,y.y)
 y['outward']=(y.x*y.vx+y.y*y.vy)/dist
 y['north_expected']=y.v_t*y.y/dist
 y.to_csv(dest/'hst_relative.csv',index=False)
 return y

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172c42';teal='#08766b';red='#b24d2b';dark='#536784'
def styling():
 plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':'#cbd3db','axes.spines.top':False,'axes.spines.right':False,'xtick.color':ink,'ytick.color':ink,'axes.titlesize':12,'axes.titlepad':11,'axes.axisbelow':True})
def save(fig,path,dpi=130):
 fig.savefig(dest/path,dpi=dpi,bbox_inches='tight',pad_inches=.22,facecolor='white')
 plt.close(fig)
def marker_widths(ax,x,y):
 # Cap marker widths in points by the nearest separation on the page.
 # Use square bounding boxes for both symbols and keep exact data coordinates.
 xy=ax.transData.transform(np.column_stack([x.ravel(),y.ravel()]))*72/ax.figure.dpi
 gap=np.max(np.abs(xy[:,None]-xy[None,:]),axis=2)
 np.fill_diagonal(gap,np.inf)
 width=np.minimum(4.6,.70*gap.min(axis=1)).reshape(x.shape)
 # A white underlay separates the measurements from the fitted lines.
 ax.scatter(x.ravel(),y.ravel(),s=(width.ravel()+1.6)**2,marker='s',c='white',lw=0,zorder=2.5)
 return width
def mainfigure(R,Z,control):
 styling()
 fig=plt.figure(figsize=(12.6,8.6))
 gs=fig.add_gridspec(2,2,left=.08,right=.968,top=.858,bottom=.135,hspace=.49,wspace=.265)
 fig.text(.055,.949,'R136   |   How much of the ejection pattern persists?',weight='bold',size=19)
 fig.text(.055,.904,'53 published candidates   /   post-DR3 Gaia along-scan positions   /   1 Myr division fixed from published flight times',size=11,color=dark)
 for i,(tag,label,color)in enumerate([('earlier','Earlier cohort',teal),('recent','Recent cohort',red)]):
  ax=fig.add_subplot(gs[0,i])
  d=Z['late'];a=d[d.recent==(i==1)]
  V,s,n,U=arr(a)
  h=U-U.mean(axis=0);v=V-V.mean(axis=0)
  alpha=rate(V,U)
  p=R[(R.which=='late')&(R.cohort==tag)].iloc[0]
  extent=max(130,20*np.ceil(max(np.amax(abs(h)),np.amax(abs(v)))/20))
  ax.axhline(0,color='#d1dce4',lw=.8);ax.axvline(0,color='#d1dce4',lw=.8)
  grid=np.array([-extent,extent])
  ax.plot(grid,grid,c=dark,lw=1,ls='--',label='Unit slope')
  ax.plot(grid,alpha*grid,c=color,lw=2)
  ax.set(xlim=(-extent,extent),ylim=(-extent,extent),xlabel='Centered prediction (km/s)',ylabel='Centered measurement (km/s)')
  width=marker_widths(ax,h,v)
  ax.scatter(h[:,0],v[:,0],s=width[:,0]**2,c=color,lw=0,label='East',zorder=3)
  ax.scatter(h[:,1],v[:,1],s=(.82*width[:,1])**2,lw=.18*width[:,1],edgecolor=color,facecolor='white',marker='s',label='North',zorder=3)
  ax.set_title(f'{label}   /   {len(a)} stars      {alpha:.2f} ± {p.star_err:.2f}',loc='left')
  if i:
   idx=np.where(a.runaway_id==14)[0][0]
   ax.annotate('VFTS 830',(h[idx,0],v[idx,0]),xytext=(10,100),arrowprops=dict(arrowstyle='->',color=dark,shrinkB=5),size=9)
  else:ax.legend(loc='lower right',fontsize=8,ncol=1,frameon=False,scatterpoints=1)
 ax=fig.add_subplot(gs[1,0])
 variants=['early','late','free','clean','no_830','all','catalog']
 for i,(tag,color)in enumerate([('earlier',teal),('recent',red)]):
  tab=R[R.cohort==tag].set_index('which').loc[variants]
  ax.errorbar(tab.slope,np.arange(7)+(i-.5)*.24,xerr=tab.star_err,fmt='o',ms=5,c=color,capsize=2,lw=1.4,label=tag.capitalize())
 for value in (0,1):ax.axvline(value,color=dark,ls='--',lw=.8,zorder=1.6)
 ax.set_yticks(range(7),['Early','Late','Free parallax','Clean visits','Omit 830','Full fit','DR4 catalog'])
 ax.set_ylim(6.6,-.6);ax.set_xlim(-.19,1.3);ax.set_xlabel('Slope with star jackknife uncertainty')
 ax.set_title('Sensitivity to the fit and to one star',loc='left')
 ax.grid(axis='y',color='#e4eaee')
 ax=fig.add_subplot(gs[1,1])
 a=Z['late']
 ax.axhline(0,lw=.9,c=dark);ax.plot([0,185],[0,185],ls='--',color=dark,lw=1.)
 ax.update_datalim(a[['v_t','vrad']].to_numpy())
 ax.autoscale_view()
 width=marker_widths(ax,a.v_t.to_numpy(),a.vrad.to_numpy())
 for i,(tag,color)in enumerate([('earlier',teal),('recent',red)]):
  mask=a.recent==(i==1)
  m=a[mask]
  ax.scatter(m.v_t,m.vrad,c=color,label=tag.capitalize(),s=width[mask]**2,lw=0,zorder=3)
 ax.set(xlabel='Published transverse speed (km/s)',ylabel='Outward component (km/s)')
 ax.set_title('Fixed local reference   /   secondary',loc='left')
 ax.legend(frameon=False,fontsize=9,loc='lower right')
 fig.text(.054,.046,f"Earlier minus recent = {control['observed']:.3f}.   Matched two-sided null count {control['hits_two_tail']:,} / 9,999.   The cohort difference is inconclusive.",weight='bold',size=11)
 save(fig,'expansion.png',dpi=390)
def sidefigure(y,z,rv,ee):
 fig=plt.figure(figsize=(12.6,8.5))
 gs=fig.add_gridspec(2,2,left=.08,right=.97,top=.844,bottom=.126,hspace=.51,wspace=.29)
 fig.text(.052,.95,'R136   |   External checks and a candidate trajectory',weight='bold',size=18)
 fig.text(.052,.907,'HST proper motions use a local reference. VFTS 328 was selected from DR4 and is outside both published cohorts.',size=11,color=dark)
 ax=fig.add_subplot(gs[0,0])
 a=y[(y.recent==True)&(y['mode']=='m')].sort_values('runaway_id')
 b=y[(y.recent==True)&(y['mode']=='u')].set_index('ID').reindex(a.ID)
 q=np.arange(len(a))
 ax.axhline(0,c=dark,lw=.7)
 for offset,m,color,v,title in [(-.27,'x',ink,a.v_t,'Predicted'),(0,'o',teal,a.outward,'Combined'),(.27,'s',red,b.outward,'WFC3')]:
  ax.plot(q+offset,np.array(v),marker=m,ls='none',c=color,ms=5,label=title)
 ax.set_xlim(-.55,len(a)-.45)
 ax.set_xticks(q,a.runaway_id)
 ax.set(xlabel='Published runaway ID',ylabel='Outward speed (km/s)',ylim=(-66,105))
 ax.set_title('HST overlap   /   recent cohort',loc='left')
 ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper center')
 ax=fig.add_subplot(gs[0,1])
 for tag,color in [('early',dark),('late',red),('all',teal)]:
  r=z[(z.name=='VFTS 328')&(z.window==tag)].iloc[0]
  t=np.linspace(0,2.1,100)
  track='Full-epoch fit' if tag=='all' else tag.capitalize()
  label=f'{track}    {r.miss:.3f} pc' if r.age>0 else 'Early    inbound'
  ax.plot(r.x-r.vx*t/.97779222,r.y-r.vy*t/.97779222,color=color,lw=2,label=label)
  if r.age>0:ax.scatter(r.x-r.vx*r.age/.97779222,r.y-r.vy*r.age/.97779222,c=color,s=24,zorder=3)
 ax.plot(0,0,marker='o',ls='none',mfc='none',mec=ink,ms=11,label='R136 center',zorder=4)
 ax.scatter(r.x,r.y,c=ink,s=33,zorder=4,label='VFTS 328 today')
 ax.set_aspect('equal',adjustable='box',anchor='W')
 ax.set_xlim(-95,95)
 ax.set(xlabel='East offset (pc)',ylabel='North offset (pc)')
 ax.set_title('VFTS 328   /   2.1 Myr backward',loc='left')
 ax.legend(loc='center left',bbox_to_anchor=(1.03,.5),frameon=False,fontsize=9,labelspacing=1.1)
 ax=fig.add_subplot(gs[1,0])
 spectra=rv[rv.line==4387.93].sort_values(['mjd','file']).reset_index(drop=True)
 for i,(p,a)in enumerate(spectra.groupby(spectra.run.str[:10])):
  ax.scatter(a.index+1,a.velocity,s=24,color=[teal,red][i],label=p,zorder=3)
 ax.axhline(310.3,c=ink,ls='--',lw=1,label='Published star RV')
 ax.axhline(267.68,c=dark,lw=1,label='Projected bulk')
 ax.set_xticks([1,7,13,19,25,31,37])
 ax.set(xlabel='Spectrum in chronological order',ylabel='Heliocentric velocity (km/s)')
 ax.set_title('GIRAFFE   /   VFTS 328, masked He I 4387.93',loc='left')
 ax.legend(frameon=False,fontsize=8,ncol=2,loc='lower left')
 ax.set_ylim(244,rv.loc[rv.line==4387.93,'velocity'].max()+10)
 ax=fig.add_subplot(gs[1,1])
 q=1000*ee.sys
 ax.fill_between(q,ee.d16,ee.d84,color='#dceee9',label='16th to 84th percentile')
 ax.plot(q,ee.d50,color=teal,marker='o',label='Median')
 ax.axhline(5,color=dark,lw=.9,ls='--',label='5 pc',zorder=1.5)
 ax.set(xlabel='Added motion scatter per axis (microarcsec/yr)',ylabel='Closest approach (pc)',ylim=(0,ee.d84.max()*1.08))
 ax.set_title('VFTS 328   /   DR4 catalog sensitivity',loc='left')
 ax.legend(frameon=False,fontsize=8,loc='upper left')
 fig.text(.052,.038,'The radial excess is consistent with published spectroscopy. A close encounter with R136 is uncertain.',size=11,weight='bold')
 save(fig,'external.png')
def main():
 h=json.loads((src/'hashes.json').read_bytes())
 for k,v in h.items():assert hashlib.sha256((src/k).read_bytes()).hexdigest()==v,k
 x=group()
 D={s:build(raw(s))for s in x[x.runaway_id>2].source_id}
 R,Z,pc=analysis(x,D)
 assert len(Z['late'])==53
 R.to_csv(dest/'cohorts.csv',index=False)
 cluster().to_csv(dest/'reference.csv',index=False)
 compare_windows(x,Z,pc)
 a,ct=revisit(x,Z,pc)
 q,ee=extra()
 t,res=additional_stars(pc)
 y=hst_check(x,Z,t)
 rv=rv328()
 mainfigure(R,Z,ct)
 sidefigure(y,res,rv,ee)
 print(f"Inputs {len(h)}. Stars {len(Z['late'])}. Visits {Z['late'].N.sum()}. Earlier {ct['earlier']:.6f}. Recent {ct['recent']:.6f}. Matched null {ct['hits_two_tail']}/{ct['n']}. Injection {ct['injection_mean']:.5f}.")
if __name__=='__main__':main()


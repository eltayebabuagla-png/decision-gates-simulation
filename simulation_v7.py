import numpy as np
from scipy.stats import t, norm
from scipy.optimize import brentq
import matplotlib.pyplot as plt
R=10000
rng=np.random.default_rng(20261208)
# n, correlations, reliability, unit nonresponse, residual correlation, ordinal, cluster size, ICC, analysis
scenarios=[
    ('Null',150,0,0,1,0,0,False,1,0,'individual'),
    ('Weak',150,.1,.1,1,0,0,False,1,0,'individual'),
    ('Moderate',150,.3,.3,1,0,0,False,1,0,'individual'),
    ('Strong',150,.5,.5,1,0,0,False,1,0,'individual'),
    ('Residual correlation',150,.3,.3,1,0,.5,False,1,0,'individual'),
    ('Unequal effects',150,.3,.1,1,0,.5,False,1,0,'individual'),
    ('Ordinal q=.90',150,.3,.3,.9,0,.5,True,1,0,'individual'),
    ('Ordinal q=.60',150,.3,.3,.6,0,.5,True,1,0,'individual'),
    ('Ordinal nonresponse',150,.3,.3,.9,.2,.5,True,1,0,'individual'),
    ('Cluster null',150,0,0,1,0,0,False,5,.1,'robust'),
    ('Cluster moderate',150,.3,.3,1,0,0,False,5,.1,'robust'),
    ('Between-group',150,.3,.3,1,0,0,False,5,.1,'means'),
    ('Large clusters',150,.3,.3,1,0,0,False,15,.3,'robust'),
    ('Combined',150,.3,.3,.9,.2,.5,True,5,.1,'robust'),
    ('Combined larger',300,.3,.3,.9,.2,.5,True,5,.1,'robust')]
def run(s):
    name,n,a,b,q,missing,delta,ordinal,m,icc,method=s
    g=n//m; output=[]
    for start in range(0,R,200):
        k=min(200,R-start)
        z=np.sqrt(1-icc)*rng.normal(size=(k,g,m,3))+np.sqrt(icc)*rng.normal(size=(k,g,1,3))
        x,e,f=np.moveaxis(z,-1,0); f=delta*e+np.sqrt(1-delta**2)*f
        v=np.stack([x,a*x+np.sqrt(1-a*a)*e,b*x+np.sqrt(1-b*b)*f],-1)
        if ordinal:
            loading=np.sqrt(q/(8-7*q))
            items=loading*v[...,None]+np.sqrt(1-loading**2)*rng.normal(size=v.shape+(8,))
            v=np.digitize(items,[-.84,-.25,.25,.84]).mean(-1)
        keep=rng.random(v.shape[:-1])>=missing
        if method=='means':
            count=keep.sum(2); v=(v*keep[...,None]).sum(2)[:,:,None,:]/np.maximum(count[:,:,None,None],1); keep=(count>0)[:,:,None]
        nn=keep.sum((1,2)); active=keep.any(2).sum(1)
        w=(v-(v*keep[...,None]).sum((1,2))[:,None,None,:]/nn[:,None,None,None])*keep[...,None]
        xx=(w[...,0]**2).sum((1,2)); xy=(w[...,0,None]*w[...,1:]).sum((1,2)); yy=(w[...,1:]**2).sum((1,2)); r=xy/np.sqrt(xx[:,None]*yy)
        if method=='robust':
            slope=xy/xx[:,None]; residual=w[...,1:]-w[...,0,None]*slope[:,None,None,:]
            scores=(w[...,0,None]*residual).sum(2)
            variance=(scores**2).sum(1)/xx[:,None]**2*(active/(active-1)*(nn-1)/(nn-2))[:,None]
            p=2*t.sf(abs(slope)/np.sqrt(variance),active[:,None]-1)
        else:
            p=2*t.sf(abs(r)*np.sqrt((nn[:,None]-2)/(1-r*r)),nn[:,None]-2)
        reject=(p<=.025)|((p<=.05)&(p.min(1)[:,None]<=.025))
        output.append(np.column_stack([r,reject,reject.any(1),reject.all(1),nn]))
    return np.concatenate(output).mean(0)
def power(n,r,alpha):
    mu=np.sqrt(n-3)*np.arctanh(r); c=norm.ppf(1-alpha/2)
    return norm.sf(c-mu)+norm.cdf(-c-mu)

# ===========================================================================
# V7 additions
#  * run2: clustered individual-level OLS slope with CR1 (t, G-1 df) and a
#    restricted wild cluster bootstrap-t (Webb weights, B=399, so that
#    alpha*(B+1) is an integer for alpha = .025 and .05).
#  * separate ICC for the predictor (icc_x) and for the residuals (icc_e)
#  * item-level missingness (scores are means of the available items; a
#    respondent with a construct lacking all items is dropped)
#  * nonrandom unit nonresponse (drop probability decreasing in the latent PG)
# The first 15 scenarios above are the v6 scenarios and reproduce
# results_v6.txt exactly. Every v7 scenario has its own generator
# default_rng([20261209, index]) so it can be rerun alone.
# ===========================================================================
from scipy.special import expit
WEBB=np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)])
def drop_intercept(rate,lam):
    """a0 such that mean(expit(a0 - lam*Z)) = rate for Z ~ N(0,1)."""
    nodes,wts=np.polynomial.hermite_e.hermegauss(80); wts=wts/wts.sum()
    return brentq(lambda a0:(wts*expit(a0-lam*nodes)).sum()-rate,-12,12)
def run2(s, rng, B=399, chunk=100):
    if len(s)==10:
        name,n,a,b,q,missing,delta,ordinal,m,icc=s; icc_x=icc_e=icc; item_missing=0; lam=0
    else:
        name,n,a,b,q,missing,delta,ordinal,m,icc_x,icc_e,item_missing,lam=s
    icc_vec=np.array([icc_x,icc_e,icc_e]); g=n//m; out1=[]; out2=[]
    a0=drop_intercept(missing,lam) if lam else None
    for start in range(0,R,chunk):
        k=min(chunk,R-start)
        z=np.sqrt(1-icc_vec)*rng.normal(size=(k,g,m,3))+np.sqrt(icc_vec)*rng.normal(size=(k,g,1,3))
        x,e,f=np.moveaxis(z,-1,0); f=delta*e+np.sqrt(1-delta**2)*f
        v=np.stack([x,a*x+np.sqrt(1-a*a)*e,b*x+np.sqrt(1-b*b)*f],-1)
        latent_pg=v[...,1]; valid=None
        if ordinal:
            loading=np.sqrt(q/(8-7*q))
            items=loading*v[...,None]+np.sqrt(1-loading**2)*rng.normal(size=v.shape+(8,))
            cat=np.digitize(items,[-.84,-.25,.25,.84])
            if item_missing>0:
                present=rng.random(items.shape)>=item_missing; cnt=present.sum(-1)
                v=(cat*present).sum(-1)/np.maximum(cnt,1); valid=(cnt>0).all(-1)
            else: v=cat.mean(-1)
        if lam: keep=rng.random(v.shape[:-1])>=expit(a0-lam*latent_pg)
        else: keep=rng.random(v.shape[:-1])>=missing
        if valid is not None: keep=keep&valid
        nn=keep.sum((1,2)); active=keep.any(2).sum(1)
        w=(v-(v*keep[...,None]).sum((1,2))[:,None,None,:]/nn[:,None,None,None])*keep[...,None]
        xx=(w[...,0]**2).sum((1,2)); xy=(w[...,0,None]*w[...,1:]).sum((1,2)); yy=(w[...,1:]**2).sum((1,2))
        r=xy/np.sqrt(xx[:,None]*yy); slope=xy/xx[:,None]
        resid=w[...,1:]-w[...,0,None]*slope[:,None,None,:]
        scores=(w[...,0,None]*resid).sum(2)
        adj=(active/(active-1)*(nn-1)/(nn-2))[:,None]
        var=(scores**2).sum(1)/xx[:,None]**2*adj
        tobs=slope/np.sqrt(var)
        p1=2*t.sf(abs(tobs),active[:,None]-1)
        c=(w[...,0,None]*w[...,1:]).sum(2); se=w[...,1:].sum(2)
        sx=w[...,0].sum(2); sxxg=(w[...,0]**2).sum(2)
        wts=WEBB[rng.integers(0,6,size=(k,B,g))]
        bstar=np.einsum('kbg,kgj->kbj',wts,c)/xx[:,None,None]
        ymean=np.einsum('kbg,kgj->kbj',wts,se)/nn[:,None,None]
        sc=wts[...,None]*c[:,None,:,:]-ymean[:,:,None,:]*sx[:,None,:,None]-bstar[:,:,None,:]*sxxg[:,None,:,None]
        vstar=(sc**2).sum(2)/xx[:,None,None]**2*adj[:,:,None]
        tstar=bstar/np.sqrt(vstar)
        p2=(1+(abs(tstar)>=abs(tobs)[:,None,:]).sum(1))/(B+1)
        for p,store in ((p1,out1),(p2,out2)):
            rej=(p<=.025)|((p<=.05)&(p.min(1)[:,None]<=.025))
            store.append(np.column_stack([r,rej,rej.any(1),rej.all(1),nn]))
    return np.concatenate(out1).mean(0), np.concatenate(out2).mean(0)

# 10-field tuples: name, n, rho PG, rho PPP, q, unit loss, delta, ordinal, group size, ICC (predictor = residual)
new_checks=[
 ('Clusters 30x5, ICC .1, null',150,0,0,1,0,0,False,5,.1),
 ('Clusters 30x5, ICC .1',150,.3,.3,1,0,0,False,5,.1),
 ('Clusters 30x5, ICC .3, null',150,0,0,1,0,0,False,5,.3),
 ('Clusters 30x5, ICC .3',150,.3,.3,1,0,0,False,5,.3),
 ('Clusters 10x15, ICC .1, null',150,0,0,1,0,0,False,15,.1),
 ('Clusters 10x15, ICC .1',150,.3,.3,1,0,0,False,15,.1),
 ('Clusters 10x15, ICC .3, null',150,0,0,1,0,0,False,15,.3),
 ('Clusters 10x15, ICC .3',150,.3,.3,1,0,0,False,15,.3)]
# planning designs: rho = .2, ordinal scales, 20% unit loss, residual correlation .5, groups of five
def plan(ns): return [(f'Plan rho=.2 q={q} ICC={icc} n={n}',n,.2,.2,q,.2,.5,True,5,icc)
                      for icc in (.1,.3) for q in (.8,.9) for n in ns]
grid=plan((150,300,450,600)); grid_fine=plan((350,400,500,550)); grid_ext=plan((650,700))
# 13-field tuples: ... group size, ICC predictor, ICC residual, item-level missing share, selection strength
extra_icc=[
 ('Clusters 30x5, ICC predictor .5 / residual .1, null',150,0,0,1,0,0,False,5,.5,.1,0,0),
 ('Clusters 30x5, ICC predictor .5 / residual .1',150,.3,.3,1,0,0,False,5,.5,.1,0,0),
 ('Clusters 30x5, ICC predictor .1 / residual .5, null',150,0,0,1,0,0,False,5,.1,.5,0,0),
 ('Clusters 30x5, ICC predictor .1 / residual .5',150,.3,.3,1,0,0,False,5,.1,.5,0,0),
 ('Clusters 15x10 (same organization), ICC .5, null',150,0,0,1,0,0,False,10,.5,.5,0,0),
 ('Clusters 15x10 (same organization), ICC .5',150,.3,.3,1,0,0,False,10,.5,.5,0,0),
 ('Clusters 50x3 (same project), ICC .5, null',150,0,0,1,0,0,False,3,.5,.5,0,0),
 ('Clusters 50x3 (same project), ICC .5',150,.3,.3,1,0,0,False,3,.5,.5,0,0)]
extra_missing=[
 ('Ordinal q=.90, complete data',150,.3,.3,.9,0,.5,True,1,0,0,0,0),
 ('Ordinal q=.90, 15% item missing',150,.3,.3,.9,0,.5,True,1,0,0,.15,0),
 ('Ordinal q=.90, 30% item missing',150,.3,.3,.9,0,.5,True,1,0,0,.30,0),
 ('Ordinal q=.90, 20% random unit loss',150,.3,.3,.9,.2,.5,True,1,0,0,0,0),
 ('Ordinal q=.90, 20% selective unit loss',150,.3,.3,.9,.2,.5,True,1,0,0,0,1.0)]
V7=new_checks+grid+grid_fine+extra_icc+extra_missing+grid_ext   # 61 scenarios; index = seed offset

def figures(res):
    """Figure 1 (analytical power) and Figure 2 (planning curves). res: {index: (CR1 array, WCB array)}."""
    n=np.arange(20,1001)
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for r,ls in zip((.1,.18,.3),('-','--',':')): ax.plot(n,100*power(n,r,.025),ls,color='black',label=f'r = {r}')
    ax.axvline(150,color='grey',lw=.8); ax.axhline(80,color='grey',lw=.8,ls=':')
    ax.set_xlabel('Independent observations'); ax.set_ylabel('Power (%)'); ax.set_ylim(0,102); ax.legend(loc='lower right')
    fig.tight_layout(); fig.savefig('figure1_power.png',dpi=200); plt.close(fig)
    curves={}
    for i,s in enumerate(V7):
        if s[0].startswith('Plan') and i in res:
            q,icc=s[4],s[9]; w=res[i][1]
            curves.setdefault((q,icc),{})[s[1]]=((w[2]+w[3])/2,w[5])
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),sharey=True)
    sty={(.9,.1):('-','o'),(.8,.1):('--','s'),(.9,.3):('-','^'),(.8,.3):('--','v')}
    for (q,icc),d in sorted(curves.items(),reverse=True):
        ns=sorted(d); ls,mk=sty[(q,icc)]
        for k,ax in enumerate(axs): ax.plot(ns,[100*d[x][k] for x in ns],ls,marker=mk,ms=3.5,color='black' if q==.9 else '0.45',label=f'q = {q}, ICC = {icc}')
    for ax,ttl in zip(axs,('Each test (average of two outcomes)','Both tests')):
        ax.axhline(80,color='grey',lw=.8,ls=':'); ax.set_title(ttl,fontsize=9); ax.set_xlabel('Enrolled respondents'); ax.set_ylim(0,100)
    axs[0].set_ylabel('Detection (%)'); axs[1].legend(fontsize=7,loc='lower right')
    fig.tight_layout(); fig.savefig('figure2_planning.png',dpi=200); plt.close(fig)

if __name__=='__main__':
    import sys, platform, scipy
    print('ENV python',platform.python_version(),'numpy',np.__version__,'scipy',scipy.__version__,'matplotlib',__import__('matplotlib').__version__,flush=True)
    if len(sys.argv)==3:           # python simulation_v7.py START STOP : run V7 scenarios START..STOP-1 only
        lo,hi=int(sys.argv[1]),int(sys.argv[2]); full=False
    else:                          # full run: part A (v6 scenarios), analytical block, part B (V7 scenarios), figures
        lo,hi=0,len(V7); full=True
        for s in scenarios: print('V6',s[0],run(s).tolist(),flush=True)
        for r in [.1,.18,.2,.3,.5]: print('power',r,[(power(150,r,a),next(n for n in range(4,3000) if power(n,r,a)>=.8)) for a in [.025,.05]],flush=True)
        for a in [.025,.05]: print('MDE',a,brentq(lambda r:power(150,r,a)-.8,.001,.9),flush=True)
    res={}
    for i in range(lo,min(hi,len(V7))):
        c1,c2=run2(V7[i],np.random.default_rng([20261209,i])); res[i]=(c1,c2)
        print('V7',i,V7[i][0],'CR1',c1.tolist(),'WCB',c2.tolist(),flush=True)
    if full: figures(res)

"""Exact fold (saddle-node) analysis of the two-person motif (Proposition 5.15).
Equilibria: S = sigma(D) := 2 g(D) / (1 - D + 2 g(D)),  D in (0,1).
Folds: sigma'(D)=0  <=>  h(D) := (1-D) g'(D) + g(D) = 0,  and h'(D) = (1-D) g''(D).
Cusp (folds merge): h(d_m)=0 where g''(d_m)=0."""
import json, numpy as np
from scipy.optimize import brentq
c = 0.5
def psi(d,G): return 1.0/(1.0+np.exp(G*(d*d-c*c)))
def g(d,G): return d*psi(d,G)
def gp(d,G):
    p=psi(d,G); return p-2*G*d*d*p*(1-p)
def gpp(d,G):
    p=psi(d,G); pp=-2*G*d*p*(1-p)
    return pp-4*G*d*p*(1-p)-2*G*d*d*pp*(1-2*p)
def h(d,G): return (1-d)*gp(d,G)+g(d,G)
def sigma(d,G): return 2*g(d,G)/(1-d+2*g(d,G))
def zeros(f,a=1e-9,b=1-1e-12,N=200001):
    x=np.linspace(a,b,N); y=f(x); out=[]
    for k in np.nonzero(np.sign(y[:-1])*np.sign(y[1:])<0)[0]:
        out.append(brentq(f,x[k],x[k+1],xtol=1e-15,rtol=1e-15))
    return out
res={}
for G in [2,5,20]:
    dm=zeros(lambda d: gpp(d,G))
    fl=zeros(lambda d: h(d,G))
    res[G]={'g2_zeros_in_(0,1)':dm,'h_at_dm':[h(x,G) for x in dm],
            'folds':[{'D':D,'S':sigma(D,G)} for D in fl]}
    print(G,res[G])
# cusp gamma: q(G)=h(d_m(G),G)=0
def q(G):
    dm=zeros(lambda d: gpp(d,G),N=20001); assert len(dm)<=1
    return h(dm[0],G) if dm else 1.0
Gs=np.linspace(2,6,81); qs=[q(G) for G in Gs]
k=[i for i in range(80) if qs[i]*qs[i+1]<0]; print('sign changes',k)
Gc=brentq(q,Gs[k[0]],Gs[k[0]+1],xtol=1e-12)
dmc=zeros(lambda d: gpp(d,Gc))[0]
res['cusp']={'gamma':Gc,'D':dmc,'S':sigma(dmc,Gc)}
print(res['cusp'])
# Sign pattern of g'' is proved analytically (Lemma 2.2(h)); here we only record the threshold scan.
# q(gamma) = chi(d_m(gamma)) on a dense grid: two folds iff q < 0.
Gd=np.linspace(0.5,50,2000); qd=np.array([q(G) for G in Gd])
res['threshold_scan']={'gamma_grid':[0.5,50,2000],'sign_changes':int((np.sign(qd[:-1])*np.sign(qd[1:])<0).sum()),
    'q_negative_above_gc':bool((qd[Gd>Gc+1e-3]<0).all()),'q_positive_below_gc':bool((qd[Gd<Gc-1e-3]>0).all())}
print(res['threshold_scan'])
# cusp nondegeneracy (finite differences): Gamma_DDD and det [[G_S, G_gamma],[G_DS, G_Dgamma]]
Sc=sigma(dmc,Gc)
Gam=lambda D,S,Gm: S*(1-D)-2*(1-S)*g(D,Gm)
e=1e-4; e3=2e-3
GD=lambda D,S,Gm:(Gam(D+e,S,Gm)-Gam(D-e,S,Gm))/(2*e)
GDDD=(Gam(dmc+2*e3,Sc,Gc)-2*Gam(dmc+e3,Sc,Gc)+2*Gam(dmc-e3,Sc,Gc)-Gam(dmc-2*e3,Sc,Gc))/(2*e3**3)
GS=(Gam(dmc,Sc+e,Gc)-Gam(dmc,Sc-e,Gc))/(2*e); Gg=(Gam(dmc,Sc,Gc+e)-Gam(dmc,Sc,Gc-e))/(2*e)
GDS=(GD(dmc,Sc+e,Gc)-GD(dmc,Sc-e,Gc))/(2*e); GDg=(GD(dmc,Sc,Gc+e)-GD(dmc,Sc,Gc-e))/(2*e)
res['cusp'].update({'Gamma_DDD':GDDD,'det_unfolding':GS*GDg-Gg*GDS})
print(res['cusp'])
json.dump({str(k):v for k,v in res.items()},open('../data/v3_two_person_folds.json','w'),indent=1)

"""Rebuild the report exhibits from the pinned public checkout. No market downloads."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(sys.argv[1]).resolve() / 'results'
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)
J, F, B = 'jkp_usa_monthly', 'french_100_daily', 'binance_top100'
BLUE, NAVY, TEAL, RED = '#145db8', '#142c4e', '#08776d', '#ad4725'
GREY, GRID, BAND = '#475d74', '#d2dde8', '#d9e8f9'
names = dict(ahn_horenstein='Ahn–Horenstein', onatski='Onatski', mp='MP',
             parallel='Parallel analysis', mp_market='Market-adjusted MP',
             kaiser='Kaiser', variance_share='90% variance', bai_ng='Bai–Ng',
             gavish_donoho='Gavish–Donoho')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.labelsize':8.1,
                    'axes.titlesize':8.8,'xtick.labelsize':7.6,'ytick.labelsize':7.6,
                    'axes.titleweight':'bold','axes.labelcolor':NAVY,'text.color':NAVY,
                    'xtick.color':GREY,'ytick.color':GREY,'axes.edgecolor':GRID,
                    'xtick.major.size':0,'ytick.major.size':0,'axes.spines.top':False,
                    'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,
                    'lines.linewidth':1.45,'pdf.fonttype':42,'axes.linewidth':0.65,
                    'legend.fontsize':7.7,'legend.frameon':False})
def save(fig, name):
    fig.savefig(OUT/(name+'.pdf'), metadata={'CreationDate':None,'Creator':'kfactors'})
    plt.close(fig)
def obj(path):
    return json.loads(path.read_text())
def csv(path):
    return pd.read_csv(path, index_col=0)
def exp(panel, design, base=ROOT):
    return base / 'real' / panel / 'experiments' / design
def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=.5)
def chart(ax,title):
    ax.set_title(title,loc='left',pad=8)
    grid(ax)
def verify(d):
    """Check all saved metrics independently from net returns, including rule paths."""
    summary=obj(d/'summary.json')
    r=csv(d/'returns.csv')
    assert summary['status']=='ok' and r.shape[0]==summary['n_common']
    assert r.notna().all().all() and r.index.is_unique
    fac=np.sqrt(summary['periods_per_year'])
    m=(-r.std(ddof=1)*fac if summary['metric']=='neg_vol' else r.mean()/r.std(ddof=1)*fac)
    c=csv(d/'curve.csv')
    f=csv(d/'rules.csv')
    assert int(c.metric.idxmax())==summary['oracle_k']
    np.testing.assert_allclose(m.loc[['k='+str(i) for i in c.index]],c.metric,atol=2e-12,rtol=0)
    np.testing.assert_allclose(m.loc[f.index],f.metric,atol=2e-12,rtol=0)
    np.testing.assert_allclose(c.metric.max()-m.loc[f.index],f.regret,atol=2e-12,rtol=0)
    print(d.name,len(r),len(m),summary['oracle_k'],round(c.metric.max(),6))
    return len(m)
sensitivity=ROOT/'statarb_sensitivity'
runs=sorted((ROOT/'real').glob('*/experiments/*/summary.json'))
checks=sorted((sensitivity/'real').glob('*/experiments/*/summary.json'))
assert (len(runs),len(checks))==(7,6)
print("Return columns checked:",sum(verify(p.parent) for p in runs+checks))
for file,count in [('jkp',196),('statarb',50),('statarb_design_check',96)]:
    data=csv(ROOT/'derived'/('replay_'+file+'.csv'))
    assert len(data)==count and data.max_abs_diff_returns.abs().max()==0

# A single window. The spectrum file also contains an optional median-noise edge.
# Use the actual default thresholds recorded by report() for a like-for-like comparison.
d=ROOT/'real'/J
tab=csv(d/'report_rules.csv').sort_values('k')
ev=np.array(obj(d/'spectrum.json')['eigenvalues_top'])
fig=plt.figure(figsize=(5.5,2.13))
a=fig.add_axes([.055,.186,.381,.680])
b=fig.add_axes([.704,.186,.266,.680])
chart(a,'A   Spectrum of returns')
a.set_yscale('log')
a.set_ylim(.69,57)
a.set_xlim(.5,20.5)
a.set_yticks([1,2,4,10,20,40],labels=['1','2','4','10','20','40'])
a.minorticks_off()
a.set_xticks([1,5,10,15,20])
a.set_xlabel('Component rank')
a.plot(np.arange(1,21),ev[:20],color=NAVY,marker='o',ms=2.6,lw=1.1)
for key,color,style in [('mp',BLUE,'--'),('mp_market',RED,':')]:
    edge=tab.loc[key,'threshold']
    assert (ev>edge).sum()==tab.loc[key,'k']
    a.axhline(edge,c=color,ls=style,lw=1.15)
a.text(20.3,4.02,'MP   3.24',ha='right',color=BLUE,fontsize=7.6)
a.text(1,1.56,'Adjusted   2.33',color=RED,fontsize=7.6)
fig.text(.478,.917,'B   Components retained',weight='bold',size=8.8)
b.set_xlim(-1,46)
b.set_ylim(8.65,-.65)
b.set_yticks(range(9),[names[i] for i in tab.index],fontsize=7.6)
b.set_xticks([0,10,20,30,40])
grid(b,'x')
for row,(key,t) in enumerate(tab.iterrows()):
    col=RED if key=='mp_market' else BLUE
    b.hlines(row,0,t.k,color=col,lw=1.35)
    b.plot(t.k,row,'o',color=col,ms=3.6)
    b.text(t.k+2.3,row,str(int(t.k)),va='center',color=NAVY,size=7.4)
b.set_xlabel('Selected k')
save(fig,'spectrum')

# Accuracy by family and pooled absolute error. All cells are vector rectangles.
s=pd.read_csv(ROOT/'sim/raw.csv',keep_default_na=False,na_values=[''])
assert s.family.notna().all() and (s.family=='null').sum()==180*17
assert len(s)==37740 and s.error.isna().all() and s.k_hat.notna().all()
assert s.groupby(['design','rep']).size().eq(17).all()
s['err']=s.k_hat-s.k_true
s['hit']=s.err.eq(0)
s['ae']=s.err.abs()
perf=s.groupby('rule').agg(mae=('ae','mean'),exact=('hit','mean'),bias=('err','mean'))
print(perf.sort_values('mae').round(5))
print('AR maximum',s[s.noise=='ar1-0.9'].groupby('rule').hit.sum().max())
print('Time in parallel analysis',s[s.rule_name=='parallel'].seconds.sum()/s.seconds.sum())
tim=s[(s.noise=='gauss')&(s.family=='pervasive')]
print((1000*tim.groupby(['n','p','rule']).seconds.median().unstack()[['onatski','mp','parallel']]))
order=perf.loc[list(names)].sort_values('mae').index
families=['null','pervasive','market','spiked','weak']
h=s.groupby(['rule','family']).hit.mean().unstack().loc[order,families]
cmap=LinearSegmentedColormap.from_list('ink',['#f2f6fb','#bad7ef','#538dcc','#123e77'])
fig=plt.figure(figsize=(5.5,2.17))
a=fig.add_axes([.277,.026,.718,.799])
a.set_xlim(0,7.15)
a.set_ylim(9,0)
a.set_axis_off()
for j,l in enumerate(['Null','Pervasive','Market','Spiked','Weak','All','MAE']):
    a.text(j+.5,-.35,l,ha='center',weight='bold',size=7.5)
for i,r in enumerate(order):
    a.text(-.14,i+.52,names[r],ha='right',va='center',size=7.95)
    for j,value in enumerate([*h.loc[r],perf.loc[r,'exact']]):
        a.add_patch(Rectangle((j+.012,i+.017),.975,.965,color=cmap(value),linewidth=0))
        a.text(j+.5,i+.52,f'{100*value:.1f}',color='white' if value>.62 else NAVY,
               size=8.05,ha='center',va='center',weight='bold' if j==5 else 'normal')
    a.text(6.56,i+.52,f'{perf.loc[r,"mae"]:.3f}',size=8.05,ha='center',va='center',
           weight='bold' if i==0 else 'normal')
a.axvline(5,color='white',lw=2.2)
save(fig,'recovery')

# Fixed k differs from the rolling k of an adaptive rule.
j=exp(J,'tangency_w240')
f=exp(F,'minvar_w126')
fig=plt.figure(figsize=(5.5,2.14))
a=fig.add_axes([.055,.186,.421,.687])
b=fig.add_axes([.568,.186,.417,.687])
for ax,folder,title,mul,lim,xt,yt in [
    (a,j,'A   Pricing  /  annual Sharpe',1,(-.45,2.46),[1,10,20,30,40],[0,.5,1,1.5,2]),
    (b,f,'B   Risk  /  annual volatility (%)',-100,(7.3,17.9),[0,5,10,15,20],[8,10,12,14,16])]:
    c=csv(folder/'curve.csv')
    chart(ax,title)
    ax.set_ylim(lim)
    ax.set_xlim(xt[0]-.45,xt[-1]+.45)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xlabel('Fixed k')
    ax.fill_between(c.index,c.low*mul,c.high*mul,color=BAND,lw=0)
    ax.plot(c.index,c.metric*mul,color=BLUE,lw=1.5,marker='o',ms=2.15)
    k=c.metric.idxmax()
    ax.plot(k,c.metric[k]*mul,'o',color=RED,ms=5,mec='white',mew=.7,zorder=6)
    if ax is a:
        ax.annotate('k = 38',xy=(k,c.metric[k]),xytext=(28,.68),color=RED,
                    arrowprops=dict(arrowstyle='-',color=RED,lw=.8,shrinkB=3))
    else:
        ax.annotate('k = 7',xy=(k,c.metric[k]*mul),xytext=(9,12.2),color=RED,
                    arrowprops=dict(arrowstyle='-',color=RED,lw=.8,shrinkB=3))
save(fig,'economic')

# Six sensitivity runs, excluding k=0 and excluding the separately evaluated adaptive rules.
xs=[]
for p in checks:
    d=p.parent
    meta=obj(p)
    w=meta['walkforward']['window']
    lag=meta['walkforward']['lag']
    t=csv(d/'specs_summary.csv')
    net=csv(d/'returns.csv')
    c=csv(d/'curve.csv')
    for k in range(1,16):
        key='k='+str(k)
        u=t.loc[key]
        assert u.n_periods==u.n_decisions and u.n_skipped==0
        assert meta['walkforward']['cost_bps']==10
        fee=10+10000*net[key].mean()/u.mean_turnover
        assert (fee>0)==(u.sharpe_gross>0)
        xs.append([w,lag,k,u.sharpe_gross,u.sharpe_net,u.mean_turnover,fee,c.loc[k,'high']])
x=pd.DataFrame(xs,columns='window lag k gross net turnover break_even_bp upper90'.split())
assert len(x)==90 and (x.gross>0).sum()==6 and x.net.max()<0
assert x.loc[x.lag==1,'upper90'].max()<0
print('Positive gross means and break-even fees (bp):',x[x.gross>0].round(5))
print('Best net by design:',x.loc[x.groupby(['window','lag']).net.idxmax()].round(4))
print('Trading extrema:',x.min(),x.max())
x.to_csv(OUT.parent/'fee_sensitivity.csv',index=False,float_format='%.10g')
d=exp(B,'statarb_w90')
main=csv(d/'specs_summary.csv').loc[['k='+str(k) for k in range(16)]]
c=csv(d/'curve.csv')
fig=plt.figure(figsize=(5.5,2.16))
a=fig.add_axes([.057,.195,.435,.671])
b=fig.add_axes([.649,.195,.324,.671])
chart(a,'A   90-day PCA window')
a.set_xlim(-.35,15.4)
a.set_ylim(-3.55,1.15)
a.set_xticks([0,3,6,9,12,15])
a.set_yticks([-3,-2,-1,0,1])
a.set_xlabel('Fixed k')
a.axhline(0,color=GREY,lw=.65)
a.fill_between(c.index,c.low,c.high,color=BAND,linewidth=0)
a.plot(c.index,main.sharpe_gross,color=TEAL,marker='s',ms=2.6,ls='--',lw=1.05)
a.plot(c.index,main.sharpe_net,color=BLUE,marker='o',ms=2.7,lw=1.35)
a.text(10,.41,'Gross',color=TEAL,weight='bold',size=7.8)
a.text(2.15,-2.61,'Net of 10 bp',color=BLUE,weight='bold',size=7.8)
fig.text(.53,.915,'B   Best hedged Sharpe',weight='bold',size=8.8)
b.set_xlim(-1.35,.055)
b.set_ylim(-.48,2.48)
b.set_yticks([0,1,2],labels=['252 days','90 days','60 days'])
b.set_xticks([-1.2,-.8,-.4,0])
b.set_xlabel('Net annual Sharpe')
grid(b,'x')
b.axvline(0,c=GREY,lw=.8)
for row,w in enumerate([252,90,60]):
    y=x.loc[x.window==w].groupby('lag').net.max()
    b.plot([y[1],y[0]],[row,row],color='#9aabbc',lw=1.2)
    for lag,col,mrk in [(1,BLUE,'o'),(0,RED,'s')]:
        b.plot(y[lag],row,marker=mrk,ms=4.8,c=col)
        b.text(y[lag]+(-.025 if lag else .035),row+(.235 if lag else -.235),
               f'{y[lag]:.2f}'.replace('-','−'),ha='center',va='center',size=7.45,color=col)
save(fig,'trading')

# Verify the descriptive recommendation outcome using experiment-level medians.
for panel in (J,F,B):
    report=csv(ROOT/'real'/panel/'report_rules.csv')
    print(panel,report.loc['onatski',['k','boot_median','boot_p_same','recommended']].to_dict())
    assert report.loc['onatski','recommended']
rr=pd.concat([csv(p.parent/'rules.csv') for p in runs])
print(rr.groupby(level=0).in_set.sum())
assert rr.groupby(level=0).in_set.sum().loc[['onatski','kaiser','variance_share']].tolist()==[0,2,2]
# Additional checks on numbers quoted in the text, including the losses conditional on a miss.
def check(value, target, decimals):
    np.testing.assert_allclose(value, target, atol=0.50001*10**(-decimals), rtol=0)
miss=s[~s.hit].groupby('rule').ae.mean()
check(miss.loc[['mp_market','onatski']], [2.59,1.74], 2)
print('Mean absolute errors conditional on a miss:',miss.loc[['mp_market','onatski']].to_dict())
ar=s[s.noise=='ar1-0.9'].groupby('rule').err.mean()
check(ar.loc[['mp_market','onatski']],[5.07,-2.60],2)
assert s[(s.family=='weak') & (s.rule=='onatski')].hit.sum()==39
assert len(s[s.rule=='onatski'])==2220
assert s.loc[s.rule=='onatski','design'].nunique()==111
assert s.groupby(['design','rep']).seed.nunique().max()==1
check(ev[0]/153,.281,3)
check(tab.loc[['mp','mp_market'],'threshold'],[3.24,2.33],2)
assert tab.k.min()==2 and tab.k.max()==40
v=csv(f/'curve.csv').metric.mul(-100)
assert v.loc[5:15].max()<9.10 and v.loc[5:15].max()-v.loc[5:15].min()<.17
check(v.loc[[0,7]],[15.72,8.93],2)
for key,target in [('ahn_horenstein',[2.84,2.20,3.57]),('gavish_donoho',[0.,-.05,.04])]:
    vals=csv(f/'rules.csv').loc[key,['regret','regret_low','regret_high']].to_numpy(dtype=float)
    check(100*vals,target,2)
price=csv(j/'rules.csv').loc['onatski']
check([price.metric,price.regret,price.regret_low,price.regret_high],[.096,1.765,1.206,2.222],3)
assert (csv(j/'k_used.csv').gavish_donoho==40).sum()==406
subset=['ahn_horenstein','onatski','mp','mp_market','parallel']
all_prices=pd.concat([csv(p.parent/'rules.csv').loc[subset] for p in runs if J in str(p)])
assert len(all_prices)==20 and all_prices.regret_low.min()>0
print('Ranges in the 20 pricing comparisons:',all_prices[['k_median','regret']].agg(['min','max']))
check(main.loc[['k=0','k=1'],'ann_vol'].values*100,[51.8,16.6],1)
check(main.loc['k=1',['sharpe_gross','sharpe_net']],[-.56,-1.21],2)
exposure=csv(ROOT/'derived/replay_statarb.csv')
check(exposure.loc[(exposure.index=='statarb_w90')&(exposure.spec=='k=0'),
                   'corr_gross_with_exposure_x_ew'].item(),.77,2)
winner=x.loc[x.break_even_bp.idxmax()]
assert tuple(winner[['window','lag','k']])==(60,1,15)
check(winner.break_even_bp,2.01,2)
check([winner.gross,winner.net],[.28,-1.13],2)
check(winner.turnover,.473,3)
check([x.net.max(),x.upper90.max()],[-.68,.23],2)
tree=csv(ROOT/'derived/sim_decision_table_eval.csv')
check(tree.mae.iloc[:2],[.746,.890],3)
print('Checks passed.')


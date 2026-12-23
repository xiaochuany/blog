"""Run python demos.py next to us-par.csv. Requires numpy, scipy, pandas and matplotlib.
All rates in calculations are decimals unless marked pct or bp.
Treasury archive: https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives
For a fresh extract, take 2014-2023 from par-yield-curve-rates-1990-2023.csv,
select the ten columns below, parse date as %m/%d/%Y and save ISO dates.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.special import ndtr
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

root = Path(__file__).resolve().parent
blue, orange, teal, ink = "#13567d", "#bc5425", "#008477", "#233849"
mpl.rcParams.update({"font.size":11, "svg.fonttype":"none", "svg.hashsalt":"ir",
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#b9c5cd",
    "axes.prop_cycle":mpl.cycler(color=[blue,orange,teal,"#80589b"]),
    "axes.labelcolor":ink, "text.color":ink, "xtick.color":ink, "ytick.color":ink,
    "legend.frameon":False, "legend.fontsize":9.5, "lines.linewidth":2})

def panels(title, left, right, source):
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.7))
    fig.subplots_adjust(left=.077,right=.977,top=.765,bottom=.22,wspace=.31)
    fig.text(.035,.91,title,fontsize=17,weight="bold")
    fig.text(.035,.044,source,fontsize=9.5,color="#455b6b")
    for ax, label in zip((a,b),(left,right)):
        ax.set_title(label,loc="left",fontsize=12,pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e2e8eb",lw=.8)
    return a,b

def save(name):
    plt.savefig(root/(name+".svg"),metadata={"Date":None})
    plt.savefig(root/(name+".png"),dpi=95)
    plt.close()

hist = pd.read_csv(root/"us-par.csv",index_col="date",parse_dates=True)
assert hist.shape == (2501,10) and hist.index.is_monotonic_increasing
assert hist.index.is_unique and not hist.isna().any().any()
tenors = np.array([.25,.5,1,2,3,5,7,10,20,30])
assert list(hist.columns)==["3 mo","6 mo","1 yr","2 yr","3 yr","5 yr","7 yr","10 yr","20 yr","30 yr"]
# Board implementation notes, effective the day after each decision.
iorb = pd.Series([.15,.4,.9,1.65,2.4,3.15,3.9,4.4,4.65,4.9,5.15,5.4],
    index=pd.to_datetime("2021-07-29 2022-03-17 2022-05-05 2022-06-16 2022-07-28 2022-09-22 2022-11-03 2022-12-15 2023-02-02 2023-03-23 2023-05-04 2023-07-27".split()))
a,b=panels("Overnight funding and the Treasury curve","September 2019   /   Selected trading days","August 2021 – December 2023",
    "Sources: Federal Reserve Board, FEDS Notes and FOMC records, and U.S. Treasury. Own calculations.")
# Board research on the September 2019 episode (links in the companion post).
gap=100*(np.array([2.30,2.43,5.25])-np.array([2.14,2.25,2.30]))
bars=a.bar(range(3),gap,color=[blue,blue,orange],width=.53)
a.bar_label(bars,fmt="%.0f",padding=3)
a.set(xticks=[0,1,2],xticklabels=["13 Sep","16 Sep","17 Sep"],ylabel="SOFR minus EFFR (bp)",ylim=(0,340))
us=hist.loc["2021-08":]
b.step(us.index,iorb.reindex(us.index,method="ffill"),where="post",label="IORB")
b.plot(us.index,us["10 yr"],lw=1.35,label="10Y par yield")
b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
b.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
b.set_ylabel("Rate (%)")
b.legend()
save("funding")

# Issue-date price per 100, semiannual compounding. Invert rounded published prices.
bill=99.058403
print("Bill discount, money market and investment rates (%)",
      (100-bill)/91*360,(100/bill-1)*36000/91,(100/bill-1)*36500/91)
def bond(y,c,n):
    k=np.arange(1,n+1)
    return 100*((1+y/2)**(-n)+c/2*np.sum((1+y/2)**(-k)))

issues=[(.03375,4,99.762479,.03499),(.0475,60,99.005294,.04813)]
a,b=panels("The same yield shock, two different price moves","Price response to a yield change","Two-year note at a constant 3.499% yield",
    "Source: U.S. Treasury auction results, 2025. Own calculations. Yield shocks and subsequent prices are hypothetical.")
shocks=np.arange(-100,101)
for c,n,price,quoted in issues:
    y=brentq(lambda z:bond(z,c,n)-price,0,.2)
    assert abs(y-quoted)<1e-8
    delta=np.array([bond(y+s/1e4,c,n)-price for s in shocks])
    print("YTM, +100 bp price change",y,delta[-1])
    a.plot(shocks,delta,label=f"{n//2}Y")
a.set(xlabel="Shift from auction yield (bp)",ylabel="Price change per $100")
a.legend()
dates=pd.to_datetime(["2025-12-31","2026-06-30","2026-12-31","2027-06-30","2027-12-31"])
c,n,_,y=issues[0]
for i in range(n):
    t=pd.date_range(dates[i],dates[i+1])
    f=np.arange(len(t))/(len(t)-1)
    dirty=bond(y,c,n-i)*(1+y/2)**f
    clean=dirty-50*c*f
    b.plot(t,dirty,color=blue,label="Dirty" if i==0 else None)
    b.plot(t,clean,color=orange,label="Clean" if i==0 else None)
    if i<n-1:
        b.vlines(t[-1],clean[-1],dirty[-1],color=blue,ls=":",lw=1)
assert abs(clean[-1]-100)<1e-8
b.set(ylabel="Price per $100",xticks=dates,xticklabels=["Dec 25","Jun 26","Dec 26","Jun 27","Dec 27"])
b.tick_params(axis="x",labelsize=9)
b.legend(ncol=2,loc="upper left")
b.set_ylim(99.55,102.25)
save("bonds")

# Single curve, annual fixed payments, exact year fractions, no lags.
def zero(t):
    return .031-.012*np.exp(-t/2)+.007*t*np.exp(-t/3)
def D(t):
    return np.exp(-zero(t)*t)
T=np.r_[1/12,.25,.5,1:11]
def par(df):
    return np.r_[(1/df[:3]-1)/T[:3],(1-df[3:])/np.cumsum(df[3:])]
def bootstrap(q):
    annual=[]
    for rate in q[3:]:
        annual.append((1-rate*sum(annual))/(1+rate))
    return np.r_[1/(1+T[:3]*q[:3]),annual]
q=par(D(T))
assert np.max(abs(bootstrap(q)-D(T)))<1e-12
rng=np.random.default_rng(20261220)
obs=q+rng.normal(0,.00025,(2,len(q)))
exact=-np.log(bootstrap(obs[0]))/T
def fit(weight):
    def residual(z):
        return np.r_[((par(np.exp(-z*T))-obs)*1e4).ravel(),weight*1e4*np.diff(z[3:],2)]
    return least_squares(residual,exact).x
ls,smooth=fit(0),fit(1.5)
a,b=panels("How much of the quote noise reaches the curve?","Synthetic overnight curve","Zero-rate error against the generating curve",
    "Synthetic quotes • 20 Dec 2026 scenario • Two observations per maturity, independent noise with 2.5 bp standard deviation.")
a.plot(T,zero(T)*100,"o-",label="Zero rate")
a.plot(T,q*100,"s--",label="Par OIS")
a.set(xlabel="Maturity (years)",ylabel="Rate (%)")
a.legend()
for z,label,style in [(exact,"Exact, set A","o-"),(ls,"LS, A + B","s--"),(smooth,"Smoothed","^-")]:
    err=(z-zero(T))*1e4
    print(label,"zero RMSE (bp)",np.mean(err**2)**.5)
    b.plot(T,err,style,ms=4,label=label)
b.axhline(0,color=ink,lw=.7)
b.set(xlabel="Maturity (years)",ylabel="Error (bp)")
b.legend(ncol=3,fontsize=8,loc="upper center")
b.set_ylim(-12,12)
save("ois")
pd.DataFrame(dict(years=T,par_pct=q*100,A_pct=obs[0]*100,B_pct=obs[1]*100,
    true_zero_pct=zero(T)*100,exact_pct=exact*100,ls_pct=ls*100,smooth_pct=smooth*100)).to_csv(root/"ois.csv",index=False)
# Forward-starting three-month compounded rate with zero convexity adjustment.
for start in [.25,.5,.75,1]:
    print("Start, illustrative futures price",start,100-400*(D(start)/D(start+.25)-1))

# Approximate government discount factors on the semiannual coupon grid.
def gov_df(row):
    years=np.arange(.5,30.01,.5)
    coupons=np.interp(years,tenors,row)/200
    discounts=[]
    for h in coupons:
        discounts.append((1-h*sum(discounts))/(1+h))
    df=np.array(discounts)
    assert np.all(df>0) and np.allclose((1-df)/np.cumsum(df),coupons)
    return years,df,200*coupons
years,df,par_rates=gov_df(hist.iloc[-1])
a,b=panels("One Treasury curve, three rate conventions","29 December 2023   /   Par and zero rates","Six-month forward rates",
    "U.S. Treasury par yields • Own approximation using linear par interpolation and semiannual payments.")
a.plot(years,par_rates,label="Par, semiannual")
a.plot(years,-100*np.log(df)/years,"--",label="Zero, continuous")
a.scatter(tenors[1:],hist.iloc[-1,1:],s=18,color=blue,zorder=4)
a.legend()
b.step(np.r_[0,years],np.r_[0,-200*np.diff(np.log(np.r_[1,df]))],where="pre")
for ax in (a,b):
    ax.set(xlabel="Maturity (years)",ylabel="Rate (%)")
save("representations")

# Q dynamics. Exact one-step transitions for OU and square-root short rates.
def B(k,t):
    return -np.expm1(-k*t)/k
def ou_sd(k,s,t):
    return s*np.sqrt(B(2*k,t))
def f0(t):
    return zero(t)+t*(.006*np.exp(-t/2)+.007*(1-t/3)*np.exp(-t/3))
r0=zero(0)
k,m,v,eta=.25,.038,.012,.12
assert 2*k*m>=eta**2
u=np.linspace(.01,10,250)
bv=B(k,u)
pv=np.exp((m-v*v/(2*k*k))*(bv-u)-v*v*bv*bv/(4*k)-bv*r0)
g=np.sqrt(k*k+2*eta**2)
den=(g+k)*np.expm1(g*u)+2*g
pc=(2*g*np.exp((k+g)*u/2)/den)**(2*k*m/eta**2)*np.exp(-2*np.expm1(g*u)*r0/den)
a,b=panels("What does today’s curve tell us about tomorrow’s rates?","Model-implied zero yields under Q","Hull–White short rate under Q",
    "Synthetic • Both Hull–White models fit the same initial curve. Bands show pointwise 5th–95th percentiles.")
for price,label,style in [(pv,"Vasicek","-"),(pc,"CIR","--"),(D(u),"Hull–White / input","-")]:
    a.plot(u,-100*np.log(price)/u,style,label=label)
    print(label,"10Y price per 100",price[-1]*100)
a.legend()
a.set(xlabel="Maturity (years)",ylabel="Zero yield (%)")
for speed,vol in [(.08,.012),(.40,.007)]:
    mu=f0(u)+.5*vol**2*B(speed,u)**2
    width=1.644854*ou_sd(speed,vol,u)
    line,=b.plot(u,100*mu,label=f"a = {speed:.2f}, σ = {vol:.1%}")
    b.fill_between(u,100*(mu-width),100*(mu+width),color=line.get_color(),alpha=.17)
    # Integrated OU variance cancels the shift in the Gaussian bond expectation.
    integ=vol**2/speed**2*(u-2*B(speed,u)+B(2*speed,u))
    from scipy.integrate import quad
    area=quad(lambda t:f0(t)+.5*vol**2*B(speed,t)**2,0,10)[0]
    assert abs(np.exp(-area+.5*integ[-1])-D(10))<1e-10
b.legend(loc="lower right")
b.set(xlabel="Horizon (years)",ylabel="Short rate (%)")
save("dynamics")
dt=1/12
rv=rc=np.full(20000,r0)
scale=eta**2*B(k,dt)/4
for _ in range(120):
    rv=m+(rv-m)*np.exp(-k*dt)+ou_sd(k,v,dt)*rng.normal(size=rv.size)
    rc=scale*rng.noncentral_chisquare(4*k*m/eta**2,rc*np.exp(-k*dt)/scale)
assert rc.min()>=0
print("10Y negative short rate fractions",np.mean(rv<0),np.mean(rc<0))
a,b=panels("Two models with the same long-run mean","Vasicek   /   10-year horizon","CIR   /   10-year horizon",
    "Synthetic • 20,000 risk-neutral paths per model. The starting instantaneous volatility differs across models.")
for ax,sample,col in [(a,rv,blue),(b,rc,teal)]:
    ax.hist(100*sample,bins=np.arange(-6,27,.4),weights=np.ones(len(sample))*100/len(sample),color=col)
    ax.axvline(0,color=ink,ls="--",lw=1)
    ax.set(xlim=(-5,16),xlabel="Short rate (%)",ylabel="Paths per bin (%)")
    ax.text(.96,.88,f"Below zero: {np.mean(sample<0):.2%}",ha="right",transform=ax.transAxes)
save("support")

# Jamshidian decomposition. ATM physical payer, unit notional, annual coupons.
grid=[(e,n) for e in [1,2,3,5] for n in [1,2,3,5]]
def swaption(e,n,a,s):
    j=np.arange(1,n+1)
    p=D(e+j)
    ann=p.sum()
    strike=(D(e)-p[-1])/ann
    cash=np.full(n,strike)
    cash[-1]+=1
    w=B(a,j)*ou_sd(a,s,e)
    F=p/D(e)
    def bonds(z):
        return F*np.exp(-.5*w*w-w*z)
    z=brentq(lambda z:cash@bonds(z)-1,-20,20)
    K=bonds(z)
    d1=np.log(F/K)/w+w/2
    price=D(e)*(cash@(K*ndtr(-d1+w)-F*ndtr(-d1)))
    return price,price*np.sqrt(2*np.pi/e)/ann
def panel(a,s):
    return np.array([swaption(e,n,a,s) for e,n in grid])*1e4
truth=panel(.12,.01)
noise=np.random.default_rng(42).normal(0,1.5,len(grid))
market=truth*(1+noise/truth[:,1])[:,None]
def calibrate(target,col):
    return least_squares(lambda x:panel(*x)[:,col]-target[:,col],[.2,.008],
                         bounds=([.005,.001],[1,.05])).x
assert np.allclose(calibrate(truth,1),[.12,.01],atol=1e-7)
xp,xv=[calibrate(market,col) for col in (0,1)]
print("Price and normal vol fits",xp,xv)
a,b=panels("How well do swaptions identify mean reversion?","ATM normal volatility by expiry","Best fit at each mean reversion",
    "Synthetic • Annual physical payer swaptions. Each point on the right re-optimizes σ over the full panel.")
for i,n in enumerate([1,2,3,5]):
    a.plot([1,2,3,5],panel(*xv)[i::4,1],label=f"{n}Y swap")
    a.scatter([1,2,3,5],market[i::4,1],s=22,color=a.lines[-1].get_color())
a.set(xlabel="Expiry (years)",ylabel="Normal volatility (bp/√year)")
a.legend(ncol=2,fontsize=8)
speeds=np.linspace(.03,.25,40)
def profile(speed):
    return minimize_scalar(lambda s:np.mean((panel(speed,s)[:,1]-market[:,1])**2),
                           bounds=(.001,.03),method="bounded",options={"xatol":1e-9}).fun**.5
b.plot(speeds,[profile(x) for x in speeds])
b.axvline(.12,ls="--",color=orange,label="Generating a")
b.scatter([xv[0]],[profile(xv[0])],color=blue,label="Fitted a")
b.set(xlabel="Mean reversion (1/year)",ylabel="Normal vol RMSE (bp/√year)")
b.legend()
save("swaptions")
out=pd.DataFrame(grid,columns=["expiry_y","tenor_y"])
for name,values in [("true",truth),("noisy",market),("price_fit",panel(*xp)),("vol_fit",panel(*xv))]:
    out[name+"_price_bp"],out[name+"_normal_bp"]=values.T
    print(name,"RMSE",np.mean((values-market)**2,axis=0)**.5)
out.to_csv(root/"swaptions.csv",index=False)

# PCA on daily basis-point changes, fixed 2014–18 training sample.
train=hist.loc[:"2018"]
dy=np.diff(train.values,axis=0)*100
_,s,V=np.linalg.svd(dy-dy.mean(0),full_matrices=False)
share=s*s/(s@s)
print("Explained (%)",100*share[:3])
a,b=panels("How do Treasury yields move together?","Daily par yields, 2014–23","Principal components of daily changes, 2014–18",
    "U.S. Treasury • Own calculations. PCA uses the covariance of daily changes in basis points. Maturities are equally spaced on the right.")
for i in [0,3,7]:
    a.plot(hist.index,hist.iloc[:,i],lw=1.35,label=hist.columns[i])
a.legend()
a.set_ylabel("Yield (%)")
a.set_xlim(hist.index[[0,-1]])
b.axhline(0,color=ink,lw=.7)
for i in range(3):
    b.plot(np.arange(10),V[i]*np.sign(V[i,7]),"o-",ms=4,label=f"PC{i+1}  {share[i]:.1%}")
b.set(xticks=range(10),xticklabels="3m 6m 1y 2y 3y 5y 7y 10y 20y 30y".split(),ylabel="Loading",ylim=(-.85,.85))
b.legend(ncol=3,fontsize=9,loc="lower center")
save("factors")

# Reprice two freshly issued par bonds on a frozen cash-flow grid.
W=np.array([np.interp(np.arange(.5,10.01,.5),tenors,row) for row in np.eye(10)])
def pnl(start,end):
    ann=out=0.
    for j,h in enumerate((np.atleast_2d(end)@W/200).T,1):
        discount=(1-h*ann)/(1+h)
        assert np.all(discount>0)
        ann=ann+discount
        if j in (4,20):
            out=out+500000*(discount+start[3 if j==4 else 7]*ann/200-1)
    return out

rng=np.random.default_rng(20261223)
rows=[]
H=21
for i in range(len(train)-1,len(hist)-H,H):
    past=hist.values[:i+1]
    now=past[-1]
    assert abs(pnl(now,now)[0])<1e-7
    changes=np.diff(past,axis=0)
    X=np.column_stack([np.ones(len(changes)-1),changes[:-1]])
    beta=np.linalg.lstsq(X,changes[1:],rcond=None)[0]
    L=np.linalg.cholesky(np.cov((changes[1:]-X@beta).T))
    sim=np.tile(now,(2000,1))
    step=changes[-1]
    for _ in range(H):
        step=beta[0]+step@beta[1:]+rng.standard_normal(sim.shape)@L.T
        sim+=step
    model=pnl(now,sim)
    empirical=pnl(now,now+(past[H:]-past[:-H]))
    actual=pnl(now,hist.values[i+H])[0]
    rows.append([hist.index[i],hist.index[i+H],actual,*np.quantile(model,[.05,.95]),*np.quantile(empirical,[.05,.95])])
test=pd.DataFrame(rows,columns="start end actual var05 var95 hist05 hist95".split())
test.to_csv(root/"backtest.csv",index=False,float_format="%.2f")
print(test.iloc[-1])
a,b=panels("How often does P&L fall inside a 90% interval?","Out-of-sample results, 21 trading days","Final forecast, "+test.start.iloc[-1].strftime("%d %b %Y"),
    "U.S. Treasury • Own calculations. Hypothetical $1m portfolio repriced under yield shocks only. Each forecast uses an expanding sample.")
for key,name,vals,col in [("var","VAR",model,blue),("hist","Historical",empirical,orange)]:
    lo,hi=test[key+"05"],test[key+"95"]
    n=test.actual.between(lo,hi).sum()
    print(name,n,len(test),(hi-lo).mean())
    a.plot(test.end,lo/1000,color=col,label=f"{name}  {n}/{len(test)}",lw=1.5)
    a.plot(test.end,hi/1000,color=col,lw=1.5)
    b.hist(vals/1000,bins=32,density=True,histtype="step",lw=2,color=col,label=name)
a.scatter(test.end,test.actual/1000,color=ink,s=13,label="Realized shock",zorder=4)
a.set_ylabel("P&L ($ thousands)")
a.xaxis.set_major_locator(mdates.YearLocator())
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.legend(ncol=3,fontsize=8,loc="upper left")
a.set_ylim(top=test.actual.max()/1000+12)
b.axvline(actual/1000,color=ink,ls="--",label="Realized shock")
b.set(xlabel="P&L ($ thousands)",ylabel="Density per $1,000")
b.legend(fontsize=8)
save("backtest")

# Federal Reserve Board implementation notes for the IORB series above
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20210728a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220316a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220504a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220615a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220727a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220921a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20221102a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20221214a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20230201a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20230322a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20230503a1.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20230726a1.htm

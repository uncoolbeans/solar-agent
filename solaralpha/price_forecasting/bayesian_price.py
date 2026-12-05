"""Conjugate Bayesian residual-price model with causal online updating."""

from collections import deque

import numpy as np
from scipy.stats import t as student_t

from .features import FEATURE_FIELDS


ALPHAS=np.asarray((.10,.25,.50,.75,.90),dtype=np.float64)
N_BUCKETS=4*6*3*2
KAPPA0=10.
ALPHA0=2.
BETA0=.01
LATEST=FEATURE_FIELDS.index("price_lag_5m_aud_per_kwh")


def buckets(x):
    """Season × four-hour clock × latest-price regime × demand direction."""
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=len(FEATURE_FIELDS) or not np.isfinite(x).all():
        raise ValueError("Expected finite 41-column historical features")
    col={name:FEATURE_FIELDS.index(name) for name in
         ("local_month","hour_sin","hour_cos","price_lag_5m_aud_per_kwh",
          "demand_change_5m_vs_60m_mw")}
    month=np.rint(x[:,col["local_month"]]).astype(np.int16)
    if np.any((month<1)|(month>12)):
        raise ValueError("Invalid local month")
    season=(month%12)//3
    angle=np.mod(np.arctan2(x[:,col["hour_sin"]],x[:,col["hour_cos"]]),2*np.pi)
    block=(np.rint(angle*288/(2*np.pi)).astype(np.int32)%288)//48
    latest=x[:,col["price_lag_5m_aud_per_kwh"]]
    regime=np.where(latest<0,0,np.where(latest<.20,1,2))
    direction=(x[:,col["demand_change_5m_vs_60m_mw"]]>=0).astype(np.int8)
    return (((season*6+block)*3+regime)*2+direction).astype(np.int16)


def initial_statistics(x,y):
    y=np.asarray(y,dtype=np.float64)
    b=buckets(x)
    if y.shape!=(len(b),) or not np.isfinite(y).all():
        raise ValueError("Training labels must align and be finite")
    residual=y-np.asarray(x[:,LATEST],dtype=np.float64)
    return (np.bincount(b,minlength=N_BUCKETS).astype(np.float64),
            np.bincount(b,weights=residual,minlength=N_BUCKETS),
            np.bincount(b,weights=residual**2,minlength=N_BUCKETS))


def posterior(count,total,squares):
    """Return predictive location, scale, degrees of freedom and mean scale."""
    count=np.asarray(count,dtype=np.float64)
    total=np.asarray(total,dtype=np.float64)
    squares=np.asarray(squares,dtype=np.float64)
    if count.shape!=total.shape or count.shape!=squares.shape or np.any(count<0):
        raise ValueError("Invalid posterior sufficient statistics")
    n=np.maximum(count,1.)
    sample_mean=np.where(count>0,total/n,0.)
    within=np.maximum(0.,squares-total**2/n)
    kappa=KAPPA0+count
    alpha=ALPHA0+count/2
    beta=BETA0+.5*within+.5*KAPPA0*count/kappa*sample_mean**2
    location=total/kappa
    mean_scale=np.sqrt(beta/(alpha*kappa))
    predictive_scale=mean_scale*np.sqrt(kappa+1)
    return location,predictive_scale,2*alpha,mean_scale


def predict(x,stats):
    b=buckets(x)
    loc,scale,df,mean_scale=posterior(*(np.asarray(a)[b] for a in stats))
    latest=np.asarray(x[:,LATEST],dtype=np.float64)
    quantiles=latest[:,None]+loc[:,None]+student_t.ppf(ALPHAS[None,:],df[:,None])*scale[:,None]
    credible=latest[:,None]+loc[:,None]+student_t.ppf(
        np.asarray([.10,.90])[None,:],df[:,None])*mean_scale[:,None]
    return {"point":latest+loc,"quantiles":quantiles,
            "credible_10_90":credible,
            "credible_10_90_width":2*student_t.ppf(.9,df)*mean_scale,
            "predictive_10_90_width":quantiles[:,4]-quantiles[:,0]}


def online_predict(x,y,origin_epoch_s,horizon_minutes,stats):
    """Update only when each earlier target interval has ended by the origin."""
    b=buckets(x)
    y=np.asarray(y,dtype=np.float64)
    origin=np.asarray(origin_epoch_s,dtype=np.int64)
    if (y.shape!=(len(b),) or origin.shape!=(len(b),) or
            np.any(np.diff(origin)<=0)):
        raise ValueError("Online observations must be chronological and aligned")
    count,total,squares=(np.array(a,dtype=np.float64,copy=True) for a in stats)
    pending=deque()
    location=np.empty(len(b),dtype=np.float64)
    scale=np.empty(len(b),dtype=np.float64)
    df=np.empty(len(b),dtype=np.float64)
    mean_scale=np.empty(len(b),dtype=np.float64)
    for i,t in enumerate(origin):
        while pending and pending[0][0]<=t:
            _,j=pending.popleft()
            if np.isfinite(y[j]):
                residual=y[j]-float(x[j,LATEST])
                cell=int(b[j])
                count[cell]+=1
                total[cell]+=residual
                squares[cell]+=residual*residual
        cell=int(b[i])
        location[i],scale[i],df[i],mean_scale[i]=(
            float(a[0]) for a in posterior(count[cell:cell+1],
                                           total[cell:cell+1],squares[cell:cell+1]))
        # Do not read y[i] until its target interval has finished.
        pending.append((int(t)+(horizon_minutes+5)*60,i))
    latest=np.asarray(x[:,LATEST],dtype=np.float64)
    quantiles=latest[:,None]+location[:,None]+student_t.ppf(ALPHAS[None,:],df[:,None])*scale[:,None]
    credible=latest[:,None]+location[:,None]+student_t.ppf(
        np.asarray([.10,.90])[None,:],df[:,None])*mean_scale[:,None]
    return {"point":latest+location,"quantiles":quantiles,
            "credible_10_90":credible,
            "credible_10_90_width":2*student_t.ppf(.9,df)*mean_scale,
            "predictive_10_90_width":quantiles[:,4]-quantiles[:,0]}

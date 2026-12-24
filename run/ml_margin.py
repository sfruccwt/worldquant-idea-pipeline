"""Estimate stock forecasts with separate penalties on rebalancing and daily payoff risk."""
from itertools import product
import numpy as np


def families():
    return [("close","close_volume","move_volume","close_liquid","reaction"),
            ("cash","income","operations","eps","cash_risk"),
            ("skew","skew_risk","forward","slope_risk","spot"),
            ("move","short","short_risk","post","reaction_volume","revision")]


def unpack_fold(record, keys):
    n=len(keys)
    date=record["period"]
    if date not in ("fit","check") or record["pool"] not in ("all","liquid"):
        raise ValueError("Unexpected estimation block")
    size=record["days"]
    if size<(620 if date=="fit" else 415) or record["samples"]<size*30:
        raise ValueError("Short historical block")
    out={}
    for key in (("gram","shift","risk") if date=="fit" else ("risk",)):
        values=np.asarray(record[key],dtype=float)
        i,j=np.triu_indices(n)
        if values.shape!=i.shape or not np.isfinite(values).all():
            raise ValueError("Expected a finite upper triangle")
        q=np.zeros((n,n))
        q[i,j]=q[j,i]=values
        if np.linalg.eigvalsh(q).min() < -1.e-10:
            raise ValueError("Invalid second moment")
        out[key]=q
    v=np.asarray(record["xy"],dtype=float)
    if v.shape!=(n,) or not np.isfinite(v).all():
        raise ValueError("Missing stock responses")
    return dict(out,xy=v)


def unpack_margin(archive):
    keys=archive["keys"]
    if archive["decay"]!=12:
        raise ValueError("Expected twelve weighted observations")
    if not keys or keys!=[k for group in families() for k in group if k in keys]:
        raise ValueError("Duplicate or empty predictors")
    periods=[("fit","all"),("fit","liquid"),("check","all"),("check","liquid")]
    if [(q["period"],q["pool"]) for q in archive["blocks"]]!=periods:
        raise ValueError("Require two separate stock populations for each period")
    return keys,[unpack_fold(b,keys) for b in archive["blocks"]]


def fit_margin(rows, idx, penalty):
    """Solve a four-variable regularized forecast problem for the selected stock features."""
    choose=np.ix_(idx,idx)
    mix={k:(rows[0][k]+rows[1][k])/2 for k in ("gram","shift","risk","xy")}
    gram=mix["gram"][choose]
    if np.diag(gram).min()<1.e-8:
        return None
    h=gram+.15*np.diag(np.diag(gram))
    if penalty:
        for name,scale in (("risk",1.),("shift",.5)):
            matrix=mix[name][choose]
            if np.trace(matrix)<=1.e-12:
                return None
            h+=scale*np.trace(gram)*matrix/np.trace(matrix)
    return np.linalg.solve(h,mix["xy"][idx])


def exposure_stats(rows, coef):
    out=[]
    for row in rows:
        risk=coef@row["risk"]@coef
        mu=coef@row["xy"]
        s=np.sqrt(252/risk)*mu if risk>1.e-18 else 0.
        item=dict(unitReturn=float(mu),annualRatio=float(s))
        if "gram" in row:
            item.update(improvement=float(2*mu-coef@row["gram"]@coef),
                        change=float(coef@row["shift"]@coef),
                        exposure=float(coef@row["gram"]@coef))
        out.append(item)
    return out


def margin_choices(archive):
    keys,rows=unpack_margin(archive)
    groups=[[k for k in group if k in keys] for group in families()]
    if any(not g for g in groups):
        raise ValueError("All stock feature categories required")
    choices=[]
    for support in product(*groups):
        if len({key.split("_")[0] for key in support})!=4:
            continue
        idx=[keys.index(k) for k in support]
        models={}
        for mode,penalty,columns in [("guarded",True,idx),("plain",False,idx),("shorter",True,idx[:3])]:
            value=fit_margin(rows,columns,penalty)
            if value is None or np.min(abs(value))<=1.e-11:
                break
            b=np.zeros(len(keys))
            b[columns]=value
            info=exposure_stats(rows,b)
            models[mode]=dict(terms={keys[j]:float(b[j]) for j in columns},blocks=info)
        if len(models)!=3:
            continue
        target=models["guarded"]["blocks"]
        if min(x["improvement"] for x in target[:2])<=0:
            continue
        checks=[x["annualRatio"] for x in target[2:]]
        criterion=.5*(min(checks)+sum(checks)/2)
        choices.append(dict(support=list(support),models=models,criterion=criterion))
    return sorted(choices,key=lambda c:-c["criterion"])


def margin_sequence(archive, choices, cut=.72):
    """Prioritize distinct training exposures on each pass, retaining the original ordering within a pass."""
    keys,rows=unpack_margin(archive)
    metric=(rows[0]["gram"]+rows[1]["gram"])/2
    pending=list(choices)
    while pending:
        postponed=[]
        chosen=[]
        for item in pending:
            terms=item["models"]["guarded"]["terms"]
            loading=np.array([terms.get(k,0.) for k in keys])
            loading=loading/np.sqrt(loading@metric@loading)
            if any(abs(x@metric@loading)>cut for x in chosen):
                postponed.append(item)
            else:
                chosen.append(loading)
                yield item
        pending=postponed

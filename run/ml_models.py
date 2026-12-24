"""Stock-level forecasts for Python REGULAR. No fitted weights are shipped."""

ARMS = ("interaction", "linear", "reversal", "dislocation")
SETTINGS = dict(instrumentType="EQUITY", region="USA", universe="TOP3000", delay=1,
                language="PYTHON", lookback=96, decay=6, neutralization="INDUSTRY",
                truncation=0.01, pasteurization="ON", visualization=False,
                testPeriod="P1Y", simulationMode="FULL")


def source(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    cols = "m, p, z, m*z, p*z, m*p, p*np.abs(p)" if arm == "interaction" else "m, p, z"
    size = 7 if arm == "interaction" else 3
    code = f'''from brain.alphas import alpha
import numpy as np
import numpy.typing as npt


@alpha(data=["returns", "volume", "close", "vwap"], store=[])
def pressure(data, store) -> npt.NDArray[np.float32]:
    r = data.returns
    v = data.volume
    c = data.close
    w = data.vwap
    u = data.universe
    out = np.full(r.shape[1], np.nan, dtype=np.float32)
    t = r.shape[0] - 1
    if t < 38:
        return out
    gram = np.zeros(({size}, {size}))
    cross = np.zeros({size})
    count = 0
    for s in [t] + list(range(t - 5, 4, -4)):
        avg = np.mean(v[s-5:s], axis=0)
        valid = (u[s] == 1) & (v[s] > 0) & (avg > 0) & (w[s] > 0) & (c[s] > 0)
        valid = valid & np.isfinite(avg) & np.isfinite(v[s]) & np.isfinite(w[s]) & np.isfinite(c[s])
        valid = valid & np.isfinite(r[s] + r[s-1] + r[s-2])
        if s < t:
            y = (1+r[s+2]) * (1+r[s+3]) * (1+r[s+4]) - 1
            valid = valid & np.isfinite(y)
        if np.sum(valid) < 100:
            if s == t:
                return out
            continue
        m = np.clip((r[s, valid] + r[s-1, valid] + r[s-2, valid]) / 0.03, -3., 3.)
        p = np.clip((c[s, valid] / w[s, valid] - 1) / 0.015, -3., 3.)
        z = (v[s, valid] - avg[valid]) / (v[s, valid] + avg[valid])
        x = np.column_stack(({cols})).astype(np.float64)
        x = x - np.mean(x, axis=0)
        if s == t:
'''
    if arm in ("reversal", "dislocation"):
        j = 0 if arm == "reversal" else 1
        return code + f'''            out[valid] = -x[:, {j}]
            return out
    return out'''
    return code + f'''            score_x = x
            current = valid
        else:
            target = np.clip(y[valid], -0.12, 0.12)
            gram += x.T @ x
            cross += x.T @ (target - np.mean(target))
            count += 1
    if count >= 6:
        penalty = 0.05 * np.diag(np.diag(gram)) + 1e-8 * np.eye({size})
        beta = np.linalg.solve(gram + penalty, cross)
        out[current] = score_x @ beta
    return out'''


def arms():
    return [dict(arm=a, request=dict(type="REGULAR", settings=dict(SETTINGS), regular=source(a)))
            for a in ARMS]

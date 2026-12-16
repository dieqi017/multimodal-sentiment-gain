"""S1 exploratory diagnostics. Arguments: paired.csv meta.csv."""

import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1])
m = pd.read_csv(sys.argv[2], dtype={"clip_id": str}).query("mode=='valid'").copy()
m.index = m.video_id + "/" + m.clip_id
assert m.index.is_unique and d.sample_id.is_unique
o = d.query("role=='c_b_overlap'")
print(o.filter(like="error_").mean())
d = d.query("role=='c_main'")
m = m.loc[d.sample_id]
y = d.label.values
assert np.allclose(y, m.label)
x = d.filter(regex="^pred_Fixed").values
l = m[["label_T", "label_A", "label_V"]].values
a = x.mean(1)
r = y - a
D = x - a[:, None]


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


for i, j in [(1, 0), (2, 0), (1, 2)]:
    print(corr(x[:, i] - x[:, j], l[:, i] - l[:, j]))
h = abs(l[:, 1:] - l[:, :1]).max(1)
for c in [h >= 0.6, h >= 0.6 - 1e-9]:
    print(c.sum(), abs(x[c] - y[c, None]).mean(0))
print([np.polyfit(a, v, 1) for v in D.T])
g = lambda z: (abs(r) - abs(r[:, None] - z).min(1)).mean()
rng = np.random.default_rng(42)
idx = np.unique(d.video_id, return_inverse=True)[1]
assert len(d) == 509 and idx.max() == 88
for name, f in zip(
    ["clip_flip", "shuffle", "video_flip"],
    [
        lambda: D * rng.choice([-1, 1], (509, 1)),
        lambda: rng.permutation(D),
        lambda: D * rng.choice([-1, 1], (89, 1))[idx],
    ],
):
    z = np.array([g(f()) for i in range(10000)])
    print(name, g(D), z.mean(), np.quantile(z, [0.025, 0.975]), (1 + sum(z >= g(D))) / 10001)

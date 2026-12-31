"""sample_iter with a generator that reuses one array. True means: a near -2, b near 2.7."""
import numpy as np
import rustmc as rmc

m = rmc.ModelBuilder()
a = m.normal_prior("a", 0.0, 1.0)
m.normal_likelihood("obs", a * "x", 1.0, "y")
c = m.compile()


def rows(reuse):
    buf = np.zeros(2)
    for name, value in (("a", -3.0), ("b", 4.0)):
        if not reuse:
            buf = np.zeros(2)
        buf.fill(value)
        yield name, {"x": np.ones(2), "y": buf}


for reuse in (False, True):
    for chunk in (1, 2, None):
        kw = {} if chunk is None else {"chunk_size": chunk}
        got = c.sample_iter(rows(reuse), chains=2, draws=500, warmup=300, show_progress=False, **kw)
        print("reused array" if reuse else "new arrays  ", "chunk", chunk or "default",
              {i.id: round(float(i.fit.mean()["a"]), 2) for i in got})

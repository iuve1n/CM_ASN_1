import numpy as np

P1_DATA = {
    "A": dict(c=(-3, 4, -2),  ab=(-0.5, 3), x0=2.2, d=1, extra=(2, 3, 4)),
    "B": dict(c=(-6, 13, -10), ab=(0.5, 4),  x0=3.2, d=1, extra=(3, 4, 5)),
    "C": dict(c=(-5, 11, -15), ab=(1.5, 5),  x0=4.2, d=8, extra=(4, 5, 6)),
    "D": dict(c=(-5, 12, -8),  ab=(-0.5, 3), x0=2.2, d=5, extra=(2, 3, 4)),
    "E": dict(c=(-7, 20, -24), ab=(1.5, 5),  x0=4.2, d=5, extra=(4, 5, 6)),
    "F": dict(c=(-5, 9, -5),   ab=(-0.5, 3), x0=2.2, d=2, extra=(2, 3, 4)),
}
P234_DATA = {
    "A": dict(k=1, r=1, s=1,  ab4=(-3, 7),  x04=3),
    "B": dict(k=2, r=2, s=-2, ab4=(-6, 4),  x04=-4),
    "C": dict(k=3, r=3, s=3,  ab4=(-1, 9),  x04=5),
    "D": dict(k=4, r=4, s=-1, ab4=(-5, 5),  x04=-3),
    "E": dict(k=5, r=5, s=2,  ab4=(-2, 8),  x04=0),
    "F": dict(k=6, r=6, s=-3, ab4=(-7, 3),  x04=-1),
}

def build_problems(set_letter):
    """Return {'P1': dict(f, df, g, ab, x0), ...} for the given set."""
    p1, p = P1_DATA[set_letter], P234_DATA[set_letter]
    c2, c1, c0 = p1["c"]
    d, k, r, s = p1["d"], p["k"], p["r"], p["s"]

    f1 = lambda x: x**3 + c2 * x**2 + c1 * x + c0
    df1 = lambda x: 3 * x**2 + 2 * c2 * x + c1
    g1 = lambda x: x - f1(x) / d

    f2 = lambda x: np.exp(-x) - k * x
    df2 = lambda x: -np.exp(-x) - k
    g2 = lambda x: np.exp(-x) / k

    f3 = lambda x: (x - r) ** 3
    df3 = lambda x: 3 * (x - r) ** 2
    g3 = lambda x: x - f3(x)

    f4 = lambda x: np.arctan(x - s)
    df4 = lambda x: 1 / (1 + (x - s) ** 2)
    g4 = lambda x: x - np.arctan(x - s)

    return {
        "P1": dict(f=f1, df=df1, g=g1, ab=p1["ab"], x0=p1["x0"], extra=p1["extra"]),
        "P2": dict(f=f2, df=df2, g=g2, ab=(0, 1), x0=0.5),
        "P3": dict(f=f3, df=df3, g=g3, ab=(r - 1, r + 1.5), x0=r + 1.5),
        "P4": dict(f=f4, df=df4, g=g4, ab=p["ab4"], x0=p["x04"]),
    }

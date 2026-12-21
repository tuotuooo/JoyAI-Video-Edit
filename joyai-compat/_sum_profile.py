import sys

path = sys.argv[1]
lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()


def to_ms(tok):
    for unit, scale in (("ms", 1.0), ("us", 1e-3), ("s", 1e3)):
        if tok.endswith(unit):
            try:
                return float(tok[: -len(unit)]) * scale
            except ValueError:
                return 0.0
    return 0.0


start = [i for i, l in enumerate(lines) if l.strip().startswith("Name")][0]
cats = {}
for l in lines[start + 2:]:
    if l.startswith("Self CPU"):
        break
    if not l.strip() or l.startswith("---"):
        continue
    toks = l.split()
    if len(toks) < 8:
        continue
    try:
        calls = int(toks[-1])
    except Exception:
        continue
    total = to_ms(toks[-3])  # Self CUDA
    name = l[: l.rfind("0.00%")] if "0.00%" in l else " ".join(toks[:-10])
    name = name.strip()
    low = name.lower()
    if name.startswith("nvjet") or "xmma" in name or "cutlass" in low or "gemm" in low:
        k = "gemm"
    elif "sdpa" in name or "flash" in name or "attention" in low:
        k = "attention"
    elif "layer_norm" in name or "rms_norm" in name:
        k = "norm"
    elif "elementwise" in name or "vectorized" in name or "unrolled" in name:
        k = "elementwise"
    elif "memcpy" in low:
        k = "memcpy"
    elif "conv" in low or "implicit_gemm" in low:
        k = "conv/vae"
    elif "reduce" in low:
        k = "reduce"
    else:
        k = "other:" + name[:45]
    c = cats.setdefault(k, [0.0, 0, 0])
    c[0] += total
    c[1] += calls
    c[2] += 1
for k, v in sorted(cats.items(), key=lambda x: -x[1][0]):
    print(f"{k:55s} total={v[0]:7.1f} ms calls={v[1]:5d} kernels={v[2]:3d}")
print("sum", round(sum(v[0] for v in cats.values()), 1))

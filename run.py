#!/usr/bin/env python3
"""int32 tensor_tensor right_shift: the device shifts logically, nki.simulate keeps the sign.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512


@nki.jit
def int_shift(p, q):
    out = nl.ndarray(p.shape, nl.int32, buffer=nl.shared_hbm)
    a = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    b = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    r = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=p)
    nisa.dma_copy(dst=b, src=q)
    nisa.tensor_tensor(dst=r, data1=a, data2=b, op=nl.right_shift)
    nisa.dma_copy(dst=out, src=r)
    return out


def main():
    trn.header("int32 right_shift: device vs nki.simulate vs compiled-program simulation")
    rng = np.random.default_rng(0)
    p = rng.integers(-100000, 100000, (P, F)).astype(np.int32)
    q = rng.integers(0, 8, (P, F)).astype(np.int32)
    p[0, :2], q[0, :2] = [-8, 8], [1, 1]
    rules = {"arithmetic (sign kept, C/NumPy >>)": p >> q,
             "logical (zero fill)": (p.view(np.uint32) >> q.astype(np.uint32)).view(np.int32)}

    sim = np.asarray(trn.simulate(int_shift, p, q))
    neff, comp = trn.compile_trn2(int_shift, p, q, simulate_compiled=True)
    comp = np.asarray(comp)
    dev = trn.Device(0).run(neff, {"p": p, "q": q})["output_0"]

    print(f"{p.size} elements, p in [-1e5, 1e5), shift in [0, 8)")
    print(f"first two: {p[0, :2].tolist()} >> {q[0, :2].tolist()}")
    for name, got in (("device", dev), ("nki.simulate", sim), ("compiled-program simulation", comp)):
        print(f"\n{name}: first two = {got[0, :2].tolist()}")
        for rule, want in rules.items():
            print(f"   matches {rule:36s}: {np.mean(got == want) * 100:6.2f} %")
    diff = int((dev != sim).sum())
    print(f"\ndevice != nki.simulate on {diff} of {p.size} elements (all of them negative inputs)")
    return trn.verdict(diff > 0, f"device and nki.simulate disagree on {diff}/{p.size} int32 right shifts")


if __name__ == "__main__":
    sys.exit(main())

# int32 right shift: the device shifts logically, nki.simulate keeps the sign

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nisa.tensor_tensor(op=nl.right_shift)` on int32 tiles. The device fills with zeros (logical shift: `-8 >> 1 = 2147483644`); `nki.simulate` keeps the sign (arithmetic shift: `-8 >> 1 = -4`). The compiled-program simulation agrees with the device. Every negative input differs.

## Expected

`nki.simulate` should match the hardware, and the documentation should say that `right_shift` on a signed type is logical (it differs from NumPy and C `>>`).

## Why it matters

Bit tricks on signed integers (sign extraction, packing, hashing) pass in `nki.simulate` and are wrong on the device.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
int32 right_shift: device vs nki.simulate vs compiled-program simulation
65536 elements, p in [-1e5, 1e5), shift in [0, 8)
first two: [-8, 8] >> [1, 1]

device: first two = [2147483644, 4]
   matches arithmetic (sign kept, C/NumPy >>)  :  56.31 %
   matches logical (zero fill)                 : 100.00 %

nki.simulate: first two = [-4, 4]
   matches arithmetic (sign kept, C/NumPy >>)  : 100.00 %
   matches logical (zero fill)                 :  56.31 %

compiled-program simulation: first two = [2147483644, 4]
   matches arithmetic (sign kept, C/NumPy >>)  :  56.31 %
   matches logical (zero fill)                 : 100.00 %

device != nki.simulate on 28630 of 65536 elements (all of them negative inputs)

VERDICT: REPRODUCED -- device and nki.simulate disagree on 28630/65536 int32 right shifts
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0

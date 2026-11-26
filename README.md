# Parallel Multi-Kernel Convolution

**The core of a convolutional neural network layer in C, made up to 98× faster with OpenMP threads, SSE vector instructions and a cache-friendly data layout.**

[![Build and test](https://github.com/leahweldon/Parallel-Multi-Kernel-Convolution/actions/workflows/build.yml/badge.svg)](https://github.com/leahweldon/Parallel-Multi-Kernel-Convolution/actions/workflows/build.yml)
![C](https://img.shields.io/badge/C-OpenMP%20·%20SSE4-3f5e73)
![x86-64](https://img.shields.io/badge/platform-x86--64%20Linux-c9a227)

![Speed-up over the scalar reference for 13 configurations, up to 98×](docs/figures/speedup-2024.png)

A convolutional layer slides many small kernels over an image with many channels, and multiplies and sums at every position. The work grows quickly: a 128 × 128 image with 256 channels and 256 7 × 7 kernels needs **over 52 billion multiply-adds**. Our task was to make the course's straightforward scalar version as fast as possible on a multicore x86 server, while producing the same output.

A team project by Faith Olopade, Darius Pop and me for CSU33014 Concurrent Systems I at Trinity College Dublin (2024).

## How it's faster

All of our work is in `student_conv()` in [`src/conv-harness.c`](src/conv-harness.c). It combines three optimisations:

**1. Threads across kernels (OpenMP).** Each output kernel's result is independent of the others, so `#pragma omp parallel for` hands whole kernels to different threads. They never write to the same memory, so no locking is needed. The target server could run 64 threads.

**2. Four channels per instruction (SSE).** The innermost loop works on 32 channels at a time, as eight 128-bit SSE multiplies of four floats each. The products are widened to double precision before they're added up, so the result still matches the scalar reference.

```c
__m128 img4 = _mm_loadu_ps(&image[pw+kx][ph+ky][channel + group*4]);
__m128 krn4 = _mm_load_ps(&kernel[kx][ky][channel + group*4]);
__m128 mul4 = _mm_mul_ps(img4, krn4);
sum_lo = _mm_add_pd(sum_lo, _mm_cvtps_pd(mul4));                     // lanes 0–1
sum_hi = _mm_add_pd(sum_hi, _mm_cvtps_pd(_mm_movehl_ps(mul4, mul4))); // lanes 2–3
```

**3. A better memory layout.** The input kernels are stored as `[kernel][channel][x][y]` in 16-bit integers, so stepping through channels jumps around memory. Each thread first copies its kernel into a 16-byte-aligned float array laid out as `[x][y][channel]`. The channels it loads together are then side by side, which suits both the cache and aligned SSE loads.

## Where the speed comes from

Re-running the code in 2026 on a 2-core machine separates the two effects. On a single thread, vectorisation and the new layout give about **3–4×**. A second thread then roughly doubles that, so the threading scales almost perfectly.

![Speed-up with one thread and with two, for five configurations](docs/figures/speedup-breakdown.png)

On Trinity's 64-thread server in 2024, the same code reached 6× on the smallest problem and **98×** on the largest. The bigger the problem, the more kernels there are to share among the threads.

| Image | Kernel | Channels | Kernels | Reference | Optimised | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| 16 × 16 | 7 × 7 | 32 | 32 | 48 ms | 7.8 ms | 6.2× |
| 128 × 128 | 3 × 3 | 128 | 32 | 1.79 s | 28 ms | 63.8× |
| 16 × 16 | 7 × 7 | 1,024 | 1,024 | 39.9 s | 421 ms | 94.8× |
| 128 × 128 | 3 × 3 | 128 | 2,048 | 90.4 s | 939 ms | 96.3× |
| 128 × 128 | 7 × 7 | 256 | 256 | 134.3 s | 1.37 s | **98.3×** |

[`results/historical-benchmarks.csv`](results/historical-benchmarks.csv) has all 13 configurations from our report, and [`results/benchmark-2-core.csv`](results/benchmark-2-core.csv) has the 2026 measurements.

## Build and run

You need GCC with OpenMP on an x86-64 machine. The code uses Intel SSE intrinsics, so it won't build natively on ARM, including Apple Silicon.

```bash
make
OMP_NUM_THREADS=4 ./conv-harness 64 64 3 128 128   # width height kernel-order channels kernels
```

The harness runs the scalar reference and our version on the same random input, prints both times and the speed-up, and checks that the outputs match. Kernel orders can be 1, 3, 5 or 7, and the channel count must be a multiple of 32.

```bash
make test                    # four configurations, each checked against the reference
bash scripts/benchmark.sh    # timings with 1 thread and with every core, written to results/
python3 scripts/plot_results.py   # redraws the charts (needs matplotlib)
```

Every push builds the code, checks it against the reference and runs the benchmark in [GitHub Actions](.github/workflows/build.yml). The speed-up table appears in each run's summary.

## Project structure

```text
├── src/conv-harness.c                 # test harness, scalar reference and our student_conv()
├── scripts/
│   ├── smoke-test.sh                  # make test
│   ├── benchmark.sh
│   └── plot_results.py
├── results/                           # 2024 and 2026 measurements
├── docs/
│   ├── figures/
│   ├── original-group-report-public.pdf
│   └── PROVENANCE.md
└── Makefile
```

## Team and credits

**Faith Olopade, Darius Pop and Leah Weldon.** Our [report](docs/original-group-report-public.pdf) covers the design, the experiments and the results.

The test harness and the scalar reference version were written by **Dr David Gregg**, who taught the module, and carry his credit in the source. See [PROVENANCE.md](docs/PROVENANCE.md) for where each file comes from.

# Experiment 6: CUDA Memory Optimization

Ishani Goudar

## Aim
To study how the way a GPU reads and writes memory affects its speed, using matrix transpose and matrix multiplication.

## Toolkit Used
| Item | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| CUDA Toolkit | 13.4 (V13.4.92) |
| OS / Terminal | Windows, x64 Native Tools Command Prompt |

## How to Run
```
nvcc exp6.cu -o exp6.exe
exp6.exe
```

## Results
### Matrix Transpose
| Run | Uncoalesced (ms) | Coalesced (ms) | Speedup |
|---|---|---|---|
| 1 | 0.798 | 0.412 | 1.94x |
| 2 | 0.798 | 0.413 | 1.93x |
| 3 | 0.800 | 0.414 | 1.93x |
| **Average** | **0.799** | **0.413** | **1.93x** |

Average bandwidth: 168.1 GB/s (uncoalesced) and 324.9 GB/s (coalesced).

### Matrix Multiplication
| Run | Time (ms) | GFLOPS |
|---|---|---|
| 1 | 1.552 | 1383.6 |
| 2 | 1.554 | 1381.5 |
| 3 | 1.546 | 1389.2 |
| **Average** | **1.551** | **1384.8** |

All runs passed verification.

### Graph
![Transpose performance](comparison_graph.svg)

## Screenshots
### CUDA Version
![CUDA version](screenshots/cuda_version.png)

### GPU Information
![GPU info](screenshots/gpu_info.png)

### Program Runs
![Run 1](screenshots/run1.png)
![Run 2](screenshots/run2.png)
![Run 3](screenshots/run3.png)

## Conclusion
The coalesced transpose was about 1.93 times faster than the uncoalesced one, although both do the same job. The order in which a GPU accesses memory matters a lot. Matrix multiplication here is a basic version and was not compared with an optimized one.

## Files
- `exp6.cu`: source code
- `comparison_graph.svg`: transpose timing graph
- `screenshots/`: output screenshots

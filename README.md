# Lagrange Solver for Fast Matrix Multiplication Algorithms

> [!TIP]
> **Fair play:** Cloning or using this repo? Be a good sport and leave a **⭐ Star** on your way out — it keeps open-source karma balanced!

A Python implementation of a **Lagrange-based solver** for discovering fast bilinear matrix multiplication algorithms with fewer than \(n^3\) multiplications.

---

## Overview & Reference

This script (`strassen_nxn_Lagrange.py`) implements the continuous relaxation and Lagrange multiplier approach for learning Strassen-like matrix multiplication schemes, as introduced by Veit Elser:

* **Primary Paper:** V. Elser, *"A Network That Learns Strassen Multiplication"*, Journal of Machine Learning Research (JMLR), Vol. 17, 2016 — [Read on ResearchGate](https://researchgate.net)
* **Output Format:** Discovers **floating-point** factor matrices \((W_a, W_b, W_c)\) satisfying the Brent equations for \(n \times n\) matrix multiplication.

## Quickstart

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd lagrangeSolverForFindingMatrixMultAlgorithms
   ```
2. **Run the solver:**
   ```bash
   python3 strassen_nxn_Lagrange.py
   ```

## Related Repositories & Publications

Explore other approaches for discovering fast matrix multiplication schemes in this suite:

| Repository / Paper | Method | Solution Type |
| :--- | :--- | :--- |
| **[searching-for-fast-MM-algorithms](https://github.com)** | Backpropagation + Difference-Map / Heuristic Search (Python & C++) | **Discrete Integer** \(W_a, W_b, W_c \in \{-1, 0, 1\}\) |
| **[findingFloatMatrixMultiplicationAlgorithmsCUDA](https://github.com)** | Massively Parallel Backpropagation (CUDA / C++) | **Continuous Float** (GPU-accelerated) |
| **[ResearchGate Paper (2020)](https://researchgate.net)** | *Searching for fast matrix multiplication algorithms* | Theoretical & Empirical Study |

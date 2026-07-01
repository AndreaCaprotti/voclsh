# shadows.py — Minimax Variance for Classical Shadow Tomography

`shadows.py` is a unified, self-contained Python script that computes the minimax variance of the optimal linear unbiased estimator for classical shadow tomography. Given a POVM `{E_i}` and an observable `O`, it finds:

```
V* = max_ρ { b^T W(ρ)^{-1} b − Tr(Oρ)² }
```

where `W(ρ) = pcm^T diag(1/p(ρ)) pcm` is the Fisher information matrix in the POVM subspace, `p_i(ρ) = Tr(E_i ρ)` are the outcome probabilities, and `b` is the observable projected onto the POVM subspace. The script offers three solvers (SDP, Kronecker SDP, Frank–Wolfe) covering problem sizes from N=1 to N≥10 qubits, and supports five built-in single-qubit POVMs plus custom POVM and observable files.

---

## Installation

```bash
pip install numpy scipy cvxpy clarabel
```

Optional (for the `kron` solver only — requires a MOSEK licence):
```bash
pip install mosek
```

The `sdp` and `fw` solvers work without MOSEK.

---

## The Three Solvers

### `--solver sdp`  (General SDP, CVXPY)

Solves the exact minimax SDP using CVXPY. Works for any POVM (product or not). Computes three quantities:

- **V\*** — minimax worst-case variance (global maximum over all states ρ)
- **V_can** — worst-case variance of the canonical estimator (minimum-norm unbiased estimator)
- **V_min** — best-case variance (global minimum over pure states, via L-BFGS-B)
- **ρ\*** — worst-case density matrix (printed as eigenvalues)

**When to use:** N ≤ 5 for product POVMs with small per-qubit effect count (e.g. xz, xy, pauli6). Custom POVMs of any structure.

**Backends:** CLARABEL (default, free) or MOSEK (`--backend MOSEK`).

### `--solver kron`  (Kronecker SDP, MOSEK Fusion)

Exploits the Kronecker product structure of N-qubit product POVMs to avoid materialising the full `(4^N, 2^N, 2^N)` effects array. Computes:

- **V\*** — exact minimax variance (certified by MOSEK)
- **V_can** — worst-case canonical variance via Kronecker inverse + small d×d SDP (computed by default, disable with `--no-vcan`)
- **V_min** — best-case pure-state variance via L-BFGS-B + Kronecker CG solve (opt-in with `--vmin`; slow at N≥8)
- **ρ\*** — worst-case density matrix (printed as eigenvalues)

Works with all built-in POVMs. For complex POVMs (xy, yz, sic, pauli6), the density matrix ρ is Hermitian and generally complex. MOSEK Fusion only exposes real PSD cones (its native complex Hermitian PSD support is in the lower-level Task API only), so the solver automatically uses a **real embedding**: J(ρ) = [[Re(ρ), −Im(ρ)], [Im(ρ), Re(ρ)]], a 2d×2d real symmetric PSD matrix. The key identity Tr(J(B) J(ρ)) / 2 = Tr(B ρ) means all constraints remain exact and the Kronecker pcm structure is preserved. The cost is that the PSD variable is 4× larger, so MOSEK's internal factorisation takes ~8× longer at the same N.

**When to use:** N ≤ 8 (`xz`) or N ≤ 6–7 (complex POVMs) when exact certified V\* is needed and MOSEK is available.

**Approximate memory and solve time (xz POVM, r=3, real path):**

| N | basis matrices | pcm data |
|---|---------------|----------|
| 5 | ~6 MB | ~1.5 MB |
| 6 | ~24 MB | ~6 MB |
| 7 | ~286 MB | ~72 MB |
| 8 | ~3.4 GB | ~865 MB |

Complex POVMs (r=4, 2d×2d PSD) use ~4× more memory and ~8× more solve time at the same N.

### `--solver fw`  (Frank–Wolfe on the spectahedron)

Maximises V(ρ) directly over the set of density matrices using the Frank–Wolfe (conditional gradient) algorithm. Since V(ρ) is concave, FW converges O(1/k) to the global maximum. The FW oracle uses Lanczos (`eigsh`) for the leading eigenvector — O(d²) per step instead of O(d³). Computes:

- **V\*** — approximate minimax variance (accuracy increases with `--fw-steps`)
- **V_can** — canonical worst-case variance via Kronecker inverse + d×d SDP (computed by default, disable with `--no-vcan`)
- **V_min** — best-case pure-state variance (opt-in with `--vmin`)
- **ρ\*** — approximate worst-case density matrix

Works with all built-in POVMs including complex ones (xy, yz, sic, pauli6). Multiple restarts are used; the best result is returned.

**When to use:** N ≥ 6 when MOSEK is unavailable, or N ≥ 9 where even the Kronecker SDP is memory-limited. Convergence accuracy increases with `--fw-steps`.

**Enable/disable switch:** set `ENABLE_FW = False` near the top of `shadows.py` to disable this solver entirely (raises `NotImplementedError`).

---

## POVM Options

All POVMs are single-qubit and used as a tensor product for N-qubit systems.

| Name | Effects | Subspace | r | Complex? | kron PSD size |
|------|---------|----------|---|----------|---------------|
| `xz` | `{(I±X)/4, (I±Z)/4}` | span{I, X, Z} | 3 | No | d×d (fast) |
| `xy` | `{(I±X)/4, (I±Y)/4}` | span{I, X, Y} | 3 | Yes | 2d×2d (8× slower) |
| `yz` | `{(I±Y)/4, (I±Z)/4}` | span{I, Y, Z} | 3 | Yes | 2d×2d (8× slower) |
| `sic` | standard qubit SIC-POVM | full M₂ | 4 | Yes | 2d×2d (8× slower) |
| `pauli6` | `(1/3)|e_i><e_i|` for 6 Pauli eigenstates | full M₂ | 4 | Yes | 2d×2d (8× slower) |

The SIC-POVM uses the states:
```
|ψ₀⟩ = |0⟩
|ψ₁⟩ = (1/√3)|0⟩ + √(2/3)|1⟩
|ψ₂⟩ = (1/√3)|0⟩ + √(2/3) e^{2πi/3} |1⟩
|ψ₃⟩ = (1/√3)|0⟩ + √(2/3) e^{4πi/3} |1⟩
```
with `E_i = |ψ_i⟩⟨ψ_i| / 2`.

For `pauli6`, each effect is `(1/3)|e_i⟩⟨e_i|` for the six Pauli eigenstates `{|±x⟩, |±y⟩, |±z⟩}`, which sum to `(1/3)(I + I + I) = I`.

Custom POVM: `--povm-file path.npy` loads a `(n, d, d)` complex array of effects (must sum to identity).

---

## Observable Options

| Name | Formula |
|------|---------|
| `sum_local` (default) | O = Σₖ I⊗…⊗ σ(θ)_k ⊗…⊗ I,  σ(θ) = cos(θ/2)X + sin(θ/2)Z |
| `product_pure` | O = \|ψ(θ)⟩⟨ψ(θ)\|^⊗N,  \|ψ(θ)⟩ = cos(θ/2)\|0⟩ + sin(θ/2)\|1⟩ |

Custom observable: `--obs-file path.npy` loads a `(d, d)` complex array.

If the observable is not in the POVM subspace (i.e. it has no unbiased linear estimator for that POVM), the script prints a warning and skips that N.

---

## CLI Reference

```
python shadows.py --solver {sdp,kron,fw}
                  --N INT                 number of qubits (default 3)
                  [--max-N INT]           sweep N..max-N (kron/fw only)
                  [--povm {xz,xy,yz,sic,pauli6}]   (default xz)
                  [--povm-file PATH]      custom .npy effects, shape (n,d,d)
                  [--obs {sum_local,product_pure}]  (default sum_local)
                  [--obs-file PATH]       custom .npy observable, shape (d,d)
                  [--theta FLOAT]         angle in radians (default 0.0)
                  [--backend {CLARABEL,MOSEK}]  CVXPY backend for sdp/vcan (default CLARABEL)
                  [--n-restarts INT]      L-BFGS-B restarts for V_min in sdp (default 20)
                  [--fw-steps INT]        FW steps per restart (default 300)
                  [--fw-restarts INT]     number of FW restarts (default 3)
                  [--no-vcan]             skip V_can computation (kron/fw)
                  [--vmin]               compute V_min for kron/fw (slow at large N)
                  [--vmin-restarts INT]   L-BFGS-B restarts for V_min in kron/fw (default 5)
                  [--verbose]             per-step output for kron/fw
```

### Examples

```bash
# SDP solver, N=4, XZ POVM, sum of local X operators
python shadows.py --solver sdp --N 4 --povm xz --obs sum_local --theta 0.0

# SDP solver, N=3, SIC POVM, product pure-state observable at θ=π/2
python shadows.py --solver sdp --N 3 --povm sic --obs product_pure --theta 1.5708

# SDP solver with MOSEK backend, custom POVM and observable
python shadows.py --solver sdp --N 3 --povm-file my_povm.npy --obs-file my_obs.npy --backend MOSEK

# Kronecker SDP, sweep N=4..7, XZ POVM, with V_min (slow)
python shadows.py --solver kron --N 4 --max-N 7 --povm xz --obs sum_local --vmin --vmin-restarts 3

# Kronecker SDP, skip V_can for speed
python shadows.py --solver kron --N 8 --povm xz --obs sum_local --no-vcan

# Frank-Wolfe, N=10, 500 steps
python shadows.py --solver fw --N 10 --povm xz --obs sum_local --fw-steps 500

# Frank-Wolfe sweep, verbose per-step output
python shadows.py --solver fw --N 6 --max-N 8 --povm xz --fw-steps 300 --fw-restarts 3 --verbose

# Frank-Wolfe with complex POVM (sdp or fw only, not kron)
python shadows.py --solver fw --N 5 --povm sic --obs sum_local --fw-steps 400
```

---

## The `ENABLE_FW` Switch

Near the top of `shadows.py`:

```python
ENABLE_FW = True   # set to False to disable Frank-Wolfe solver
```

Setting `ENABLE_FW = False` disables the Frank–Wolfe solver. Any attempt to use `--solver fw` will raise `NotImplementedError`. This switch is useful for deployments where the iterative approximation is not desired.

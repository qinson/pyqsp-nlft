# Changelog

All notable changes to `pyqsp-nlft` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-23

### Added
- **Weiss FFT + complex INLFFT & GQSP (`qspnlft.inlfft`)** (PR #3):
  - `nlft_forward_fast`, `inverse_nlft_fast` ($O(d \log^2 d)$ divide-and-conquer with explicit complex conjugation for reversed polynomials).
  - `weiss_complementary` with adaptive FFT grid sizing for outer complementary polynomial construction.
  - `qsp_response_fast`, `qsp_phases_inlfft`, `gqsp_phases_inlfft`, `gqsp_response`, `gqsp_hamiltonian_phases`.
  - Benchmark script `benchmarks/bench_inlfft_vs_prony.py`: `d=176, tau=40` Prony collapses (`6.07e-01`) vs INLFFT `8.68 ms / 1.19e-14`; `d=4096, tau=1500` INLFFT `229.54 ms / 2.49e-13`, GQSP `307.63 ms / 9.33e-13`.
- **General QSVT target library (`qspnlft.targets`)** (PR #4):
  - Built-in targets (`list_targets()`): `hamiltonian`, `inversion` (parameter `epsilon`, scale-invariant Taylor guard at `x=0`), `sign`, `filter`, `gibbs` (overflow-free implementation), `gaussian`.
  - Approximation and norm helpers: `cheb_coefficients`, `cheb_max_norm`, `laurent_coefficients`, `poly_unit_circle_max_norm`.
  - Unified builders: `build_target_cheb` and `build_target_laurent`.
- **Verification upgrades (`qspnlft.verify`)** (PR #4):
  - `verify_qsp_response` (supporting callables, Chebyshev coefficient arrays, and sub-intervals `domain=(x_min, x_max)`) and `verify_gqsp_response`.
- **Documentation & tooling**:
  - 2017–2026 QSP/QSVT/NLFT literature survey in `docs/literature_survey.md` (PR #2).
  - Verified example notebook `notebooks/04_qsvt_inlfft_and_gqsp.ipynb` (PR #4).
  - Automatic environment setup config `.agents/environment.json` (PR #1).
  - Automated GitHub Release build/verification/upload workflow `.github/workflows/release.yml`.

### Changed
- **Generalized `find_phases` (`qspnlft`)** (PR #3, PR #4):
  - Default method switched from `"prony"` to `"inlfft"`.
  - Unified support across `"inlfft"`, `"prony"`, `"bessel_lbfgs"`, and `"gqsp"` for named targets, custom callables, and coefficient arrays.
  - Unified `info['scale']` to divisor semantics across direct factorization methods.
  - Vectorized `check_unitarity` (removed `np.einsum` allocations).
- Updated `README.md`, `docs/api.md`, and `docs/tutorial.md` for QSP/QSVT/GQSP and `v0.3.0`.
- Added workflow-level `concurrency` cancellation and `timeout-minutes: 15` to `.github/workflows/ci.yml`.

### Fixed
- **Complex conjugation mismatch in `nlft_forward` (`qspnlft.nlft`)** (PR #2):
  - Fixed missing conjugation on reversed polynomial updates so `nlft_forward` returns `(a*(z), b(z))` and general complex `gamma` roundtrips at machine precision (previously `8.443e-02`, now `~1e-16` for well-conditioned outer cases); vectorized to $O(n^2)$.
  - Updated `verify_roundtrip` to warn on measured ill-conditioning (`err > 1e-8` or non-finite).
- Odd-parity sign compensation for non-Hamiltonian targets routed through `find_phases(..., method="prony")` (PR #4).
- Fixed `README.md` license label (`Apache-2.0` → `MIT`, matching `LICENSE` and `pyproject.toml`), `docs/api.md` `optimize_phases` return-type description, and `docs/tutorial.md` install/Python/`verify_qsp_phases` examples (PR #4).

## [0.2.1] - 2026-08-16

### Changed
- Release gate remediation: documented `W_t` vs `W_x` gate conventions, declared Prony support boundary `d <= 160` (`UserWarning` above 160), clarified `eps` activation boundary (`d >= 160`), documented `nlft_init(tau, n)` length semantics, and noted deprecated `experiment_A` data.

## [0.2.0] - 2026-08-16

### Added
- Explicit length parameter `n` and `trim=False` default on `nlft_forward` / `inverse_nlft`.
- Diagnostics helpers `_phase_locked` / `_est_roundtrip_error` and `verify_roundtrip(..., return_info=True)`.

## [0.1.0] - 2026-08-16

### Added
- Initial release: SU(2) NLFT (`qspnlft.nlft`), Bessel initialization (`qspnlft.init`), L-BFGS refinement (`qspnlft.optimize`), Prony direct factorization (`qspnlft.prony`), `targets`, `verify`, and `find_phases`.

# Finite Energy and Unbounded Cumulative Reward in Sequential Decision-Making with Paid Observations

## Reproduce the calculations

Unpack the ZIP and open a terminal in the directory containing this file. The reference run used Python 3.12.16 and NumPy 2.3.5. With NumPy installed, use this command for the numerical checks.

```sh
python run.py
```

The command runs all eight experiments and the finite three-task example in a temporary directory. It compares the new results with 12 CSV files and a JSON certificate in `archived/`, then removes the temporary files. A failed check exits with an error. Leave Python assertions enabled.

To keep a copy and generate the five plots, use a new output directory. The first command installs the reference versions of NumPy and Matplotlib in the active Python environment.

```sh
python -m pip install -r requirements.txt
python run.py --output my_run --figures
```

Omit `--figures` to save the tables alone. The runner refuses existing output directories and keeps the reference files unchanged. Font availability can affect plot layout.

## Guide to the results

| Calculation | Method | Files under `archived/` |
|---|---|---|
| Three tasks | Rational cost and gain frontiers, independent checks of 288 absorbing random walks | `three_task/frontiers.csv`, `three_task/certificates.csv` |
| 1 | Exact binomial majority probabilities and simulated counts | `ex1.csv` |
| 2 | Full-record likelihood enumeration and simulation of the two spin updates | `ex2.csv` |
| 3 | Exact score moments and simulation from the single-sweep distribution | `ex3.csv` |
| 4–5 | Analytical sums of costs, expected scores and variances at powers of two | `ex4.csv`, `ex5.csv` |
| 6 | Full-record likelihood enumeration across 12 coupling settings | `ex6.csv` |
| 7 | Rational dynamic programming and independent integer calculations on the full observation tree | `experiment7/results.csv`, `experiment7/certificates.json` |
| 8 | Analytical reset bounds and two timed sampler implementations | `experiment8/theory.csv`, `experiment8/runs.csv`, `experiment8/summary.csv` |

The files for experiments 1–8 preserve the original outputs. The added `stratified_se` field in `ex2.csv` was computed by replaying the same paths with the specified seeds, with every previous field checked against the original run. The three-task CSV files tabulate the finite calculation for this companion. At an expected charge of 4 J, the sequential and fixed rules earn 5.160205 and 4.407566 in expectation. The frontier file covers the plotted budget range through 10 J. Each schedule lists tasks A, B and C in order.

## Reading and checking the numbers

The scripts in `src/` set the task parameters and random seeds. Simulations use NumPy PCG64. In experiment 2, `den` is the reciprocal refresh probability. The `stratified_se` field in `ex2.csv` estimates the standard error of the mean fractional correctness score under four independent fixed-size strata of 50,000 paths each. It equals the square root of the sum of the four within-stratum sample variances divided by 50,000, all divided by four. The original `se` column gives the pooled standard deviation divided by the square root of 200,000, which includes variation between strata. Checkpoints on a given curve share paths. In experiment 3, `slow=1` denotes the declining refresh probability. In experiment 8, `visible` denotes direct sampling. MAP means maximum a posteriori. Signed gain gives +1 for a correct choice and −1 for an error before applying the stake.

The checker compares floating-point fields at relative tolerance 10⁻⁹ and verifies the rational JSON certificate exactly. For the near-zero kernel residual, each run must satisfy the absolute bound of 10⁻¹⁴. CPU and wall times must be positive and finite. Each set of timing summaries is checked against its own raw trials. Elapsed times can differ across runs. The timing columns report seconds per run. They cover sampling and writing the visible record. The joule columns use a theoretical local output-reset calculation at 300 K. The additional 1 fJ per sweep is hypothetical. The benchmark measures no electrical energy.

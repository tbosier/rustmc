# Statistical release checks

This page describes the gate that has to pass before a release: a fixed set of models
whose exact posteriors are known analytically, refitted and compared against them. It
is for contributors and for anyone judging how much the samplers are checked. You do
not need it to use the library.

Run `python -m benchmarks.validate_posteriors --output /tmp/posteriors.json` after
building rustmc. The command returns a nonzero status if a fit or gate fails.

Four fixed datasets have analytic posterior moments: Normal location, correlated
Gaussian regression, Beta–Bernoulli, and Gamma–Poisson. Each runs under three seeds.
The run fails if any of those cases does not produce its three records, or if a case
outside that list is attempted; the report's `case_coverage` block records what ran
against what was required.

Checks require R-hat <= 1.01, bulk and tail ESS >= 400, no divergences, and bounded
errors in posterior means and covariance. Every parameter is checked separately,
against the full range each diagnostic can take rather than only against its threshold.
A missing, non-finite, non-numeric, or out-of-range R-hat or ESS for any single
parameter fails the run on its own and names that parameter in the report; the bounds
are derived from the estimators themselves, so a value outside them did not come from a
fit. Divergence telemetry must be one whole non-negative count per chain, since a sum of
counts can cancel and cannot show a missing chain. Failed values are kept in the report,
written as JSON null where they are not finite. These checks compare with the posterior
for the observed dataset, rather than only with the parameter that generated the data.

A separate experiment draws regression coefficients from the stated prior, simulates
data with NumPy, and refits each dataset. It retains parameter coverage and rank
histograms, every attempted fit, and numerical or convergence failures. Coverage uses
independent replicate counts and a stated conservative finite-sample bound. Rank
histograms are exploratory because the retained MCMC draws are autocorrelated.
A small experiment has limited power; passing is not proof of calibration for every model.

The JSON records source revision, native module hash, versions, command, seeds, and
reference values. CI runs 32 replicates and uploads the report even if a gate fails,
including failures while building a case, failures while simulating a replicate, and
diagnostics that cannot be serialized. No report is written if importing `rustmc`
fails, or if the trailing `git rev-parse` and native-hash calls raise.
The default local run uses 64. Increase the replicate count for a more precise study.

The coverage check passes when each coefficient's 90% interval coverage lies within
`sqrt(ln(4000) / (2n))` of the nominal 0.90, where `n` is the replicate count. At the
32 replicates CI runs, that accepts any coverage from 0.54 to 1.00, so the per-PR run
is a smoke check that catches only gross miscalibration. At the local default of 64
the accepted band is about 0.65 to 1.00, and 256 replicates narrow it to about 0.77 to
1.00. The band reaches 1.00 at every one of these counts, so over-wide intervals are
not caught at all. The report records the tolerance it used as `coverage_tolerance`.

The fixed reference cases above run at `target_accept=0.95`, not the shipped 0.80.
The exactness gate below runs at the shipped defaults. The Rust recovery suite runs at
the shipped `target_accept=0.8`, with its own draws, warmup and tree depths (2000 or
4000 draws, 1000 to 1500 warmup, tree depth 8 to 12), so it does not test the shipped draw and
warmup counts.

## Exactness at the shipped defaults

`rust_core/tests/exactness.rs` fits targets whose moments are known in closed form,
so the only error left is Monte Carlo error. Every fit uses `SamplerConfig::default()`
apart from the seed: NUTS, 4 chains, 500 warmup, 1000 draws, `target_accept=0.8`,
metric `auto`, tree depth 10. A fit passes when it has no divergences, the bulk ESS of
every series whose Monte Carlo standard error (MCSE) is used below is at least 400, and
these standardized errors are all below 4 MCSE:

- each coordinate's mean against its exact mean, with the MCSE the diagnostics report;
- each coordinate's variance: the draws of `(x - exact mean)^2` have expectation exactly
  the exact variance, so their mean is held to the same bound, with an MCSE from those
  squared draws' own effective sample size;
- once per fit, the squared norm of the whitened draw. Each target is
  `w = A x - c ~ Normal(0, I)`, so `|w|^2` has expectation exactly the dimension. A bias
  spread thinly over many directions adds up here while the noise grows only as the
  square root of the dimension.

| Target | Path | Gate seed | Worst mean error | Worst variance error | Squared norm error | Min bulk ESS | Max R-hat |
|---|---|---|---|---|---|---|---|
| 100 independent normals, scales 0.5 to 2 | custom target | 2101 | 2.22 | 2.56 | 1.69 | 4180 | 1.0053 |
| 100 independent normals | graph | 2111 | 3.93 | 2.34 | -0.15 | 4095 | 1.0050 |
| 50-d Gaussian, AR(1) correlation 0.8 | custom target | 2201 | 0.93 | 2.22 | 1.66 | 1742 | 1.0031 |
| 50-d Gaussian, AR(1) correlation 0.95 | custom target | 2201 | 0.92 | 1.18 | -0.33 | 696 | 1.0056 |
| 50-d Gaussian, AR(1) correlation 0.95 | graph | 2211 | 1.74 | 1.97 | 1.57 | 4148 | 1.0030 |
| 10-coefficient regression, known noise | graph | 2301 | 1.00 | 1.21 | 0.60 | 4070 | 1.0024 |

Errors are in MCSE; the mean and variance columns give the largest magnitude over
coordinates. The 0.95 correlated target's correlation matrix has condition number 989
and its covariance 1481 (77 and 116 at correlation 0.8, the case this gate started
with). The custom-target path (`target::sample_target`) gives every parameter a
diagonal metric; the graph path holds one vector parameter, for which `auto` may choose
a dense block. The regression's posterior is computed in closed form and its graph is
written the way a user writes one (`vector_normal_logp` prior, `mat_vec_mul`, Normal
likelihood with a constant scale). All six pass. The independent-normals graph case
passes with little room: its worst mean error is 3.93 against the bound of 4. The gate
does not check R-hat: R-hat is a warning about a fit, not a measure of its exactness.
In 0.14.0 the correlated graph fit's 1.012 was above the 1.01 the release checks use;
it is 1.003 since `auto` chooses a dense metric there.

```text
cargo test --release -p rustmc_core --test exactness -- --nocapture
```

On the 0.95 correlated target the default `auto` metric chooses a dense block on the
graph path. At gate seeds 2211 to 2213, `auto` spent 36.4 to 38.5 leapfrog steps
(warmup included) per unit of the smallest bulk ESS, `diagonal` 454.5 to 840.6 and
`dense` 25.2 to 26.7, with a smallest bulk ESS of 4049 to 4452 for `auto`, 381 to 793
for `diagonal` and 4253 to 4397 for `dense`. In 0.14.0 `auto` stayed diagonal there and
spent 317 to 683. All nine fits but one diagonal fit (bulk ESS 381) pass the gate. The
output is `benchmarks/results/2026-10-19-exactness-metric-choice.log`.

```text
cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    metric_choice_on_the_ill_conditioned_graph_target
```

### How `auto` chooses a dense metric

0.14.0 compared the condition number of a window's sample correlation matrix with a
noise bound computed from the window's effective draws, counted from the average
lag-one autocorrelation. On the 0.95 correlated target that count left fewer effective
draws than dimensions, so the dense estimate was never trusted. Two other counts were
tried and not kept: one for a covariance, `n (1 - rho^2) / (1 + rho^2)`, went dense on a
curved target and lost most of a fit's ESS there, and the least count over coordinates
went dense on simulated noise and stayed diagonal when a single coordinate mixed
slowly. The count itself was the weak point: draws whose coordinates mix at different
speeds have no single effective sample size.

0.15.0 scores both metrics on held-out draws instead. Each half of a window estimates a
diagonal and a dense metric, and each estimate is scored by the condition number it
leaves the other half's sample covariance. The dense metric is used when the geometric
mean of its two scores is lower than the diagonal's: by any amount in the early
windows, whose metric only samples the next window, and by a factor of 2 in the last
window, whose metric the draws are sampled with. The metric installed, though, comes
from the whole window, whose covariance also holds any shift between the halves'
means, so a second check scores the whole-window diagonal and dense metrics, with the
regularization they are installed with, on each half, and the block stays diagonal
unless the dense one still conditions the halves better on average. Two halves
correlated at 0.95 and centered 20 apart pass the first check, while the whole-window
dense metric would leave them a condition number near 4000 against 39 for the
diagonal one; the second check keeps them diagonal. The rule needs no estimate of the
window's effective sample size, which the old rule's noise bound did. Each half must
hold more draws than the vector has elements.

What the rule cannot see is a direction that neither half has explored. When the chain
mixes slowly along a direction off the coordinate axes, both halves understate its
variance alike, and a dense estimate that shares the shortfall scores well. In
simulated warmup windows of stationary AR(1) coordinates, 30 per case, two coordinates
with identity covariance, one mixing at 0.99 and both rotated 45 degrees, went dense in
17 of 30 at a margin of 2 (30 of 30 at 0.999), where the old rule chose dense in none
at 0.99 and 21 at 0.999. In 40 dimensions the same pattern, 20 slow coordinates rotated
in pairs, went dense in none of 30 under the new rule and 30 of 30 under the old. The
curved target below, which NUTS crosses slowly along its curve, is a real target where
this can happen, and its fits moved both ways.

In the other cases, the rule at a margin of 2 chose dense in none of the uncorrelated
windows and in all 30 windows of every 0.95 correlated case, while the old rule chose
dense in none of the 0.95 correlated windows whose coordinates mixed at 0.8. At a
margin of 1, uncorrelated windows whose halves held barely more draws than dimensions
went dense in 3 and 28 of 30, and the two-dimensional window with one coordinate at 0.9
in 12, which is why the last window asks for 2. The table is
`benchmarks/results/2026-10-19-auto-metric-noise.txt`. It tests the rule on stationary
draws, which real warmup draws are not.

```text
python -m benchmarks.auto_metric_noise
```

On NUTS, `benchmarks/auto_metric_targets.py` fits nine targets with ten seeds, 4 chains
and 1000 draws. Median leapfrog steps (warmup included) per unit of the smallest bulk
ESS at 1000 warmup iterations, and the median over seeds of the paired ratio:

| Target | 0.14.0 | 0.15.0 | Paired ratio |
|---|---|---|---|
| isotropic, 50 dimensions | 10.7 | 10.7 | 1.000 |
| isotropic, 100 dimensions | 20.3 | 20.4 | 1.000 |
| correlated regression, 10 coefficients | 10.1 | 10.3 | 1.002 |
| correlated regression, 20 coefficients | 13.7 | 13.9 | 1.017 |
| scaled correlated regression, 6 coefficients | 115.0 | 92.8 | 0.823 |
| logistic regression, 8 coefficients | 10.4 | 10.2 | 0.962 |
| eight schools, noncentered | 34.6 | 34.7 | 1.000 |
| eight schools, centered | 920.0 | 2090.7 | 1.079 |
| banana | 1568.2 | 1044.1 | 0.945 |

At 500 warmup iterations the 20-coefficient regression is the one target that is
clearly dearer, 15.8 against 13.9 (paired ratio 1.103). The centered eight schools
diverged in every fit in all four records and the banana in 5 to 9 of 10, so their
medians move with the seeds in both directions: at 500 warmup the centered eight schools fell from 2183.8
to 917.5 and the banana from 1851.3 to 838.0, while the banana's worst seed rose from
4367.2 to 12368.1. The records are `benchmarks/results/2026-10-15-targets-old-*.json`,
run on 0.14.0's `main` (`d5f3e1f`), and `2026-10-19-targets-new-*.json`; each holds every
fit and the revision of its build.

On the curved two-dimensional target of `benchmarks/curved_metric_choice.py`,
`x ~ Normal(0, 25)` and `y | x ~ Normal(0.5 (x^2 - 25), 1)` written as one vector
parameter, seeds 100 to 139 at 500 warmup, all 40 fits changed. The median smallest
bulk ESS rose from 86.7 to 123.8, fits below 50 fell from 17 to 12, and divergences
from 451 to 348, in 32 fits each time. Single fits moved both ways: seed 108 rose from
10.6 to 419.9, and seed 105 fell from 226.3 to 24.5 with 18 divergences. A dense metric
fitted to a curved target can be worse than none, which a condition-number score cannot
see. The records are `benchmarks/results/2026-10-15-curved-old.json` and
`2026-10-19-curved-new.json`.

Near the rule's edge, whether a fit keeps the dense metric's benefit turns on rounding.
On a 400-row regression with 50 coefficients whose columns are correlated at 0.9, at
500 warmup and 200 draws, `auto` took under half the diagonal metric's leapfrog steps
and at most 1.5 times the dense metric's on 52 of 60 datasets with faer's matrix
products and on 51 of 60 with the fused loops that replaced them for narrow designs.
The misses fell on different datasets, all but one: data seed 28 missed under both. Of
the 8 and 9 misses, 4 and 7 were narrow, at 1.5 to 2 times dense's steps; the others
lost the dense metric and took 4 to 13 times. The test below asks datasets 1 to 10 to
keep the benefit on at least 6 and to hold auto's total steps to 3.5 times dense's.
`benchmarks/auto_dense_panels.py` applies that assertion to 200,000 sets of 10 held-out
datasets from the record: 412 sets failed it under faer and 72 under the loops. It
catches a rule that stops choosing dense or loses it on about half the datasets; a
smaller loss needs the study. The per-dataset numbers are in
`benchmarks/results/2026-10-24-auto-dense-50d.txt`, from the ignored study test
`correlated_coefficients_study` in `rust_core/src/nuts.rs`, and
`default_metric_keeps_the_dense_benefit_for_correlated_coefficients` checks datasets
1 to 10 by count and by total cost.

```text
PYTHONPATH=.pybuild python -m benchmarks.auto_metric_targets --warmup 1000 --metrics auto
PYTHONPATH=.pybuild python -m benchmarks.curved_metric_choice --first-seed 100 --seeds 40
python -m benchmarks.compare_metric_records OLD.json NEW.json
```

### Power controls

The `fault-injection` cargo feature (off by default, compiled out otherwise) adds two
faults to the NUTS kernel. CI runs `rust_core/tests/exactness_power.rs`, which fits
every gate case at its gate seed and the two seeds after it (18 fits) under each fault
and requires a moment check to fail, meaning a finite standardized error of 4 MCSE or
more; failing only the ESS floor or a divergence check does not count.

- Biased multinomial merge: every merge of two subtrees, and every doubling, takes the
  newer subtree's proposal whatever the weights say. Required in at least 15 of the 18
  fits.
- Step size 30% too large without the Metropolis correction: after warmup the kernel
  integrates with 1.3 times the adapted step size and weights every non-divergent leaf
  equally. Required in all 18.

```text
cargo test --release -p rustmc_core --features fault-injection --test exactness_power
```

Both faults were caught in all 18 fits. Over 200 more seeds per case (from 20,000), the
gate caught:

| Case | Biased merge: caught | Per-coordinate checks alone | Overstep: caught | Per-coordinate checks alone |
|---|---|---|---|---|
| 100 independent normals, custom target | 188/200 | 18/200 | 200/200 | 157/200 |
| 100 independent normals, graph | 190/200 | 31/200 | 200/200 | 168/200 |
| 50-d correlation 0.8, custom target | 200/200 | 20/200 | 200/200 | 0/200 |
| 50-d correlation 0.95, custom target | 200/200 | 182/200 | 200/200 | 0/200 |
| 50-d correlation 0.95, graph | 200/200 | 25/200 | 200/200 | 150/200 |
| 10-coefficient regression, graph | 195/200 | 52/200 | 200/200 | 186/200 |

The per-coordinate checks alone missed most biased merges, and almost every overstep
on the correlated custom-target cases: there the too-large step distorts the stiff
whitened directions, which barely move any one coordinate's variance. The squared-norm
check was added for that reason. On the 0.95 correlated graph case, where `auto` now
chooses a dense metric, the per-coordinate checks alone catch 150 of 200 oversteps
against 1 in 0.14.0. With the squared-norm check, the median size of its error was 13.6
to 21.5 MCSE under the overstep (smallest 10.0) and 5.9 to 11.6 MCSE under the biased
merge. The biased merge is a mild fault on Gaussians, and the gate misses it in up to
12 fits in 200. That is why the CI test asks for 15 of 18 rather than all 18: from
these rates, all 18 would turn it red on about 34% of changes that move the draws with
nothing wrong, and 15 of 18 on about 0.04%. A correct sampler fails the gate on about
2% of fits, so it cannot reach 15. The run is recorded in
`benchmarks/results/2026-10-19-exactness-detection.log` (101 s, on a shared machine); 0.14.0's is the
`2026-10-14` log beside it.

```text
RUSTMC_EXACTNESS_SEEDS=200 cargo test --release -p rustmc_core --features fault-injection \
    --test exactness_power -- --ignored --nocapture detection_rate_over_seeds
```

### False-alarm rate

The correct sampler was run on every case for 2000 seeds (10,000 to 11,999). The
nominal rate is what the moment checks would give if every standardized error were an
independent standard normal: two checks per coordinate and the squared norm, each
beyond 4 with probability 6.3e-5. Expected nominal counts per 2000 fits are 25.3 for
100 dimensions, 12.8 for 50 and 2.6 for 10.

| Case | Fits failing the gate | Failing a moment check | Nominal | Failing the ESS floor |
|---|---|---|---|---|
| 100 independent normals, custom target | 53 (2.65%) | 53 (2.65%) | 1.27% | 0 |
| 100 independent normals, graph | 47 (2.35%) | 47 (2.35%) | 1.27% | 0 |
| 50-d correlation 0.8, custom target | 35 (1.75%) | 35 (1.75%) | 0.64% | 0 |
| 50-d correlation 0.95, custom target | 47 (2.35%) | 21 (1.05%) | 0.64% | 26 |
| 50-d correlation 0.95, graph | 15 (0.75%) | 15 (0.75%) | 0.64% | 0 |
| 10-coefficient regression, graph | 1 (0.05%) | 1 (0.05%) | 0.13% | 0 |

No fit diverged. The moment checks fail a correct sampler more often than nominal: 2.1,
1.9 and 2.7 times on the independent normals and the 0.8 correlated target, where the
counts are large enough to tell. The excesses of 1.6 and 1.2 times on the 0.95
correlated target rest on 21 and 15 failures and are not clearly outside chance, and
the regression's single failure is below nominal. Most of the excess is in the variance
checks. Pooled over coordinates and seeds, the mean errors are close to what a correct
MCSE predicts (4.5% to 4.9% beyond 2 MCSE against a nominal 4.55%, standard deviation
0.994 to 1.006), though on the 0.8 correlated target 0.020% were beyond 4 against
0.0063%. The variance errors have nearly the right spread (standard deviation 1.000 to
1.037) but a heavier lower tail: 0.005% to 0.048% beyond 4 MCSE, up to eight times
nominal and above it in every case but the regression. 131 fits failed a variance
check; the log names one as the reason in 130 of them, and each of those 130 was below
the exact value (the 40 mean failures split 20 below, 20 above). The likely reason is that the squared deviations are right-skewed: a
sample whose squared deviations happen to be small also has a small estimated MCSE, so
the self-normalized error reaches far below zero more often than above. The ESS floor
also fails on its own on the 0.95 correlated custom target, whose smallest bulk ESS at
the defaults ranged from 410 to 720 over the ten seeds of the cost record below; on the
graph path, where `auto` now goes dense, it ranged from 3479 to 4937, and the floor
failed no fit there (13 in 0.14.0).

Taking the six cases together, a correct sampler fails at least one of them about 10%
of the time. The gate seeds are fixed, so CI is deterministic, but a change that moves
the draws has about that chance of turning the gate red with nothing wrong. Before
treating a red gate as a bug, run the study on the change and compare it with this
table. The 12,000 fits took 545 s on a 24-thread AMD Ryzen 9 5900X shared with other
work (496 s for 0.14.0's run); the tallies are in
`benchmarks/results/2026-10-19-exactness-false-alarm.json` and the output, with every
failing fit, in the `.log` beside it. 0.14.0's run is the `2026-10-14` pair.

```text
RUSTMC_EXACTNESS_SEEDS=2000 RUSTMC_EXACTNESS_JSON=$PWD/false-alarm.json \
    cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    false_alarm_rate_over_seeds
```

### Cost

`benchmarks/results/2026-10-19-exactness.json` records, for each case over ten seeds,
the leapfrog steps in warmup and draw transitions of all four chains divided by the
smallest bulk ESS. The step-size searches warmup runs are not transitions and are not
counted. Medians, warmup included: 17.6 and 17.3 for the independent normals (custom,
graph), 106 for the 0.8 correlated target, 553 and 38.9 for the 0.95 one (custom,
graph), and 12.3 for the regression. In 0.14.0's record, `2026-10-14-exactness.json`,
the 0.95 graph case took 519 and the regression 13.4; the others are unchanged.

```text
RUSTMC_EXACTNESS_JSON=$PWD/benchmarks/results/2026-10-19-exactness.json \
    cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    exactness_cost_report
```

### Static HMC: an open finding

The same checks on static HMC at its default 15 leapfrog steps are ignored tests,
because HMC fails them. On the independent normals at seed 2102 the worst coordinate's
bulk ESS is 6 and the largest R-hat 1.78: the adapted step size puts 15 steps near a
full period of a standardized coordinate, so a transition returns almost to where it
started. On the 0.8 correlated target at seed 2202 every coordinate's bulk ESS is at
least 627, but the squared norm's is 110, below the floor, and the largest R-hat is
1.016. Whether that second failure is the same resonance has not been shown.

```text
cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture hmc_
```

## Recovery suite at the shipped target acceptance

`rust_core/tests/recovery_suite.rs` ran every case at `target_accept=0.999` from when
the release gate began demanding zero divergences. Rerun at 0.80 with the same seeds,
draws, warmup and assertions, every case passed, so the suite now runs at 0.80:

| Case | Divergences | Max R-hat | Min bulk ESS | Min tail ESS |
|---|---|---|---|---|
| Intercept-only Gaussian | 0 | 1.0007 | 6077 | 5211 |
| Linear regression | 0 | 1.0009 | 7739 | 5559 |
| Logistic regression | 0 | 1.0011 | 3554 | 4013 |
| Poisson GLM | 0 | 1.0009 | 3619 | 4140 |
| AR(1)-style regression | 0 | 1.0020 | 3237 | 3308 |
| Ridge regression | 0 | 1.0007 | 10395 | 5997 |
| Non-centred partial pooling panel | 0 | 1.0056 | 921 | 1626 |
| Non-centred hierarchical Poisson | 0 | 1.0022 | 1303 | 2189 |
| Non-centred eight schools | 0 | 1.0011 | 2242 | 1879 |
| Non-centred funnel | 0 | 1.0002 | 14068 | 10308 |
| Centred eight schools (negative control, must be flagged) | 219 | 1.0178 | 310 | 155 |
| Centred funnel (negative control, must be flagged) | 1666 | 1.0356 | 97 | 29 |

That is one seeded run. With the sampler seed moved by 1 to 20
(`RUSTMC_RECOVERY_SEED_OFFSET`; the simulated data stay the same), 7 of the 20 runs at
0.80 had a failing case. Two positive cases failed, each time on the zero-divergence
requirement with exactly one divergence: non-centred eight schools in 6 of 20 runs and
the non-centred hierarchical Poisson in 2 of 20. Every other positive case passed all
20, and both negative controls were flagged in all 20 (at least 61 divergences each).
At 0.999, 13 of the 20 runs had a failing case, all of them negative controls missing
their signal: centred eight schools in 6 (5 with no divergences at all) and the centred
funnel in 11 (divergences present, R-hat and ESS within the healthy standard); every
positive case passed all 20. Each run's output is in
`benchmarks/results/2026-10-14-recovery-target-accept.log`. The seeded suite took
10.6 s at 0.80 and 61.5 s at 0.999 on one test thread, with 21 runs sharing the machine.
Rerun at 0.80 under 0.15.0's `auto` metric rule, the 21 runs gave the same table and
the same failures, run for run. Only the ridge regression's draws changed, in 14 of the
21 runs, and it passed in all of them; that output is
`benchmarks/results/2026-10-19-recovery-target-accept.log`.

```text
for ta in 0.8 0.999; do for off in $(seq 0 20); do
  RUSTMC_RECOVERY_TARGET_ACCEPT=$ta RUSTMC_RECOVERY_SEED_OFFSET=$off \
    cargo test --release -p rustmc_core --test recovery_suite -- --nocapture --test-threads 1
done; done
```

Rust recovery tests enforce the same convergence thresholds for positive cases.
The Gaussian partial-pooling case uses noncentered effects. Centered funnel and
centered eight-schools cases remain negative controls: poor recovery must produce a
diagnostic signal. None of these checks establishes calibration under misspecification.

## The gradient-based metrics

`metric="fisher_diag"` and `metric="low_rank"` are experimental and opt-in, not the
default. On non-centered hierarchical models `low_rank` diverges more than `auto`,
`diag` and `fisher_diag` (see the recovery results below; the recovery suite was not
run under `dense`, and on the benchmark's eight schools `dense` and `low_rank` each had
divergences in 2 of 6 fits). The regular test run
checks them at the gate seeds (`nuts_with_the_low_rank_metric_passes_every_gate_case`
and `nuts_with_the_fisher_diagonal_metric_passes_the_gate`). The longer studies below
run them against the same exact targets and the same recovery suite, from the commands
at the end of this section. Every new number here comes from a record in
`benchmarks/results/` named `2026-12-08-*`, run on an arm64 Mac with 18 logical CPUs on
the code of commit 309a88b of this change (the `auto` and `diag` recovery runs at
56908fa, whose code for those metrics is the same); the few comparisons with earlier
records name them. Commits f55f97f and 16f0661 then changed the low-rank ridge floor
and added a residual check to its geometric mean, and the commit after 018e295 made the
floor the same in every basis, made the check measure every direction on its own
scale, and computed the Fisher quotient in logs where it is not a normal number. Every
`low_rank` study was rerun on that last code with a line of logging per update. The
results that moved, the ill-conditioned Gaussians, the recovery suite and its settings
study, the scale-gap study and the two varying-intercept cells of the benchmark, come
from that run, the benchmark's timings from a run without the logging. The gate, cost,
false-alarm, power and metric-choice statistics came out identical to 309a88b's, since
the floor never bound in them, and so did the static-HMC study, rerun on the same code
without the logging; their records stand, except that the cost records now hold the
rerun's wall times (see below). 48 seeded `fisher_diag` and `low_rank` graph fits
hashed the same on 018e295 and on the last commit (`2026-12-08-fingerprint.log`), but the
`fisher_diag` studies were not rerun.

At the gate seeds, `low_rank` passes all six cases. The regular `fisher_diag` test
leaves out the 0.95 correlated target, where its smallest bulk ESS sits at the floor of
400: over 200 seeds it fell under the floor in 59 fits on the custom target path and
55 on the graph path, where 2 more failed a variance check. At the gate seeds it
reached 402 and 447, so the ignored test
`nuts_with_the_fisher_diagonal_metric_on_the_rho_095_gaussian` passes there, which
says nothing about the rate. An `--include-ignored` run of `exactness` reports one
failure under each metric, static HMC on the 0.8 correlated target (see below). Tests
that set a metric of their own, such as those two, keep it whatever
`RUSTMC_EXACTNESS_METRIC` says.

Leapfrog steps per unit of the smallest bulk ESS, warmup included, median over ten
seeds. The default column is the same build at the same seeds
(`2026-12-08-exactness-cost-auto.json`), and the last column is the default's cost
over `low_rank`'s, seed by seed.

| Case | Path | `low_rank` | `fisher_diag` | `auto` (default) | Default over `low_rank` |
|---|---|---|---|---|---|
| 100 independent normals | custom target | 9.5 | 9.5 | 16.6 | 1.3 to 2.3 |
| 100 independent normals | graph | 9.0 | 9.3 | 18.2 | 1.8 to 2.5 |
| 50-d correlation 0.8 | custom target | 8.1 | 117.5 | 103.6 | 10.6 to 14.4 |
| 50-d correlation 0.95 | custom target | 8.4 | 566.5 | 549.3 | 52.0 to 85.2 |
| 50-d correlation 0.95 | graph | 7.9 | 600.0 | 38.7 | 3.6 to 6.2 |
| 10-coefficient regression | graph | 7.5 | 7.7 | 12.5 | 1.4 to 2.0 |

Fewer steps do not always mean less time. Each `low_rank` step also applies the
correction, and each update of it decomposes matrices; on the 100 independent normals
there is nothing for it to correct. The `auto` and `low_rank` cost reports were rerun
back to back on the code of the last commit, without logging, and `fit_wall_seconds` in
the two records pairs them seed by seed; every other statistic matched the 309a88b run.
On the graph path a `low_rank` fit of the independent normals took 2.58 to 3.47 times
the default's wall time, or 1.85 to 2.46 times per unit of smallest bulk ESS, on every
one of the ten seeds; on the custom target path 1.45 to 2.26 times, or 1.01 to 1.88 per
unit of ESS. On the correlated targets and the regression it took 0.57 to 1.25 times
the wall time and 0.03 to 0.87 times per unit of ESS, less in every fit. At 309a88b the
same comparison gave 2.01 to 2.75 and 1.44 to 1.91 on the graph path. Each update now
also runs the residual check, with an eigendecomposition of its own, but these are
single timings of each fit and times move between runs, so the two runs cannot say how
much of the difference that is.

These default medians differ from the 2026-10-19 record in the cost section above (16.6
against 17.6, 18.2 against 17.3, and so on). That record predates later changes on main.
Under the existing metrics this change draws byte-identically to its base, 6aa0da3: 72
seeded graph-model fits under `auto`, `diag` and `dense`, NUTS and HMC, at four warmup
and step-size settings, gave the same hash of every draw and of every entry of the
fit's transition summary (totals, mean acceptance, largest energy error; the
per-transition records are not hashed) at 6aa0da3, at 309a88b, at f55f97f, at
16f0661 and at the last commit (`2026-12-08-fingerprint.log`, which holds the script). The
`auto` cost report and the benchmark below also reproduce every `auto`, `diag` and
`dense` statistic of their runs on earlier commits of this change. So the difference
most likely predates this change; the cause is not shown here. The default's
custom-path fit of the independent normals at seed 2101 fails the gate here, with a
variance error of 4.01 MCSE. That is the fit behind
`nuts_matches_the_exact_moments_of_a_hundred_independent_normals`, which fails on this
build and machine.

On the 0.95 graph case at seeds 2211 to 2213 (`2026-12-08-metric-choice.log`),
`low_rank` took 7.7 to 8.5 steps per unit of smallest bulk ESS (smallest bulk ESS 7942
to 8285), against 36.5 to 40.5 for `auto`, 24.4 to 26.9 for `dense`, 469 to 630 for
`diagonal` and 549 to 593 for `fisher_diag`, whose three fits cleared the ESS floor by
18 to 47.

Over 200 seeds per case, `low_rank` failed the gate in 0 to 5 fits (0% to 2.5%), all on
a moment check, and the standard deviation of its standardized errors was 0.91 to 1.05.
The default failed in 0.05% to 2.65% of 2000 seeds per case in the October record above,
from another revision on another machine; 200 seeds are too few to tell rates this small
apart in any case. `fisher_diag` failed in 2 to 4 fits of 200 on four cases and in 59
and 57 on the 0.95 correlated target (29.5% and 28.5%). Of those, 59 and 55 were on the
ESS floor (29.5% and 27.5%, 114 of 400 together) and the other two on a variance
check. Under both metrics, each injected fault in `exactness_power` was caught in 50
of 50 fits on every case and in all 18 faulted fits of the gate check (three seeds from
each case's gate seed). The power suite's own control,
`the_gate_passes_with_the_hooks_compiled_in_and_no_fault_selected`, passed under both
metrics; under `fisher_diag` that depends on the 0.95 case clearing the floor at its
seeds, which it fails at the rate above.

Static HMC failed its 0.8 correlated case at the gate seed under both metrics: under
`low_rank` with a smallest bulk ESS of 145 and a mean off by 4.68 MCSE, under
`fisher_diag` with a squared-norm bulk ESS of 58 and a mean off by 6.60 MCSE. Its
independent-normals case passed under both. Over seeds 2202 to 2221 the 0.8 case
passed the gate in 2 of 20 fits under `diag`, 4 under `fisher_diag` and 7 under
`low_rank` (`static_hmc_over_seeds_on_the_rho_08_gaussian`,
`2026-12-08-static-hmc.log`). That is the open HMC finding above, under every metric
tried, and one seed's pass or fail says little about a metric.

On a Gaussian with independent coordinates the Fisher diagonal is already exact, so
`low_rank` should add no correction, whatever the window, as long as no Fisher variance
is at its clamp. Earlier versions did: a textbook geometric mean gave eigenvalues of
0.19 and 63 for standard normals started 5 and 100 out; without a ridge floor, rounding
gave corrections of 12.6 for four coordinates started at 1e8 and 0.079 for ten of
standard deviation 1.1e-9; and with the floor of f55f97f, set on each diagonal entry, a
window that spread one coordinate 1e10 times as far as another gave 1152 for two unit
normals. (Below a standard deviation of 1e-10 the clamp at 1e-20 makes the diagonal
wrong, and a correction is then right: a single normal of standard deviation 1e-12,
seed 7 and warmup 500, ends with a dense metric of variance 1.005e-24.) The floor is now
one multiple of the identity, 1e-10 of the larger Frobenius norm of the window's two
products. Both the identity and the norm are the same in every orthonormal basis, so
the coordinate and Gram routes agree and, in exact arithmetic, the number of corrected
directions stays within `2n - 2` for a window of `n` draws. At 16f0661 the floor was
1e-10 of the largest diagonal entry, which depends on the basis; in a window the last
review built, the two routes then kept different directions
(`both_routes_floor_the_ridge_alike` in `gradient_metric.rs`). A floor on each entry is
not a multiple of the identity at all: in a NumPy model of 200 random windows of 3 draws
in 8 dimensions, separate floors on the two products put a fifth direction past the
cutoff in 131 (`2026-12-08-low-rank-floor-rank.log`). Each update also checks that the
geometric mean `S` solves `S C_g S = C_x`: in the eigenbasis of `C_x`, with each entry of
the residual divided by the square roots of the two eigenvalues, the Frobenius norm must
be at most 1e-3 once rounding is allowed for. Up to that rounding, this bounds the
relative error of every eigenvalue of `S`. The check at 16f0661 compared entries
against the diagonal of `C_x`, which missed a 1000-fold error along a direction that
is not an axis (now a unit test).
No update failed the current check in the studies rerun for this: of 258,098 updates,
none gave up before it, and the largest norm was 1.5e-6
(`2026-12-08-low-rank-mean-residuals.log`). The Python tests check those six fits.
`2026-12-08-low-rank-identity-sweep.log` runs 243 more, in 4, 10 and 30 dimensions,
with unequal standard deviations within a factor of e^2 of 1e-9, 1.1 or 1e6, from
default starts and from 1e3 and 1e8 standard deviations out, after 24, 50 and 100
warmup iterations, and 243 in 2, 4 and 10 dimensions with only one coordinate started
1e3, 1e6 or 1e10 standard deviations out. None ended warmup with a correction; with the
floor of f55f97f, 4 of the second 243 did. The sweeps read only the final metric, so a
correction that one update installed and a later one dropped would not be counted.

Two 100-dimensional Gaussians compare the metrics where a diagonal one cannot whiten
the target (`metric_cost_on_ill_conditioned_gaussians`, five seeds each,
`2026-12-08-metric-ill-conditioned.log`). One is spiked: four eigenvalues of 1e4 along
random directions and the rest 1. The other has eigenvalues spread log-uniformly from
1e-2 to 1e2 in a random rotation. Both have condition number 1e4 before coordinate
scales from 0.1 to 10 are applied on top, which can raise it by up to another factor
of 1e4. Each column is a whole warmup strategy, so the comparison is between
strategies, not of the low-rank correction alone. The numbers are the smallest bulk
ESS per leapfrog step of warmup and draws (the initial point and the step-size
searches also take gradients and are not counted), median and range, and the fits
passing the gate out of five.

| Target | Path | `diag` and `auto` | `dense` | `fisher_diag` | `low_rank` |
|---|---|---|---|---|---|
| Spiked | custom target | 0.00005 [0.00002, 0.00008], 0 of 5 | same as `diag` | 0.00005 [0.00004, 0.00010], 0 of 5 | 0.065 [0.062, 0.078], 5 of 5 |
| Spiked | graph | 0.00004 [0.00002, 0.00007], 0 of 5 | 0.0085 [0.0068, 0.0089], 5 of 5 | 0.00006 [0.00005, 0.00006], 0 of 5 | 0.068 [0.064, 0.071], 5 of 5 |
| Log spectrum | custom target | 0.00117 [0.00105, 0.00121], 5 of 5 | same as `diag` | 0.00183 [0.00151, 0.00184], 4 of 5 | 0.024 [0.023, 0.026], 5 of 5 |
| Log spectrum | graph | 0.00121 [0.00118, 0.00140], 5 of 5 | 0.0050 [0.0044, 0.0054], 5 of 5 | 0.00186 [0.00174, 0.00194], 5 of 5 | 0.023 [0.023, 0.026], 5 of 5 |

On the custom target path every parameter is a scalar, so `auto` and `dense` give a
diagonal metric there. On the graph path the target is one vector of 100 elements, and
`auto` stays diagonal because the default warmup's last window has 200 draws, whose
halves are not longer than the vector. `auto` matched `diag` fit for fit on both paths.
The `fisher_diag` fit that failed on the log spectrum missed on a variance error of
4.22 MCSE with smallest bulk ESS above 2700, the kind of failure the false-alarm rates
above allow. On the spiked target the three diagonal metrics reach a smallest bulk ESS
of only 6 to 57 per fit, so the size of `low_rank`'s advantage there, 910 to 3500 times
seed by seed, is not precise. On the log spectrum, seed by seed, `low_rank` drew 17.6
to 22.6 times the effective draws per leapfrog step of `diag`, and `fisher_diag` 1.3 to
1.8 times.

The recovery suite is where `low_rank` falls short (`2026-12-08-recovery-metrics.log`).
With the seeds moved by 0 to 7 (`RUSTMC_RECOVERY_SEED_OFFSET`), it left divergences in
all 8 runs of the non-centered partial-pooling panel (10 to 147 each), in all 8 of the
non-centered hierarchical Poisson (1 to 6) and in 3 of 8 of non-centered eight schools
(1 to 3), against two runs under `diag` and `auto` (3 on the panel, 1 on eight schools)
and five runs with 1 or 2 under `fisher_diag`. Over all twelve cases and eight offsets,
20 of 96 `low_rank` test runs failed, against 3 under `auto`, 3 under `diag` and 6 under
`fisher_diag`. One of `low_rank`'s failures is the centered eight-schools control
meeting the health standard on R-hat and ESS despite its divergences, which happened
once under each other metric too. These counts are worse than at 12e2100 (14 of 96, with
the Poisson model diverging in 4 of 8 runs) and about the same as at f55f97f (20 of 96)
and 16f0661 (19 of 96). In the full suite 3,992 of 22,697 updates (17.6%) took the
accurate, polar route to the
geometric mean. Rerunning the suite's four non-centered tests (the three models above and
the non-centered funnel, with the route counts pooled over all four) at 16f0661 with
`INNER_CONDITION` raised to
infinity, so that only an inner matrix whose computed smallest eigenvalue is at or below
zero still takes that route (`2026-12-08-recovery-low-rank-textbook-mean.log`, which
counts the routes), put 8,356 of 8,403 updates on the textbook form and left
divergences in all 8 panel runs (12 to 455), all 8 Poisson runs (1 to 3) and 1 of 8
eight-schools runs. So the divergences occur when the accurate form is all but unused;
eight runs a model cannot say whether it changes how many there are. Raising the eigenvalue cutoff from nutpie's 2 to 100
(`LowRankSettings::eigenvalue_cutoff`, Rust only) left none of the 16 fits of the two
non-centered models with divergences but 1 failing the suite's health check (a panel
fit with R-hat 1.012, smallest bulk ESS 396 and tail ESS 216, against limits of 1.01 and
400), a cutoff of 10
left 11 of 16 with divergences, and a rank cap of 1 left 14 of 16
(`2026-12-08-recovery-low-rank-settings.log`). The records do not show which directions
the divergences come from, since a different cutoff also changes every later draw. We
have not checked whether nutpie diverges on these models. Read this before choosing
`low_rank` for a hierarchical model.

`benchmarks/metric_comparison.py` fits the head-to-head study's hierarchical models
under each metric with six seeds, 4 chains, 1000 warmup and 1000 draws, one thread
(`2026-12-08-metric-comparison.md`). Fit `k` uses seed `data_seed + k` for every metric,
and on the varying intercept also dataset `k`; eight schools has one dataset. "Fit s" is
the whole `sample()` call, binding the data included. Values are the median and range
over the six fits. The gate is this benchmark's own: R-hat at most 1.01, no divergence
and a smallest bulk ESS of at least 400.

| Model | Metric | Min bulk ESS | Steps per min ESS | Fit s | Divergences, all fits | Fits passing |
|---|---|---|---|---|---|---|
| Varying intercept, 500 rows, 20 groups | `auto` | 1270 [1028, 1472] | 166 | 0.106 | 0 | 6 of 6 |
| | `diag` | 478 [419, 892] | 299 | 0.046 | 0 | 6 of 6 |
| | `dense` | 1333 [1253, 1417] | 167 | 0.110 | 0 | 6 of 6 |
| | `fisher_diag` | 379 [228, 780] | 190 | 0.026 | 0 | 1 of 6 |
| | `low_rank` | 1213 [1100, 1440] | 52.2 | 0.058 | 0 | 6 of 6 |
| Varying intercept, 5000 rows, 100 groups | `auto` | 199 [58, 260] | 918 | 0.190 | 0 | 0 of 6 |
| | `diag` | 186 [58, 260] | 979 | 0.172 | 0 | 0 of 6 |
| | `dense` | 1506 [1254, 1615] | 234 | 1.66 | 0 | 6 of 6 |
| | `fisher_diag` | 206 [181, 234] | 412 | 0.088 | 0 | 0 of 6 |
| | `low_rank` | 1153 [883, 1285] | 63.7 | 0.784 | 0 | 6 of 6 |
| Eight schools | `auto` | 2253 [1950, 2642] | 34.9 | 0.023 | 3 | 3 of 6 |
| | `diag` | 2208 [1709, 2685] | 34.0 | 0.021 | 0 | 6 of 6 |
| | `dense` | 2494 [2370, 2557] | 32.5 | 0.024 | 2 | 4 of 6 |
| | `fisher_diag` | 2155 [1806, 2509] | 25.8 | 0.016 | 4 | 3 of 6 |
| | `low_rank` | 2123 [1610, 2493] | 29.1 | 0.025 | 2 | 4 of 6 |

On the 100-group model the fits that pass are those under `low_rank` and `dense`. Fit
by fit, a `low_rank` fit took 3.8 to 4.8 times as long as the `diag` fit on the same
data and 0.44 to 0.51 times as long as the `dense` one. Its wall time per unit of
smallest ESS, 0.59 to 0.89 ms, was below `diag`'s in 5 of 6 pairs (by 9% to 82%),
above it in one (by 24%), and below every `dense` fit's 0.96 to 1.4 ms. At 16f0661
the same pairs gave 3.2 to 4.7 times `diag`; the current residual check adds an
eigendecomposition to each update, and times also move from run to run, so these runs
cannot say how much of that is the check. On eight schools `low_rank` had one
divergence in each of 2 of 6 fits and `fisher_diag` 1 or 2 in 3 of 6, against none for
`diag`, one each in 3 fits for `auto` and one each in 2 for `dense`; a `low_rank` fit
there took 1.14 to 1.22 times as long as the `diag` one, against 0.95 to 1.16 in the
16f0661 run, 1.09 to 1.19 in the f55f97f run and 1.42 to 1.73 in the 309a88b run, with
the same statistics each time, so timing ratios this close to 1 do not hold from run to
run. `fisher_diag` passed 1 of its 12 varying-intercept fits, missing the others on
R-hat or the ESS floor. Six datasets and seeds per cell move the medians, and no
ordering is claimed between metrics whose ranges overlap. Earlier runs of the same
script on this change had `low_rank` diverging in 3 and then 5 of the 6 eight-schools
fits. This run started once the machine's 1-minute load average had fallen below 3
(its 5- and 15-minute averages were still 15 and 16); times differ between runs by more
than some of the differences here, so compare them within this table only.

Neither metric adapts to every difference in scale. With two normals, one of standard
deviation 1 and one far smaller, the four chains of the unit-scale parameter stop
mixing with each other, with no divergence to warn of it (`2026-12-08-scale-gap.log`:
four chains starting it at -1, -0.5, 0.5 and 1, 500 warmup, seed 7). Under `diag` and
`auto` it mixed poorly at a small standard deviation of 1e-4 (bulk ESS 281, R-hat
1.03) and not at all at 1e-8 (bulk ESS 4, R-hat 4.35), where the adapted step size was
about 2e-6 and each chain's draws stayed within 0.001 of its start. `fisher_diag` mixed
it at 1e-12 (bulk ESS 478) and not at 1e-16, where the chains moved up to 0.035 from
their starts, and `low_rank` mixed it at 1e-12 (bulk ESS 4001), poorly at 1e-16
(bulk ESS 66, R-hat 1.02) and not at 1e-20 (bulk ESS 4, R-hat 3.35, each chain within
0.002 of its start). At f55f97f, whose ridge floor was set on each diagonal entry,
`low_rank` still mixed it at 1e-16 (bulk ESS 495, R-hat 1.01), and at 16f0661, whose
floor was relative to the largest diagonal entry, it got a bulk ESS of 19 (R-hat 1.19).
The per-entry floor is gone because it broke the rank bound and the agreement of the
two routes (see above), and this is what that cost, in one seed. The cause is the
smallest variance each adapted metric can hold, not the step size as such. `diag`'s
regularization keeps its variances above about 2e-5, the Fisher variance is clamped at
1e-20, and `low_rank`'s correction can take that down by at most another 1e-10, and less
where its ridge floor binds; below that the step size must shrink to the small
parameter's scale, and the recorded step sizes match (about 1e-6 under `fisher_diag` at
1e-16, 1.4e-10 at 1e-20, 4e-4 under `low_rank` at 1e-16 and 4e-8 at 1e-20). With the
exact inverse metric, diag(1e-40, 1), frozen and a step size of 1, the same fixture at
1e-20 mixed (bulk ESS 3886, R-hat 1.002, no divergence; `2026-12-08-scale-gap.log`).
That is one seed and one warmup length, so the exact thresholds are not general; check
R-hat and the ESS of every parameter, not only the divergence count, when scales differ
this much.

```text
RUSTMC_EXACTNESS_METRIC=low_rank cargo test --release -p rustmc_core --test exactness \
    -- --include-ignored --nocapture --test-threads 1 \
    --skip false_alarm_rate_over_seeds --skip exactness_cost_report \
    --skip metric_cost_on_ill_conditioned_gaussians \
    --skip metric_choice_on_the_ill_conditioned_graph_target \
    --skip static_hmc_over_seeds_on_the_rho_08_gaussian
RUSTMC_EXACTNESS_METRIC=low_rank RUSTMC_EXACTNESS_JSON=$PWD/cost.json \
    cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    exactness_cost_report
RUSTMC_EXACTNESS_METRIC=low_rank RUSTMC_EXACTNESS_JSON=$PWD/false-alarm.json \
    cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    false_alarm_rate_over_seeds
RUSTMC_EXACTNESS_METRIC=low_rank cargo test --release -p rustmc_core \
    --features fault-injection --test exactness_power -- --include-ignored --nocapture
cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    metric_cost_on_ill_conditioned_gaussians
cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    metric_choice_on_the_ill_conditioned_graph_target
cargo test --release -p rustmc_core --test exactness -- --ignored --nocapture \
    static_hmc_over_seeds_on_the_rho_08_gaussian
for off in $(seq 0 7); do
  RUSTMC_RECOVERY_METRIC=low_rank RUSTMC_RECOVERY_SEED_OFFSET=$off \
    cargo test --release -p rustmc_core --test recovery_suite -- --nocapture --test-threads 1
done
# The settings study, on the two non-centered cases only:
for s in RUSTMC_RECOVERY_LOW_RANK_CUTOFF=10 RUSTMC_RECOVERY_LOW_RANK_CUTOFF=100 \
    RUSTMC_RECOVERY_LOW_RANK_MAX_RANK=1; do
  for off in $(seq 0 7); do
    env $s RUSTMC_RECOVERY_METRIC=low_rank RUSTMC_RECOVERY_SEED_OFFSET=$off \
      cargo test --release -p rustmc_core --test recovery_suite -- --nocapture \
      --test-threads 1 noncentered_partial noncentered_hierarchical
  done
done
PYTHONPATH=.pybuild python -m benchmarks.metric_comparison --seeds 6 \
    --output benchmarks/results/2026-12-08-metric-comparison.json
```

The scale study's, the identity sweeps', the floor comparison's and the fingerprint's
scripts are in the headers of their records. The textbook-mean ablation's source change
is in the header of `2026-12-08-recovery-low-rank-textbook-mean.log`, with the logging
patch it used; the residual record's patch, for the current check, is in the header of
`2026-12-08-low-rank-mean-residuals.log`.

## Exact posteriors for three Gibbs samplers

The local level, the seasonal local level and the Gaussian hierarchical mean are each
checked against moments of their exact joint posterior, by a unit test in each
sampler's module using `rust_core/src/exact_reference.rs`. Given its variances, each
model is a sum of independent normal terms, so the observations' covariance is written
from the model's definition, without the filter, FFBS or Gibbs conditionals the
samplers use. A trapezoid rule over a grid of log variances, weighted by the
inverse-gamma priors, gives the moments of the variances and, by Gaussian
conditioning, of the latent means: the terminal level or state, and the hierarchy's
population, group and program means.

Two checks guard each grid, and a test fails if either does. Along each variance's
axis in turn, the integral on every other point must agree with the full grid to 1e-4
of the quantities' standard deviations, so an axis too coarse for its posterior fails.
The integral on a grid at least two units wider at each end must agree to 1e-6, so an
axis that cuts off a tail fails. Agreement is evidence that the grid has converged,
not a bound on its error. Separate unit tests check the integration against a
conjugate variance's closed form and the conditioning against a normal update, both to
1e-9 or better, and check that a grid too coarse or too narrow is refused.

Each test fits 4 chains of 25,000 draws on a short series or ragged collection with
missing values. It compares each quantity's mean and variance, the covariance of every
pair, and each variance times each latent's squared deviation, where a hierarchy's
dependence between a spread and the means it governs shows: 11, 47 and 152 comparisons
in the three tests. Each estimate must lie within a tolerance, below, in Monte Carlo
standard errors of its exact value and rest on a bulk ESS of at least 400, as in the
NUTS gate, so draws that never move or chains stuck apart fail. A mean's MCSE uses the exact standard
deviation, so an outlier cannot widen its own tolerance. The second-moment checks have
no exact fourth moments to use, estimate theirs from the draws, and a few symmetric
outliers could still hide in them. Matching these moments is necessary for the right
posterior, not sufficient: higher moments are not compared.

Each test has two controls that must fail for the reason they exist. The variances'
draws, compared with the prior's mean and variance, must miss them, so a sampler that
ignored the data fails. The same draws with each quantity rotated by a different
number of iterations, which keeps every marginal's values and takes the quantities'
draws from different iterations, must miss a dependence check. The hierarchy gives
each variance its own prior, a nonzero population prior mean and unequal, interleaved
groups, and the seasonal test uses nonzero initial effects placed as documented, one
cycle in forecast order. The initial states' independence and variances are taken from
the constructor rather than checked.

`scripts/plant_gibbs_bugs.py` plants 16 bugs of those kinds and in the conjugate
updates' counts and sums, and counts one as caught only when its test ran and missed a
moment, not when it failed only on the ESS floor or a control. Every one is caught; the
narrowest, reading the initial seasonal effects in reverse, misses by 5.9 MCSE.

Each comparison's tolerance is the normal quantile that would hold the chance of any
of a test's comparisons missing to 0.1% if their standardized errors were normal, and
never below 4 MCSE: 4.00, 4.25 and 4.51 in the three tests. Estimated MCMC errors are
only roughly normal, so 0.1% is a target. At a flat 4 MCSE the hierarchy failed 4 of
100 seeds of the correct sampler, each by a single comparison at 4.1 to 4.3, which is
how the rule was chosen. `scripts/plant_gibbs_bugs.py --seeds 100 101` reruns each test
on seed offsets 101 to 200, which were not used to choose it: 1 of the 300 runs failed,
the seasonal test at offset 161 (sampler seed 168), by one comparison at 4.42 MCSE.
One failure in 300 neither confirms nor rules out the target. The committed tests use
fixed seeds, so a chance failure can only appear when a change moves the samplers'
draws.

These are small fixed datasets. They check that each sampler targets the right
posterior, not how fast it mixes on long series. The hierarchy's test integrates about
2.1 million grid points; the three tests together took 16 seconds in a release build on
a 12-core Ryzen 9 5900X. CI runs them on Linux only.

## Known limitation: forecasting samplers' mixing

None of these gates covers the forecasting samplers' mixing. Several Gibbs/FFBS
samplers mix their state variances slowly, including the local linear trend fitted
with `exog`; the plain local linear trend integrates its states out and does not.
`benchmarks/state_variance_mixing.py` measures them, and the reference's
[slow state-variance mixing](reference.md#slow-state-variance-mixing) section lists
which fits carry a `known_limitation` record.

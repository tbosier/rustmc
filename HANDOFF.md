# Where things stand, December 31, 2026

A note for picking this work up on another computer. It lives on its own branch and is not
meant for `main`. Delete the branch when the work is done.

## Start here

```bash
git clone https://github.com/tbosier/rustmc && cd rustmc    # or: git fetch origin
git fetch origin && git show origin/handoff/2026-12-31:HANDOFF.md
gh pr list && gh issue list
```

Then tell the agent: *"Read HANDOFF.md on the branch handoff/2026-12-31 and AGENTS.md, and
carry on from the list of next steps."*

## The request

1. Say honestly whether the repository looks bad, and improve it.
2. Strengthen CI.
3. Fix the documentation site.
4. From now on, an agent that finds a bug opens an issue before it fixes it.
5. After all that, look through the code again and open five issues. Substantial ones, no
   small bugs.

Version 0.17.0 is out on PyPI and crates.io. Nothing here has been released since.

## Done and on `main`

- **#107** CI runs its jobs side by side. A pull request takes about 19 minutes, down from 39.
- **#109** serde_json, crossbeam-epoch and rand past their security advisories. pyo3 is left,
  in #108.
- **#106** `AGENTS.md` with the rule to open an issue first, issue forms, a pull request
  template and `SECURITY.md`. Open the "new issue" page once and look at the forms: nobody has
  seen them on GitHub yet.

## Open pull requests

| PR | What | Left to do |
|---|---|---|
| #110 | Rust tests on ARM Linux, macOS and Windows, `cargo deny`, a check that every wheel arrived, a weekly run (fixes #104) | One test fails on Windows, see below. Bring it up to date with `main`. After the merge, start the "Weekly" workflow by hand once. |

**The Windows failure in #110** is `centered_eight_schools_reports_bad_geometry` in
`rust_core/tests/recovery_suite.rs`. It wants the diagnostics to call one fit unhealthy, with
one seed. On Windows every parameter of that fit met the standard (R-hat 1.01, ESS 400), so the
test fails. The divergences it also asks for were there. I read this as a test that
passed on Linux by luck, not as a fault in the sampler. Check a share over several seeds
instead. The macOS job was canceled before it started, so those tests still have not run.

A Mac job that shows as failed or canceled after 15 minutes without a runner is not a test
failure. Run `gh run rerun RUN_ID --failed`.

**#112 to #117** come from Dependabot, which #107 turned on. Nobody has read them yet. Take
care with rand and rand_distr (#113, #114): a new version can change every seeded draw, and
with it the example pages and the tests that expect fixed numbers.

## Branches without a pull request

**`docs/site-design`** (part of #105). The new look of the site, a new front page, figures
drawn from real fits, and an example on real retail sales. It builds in strict mode, and
`scripts/build_example_docs.py --check` and `scripts/build_docs_figures.py --check` pass on
Linux. Left to do:

- An independent review, then a pull request.
- Run `scripts/build_docs_figures.py --check` in CI, next to the check of the example pages.
- Look at the pages that were not checked by eye: the long guides, and the reference in both
  color modes.
- Material for MkDocs says it reaches its end of life on May 5, 2027. The branch pins 9.8.3.

**`docs/reference-split`** (part of #105). The API reference as topic pages, with the missing
classes added, old links redirected, and `scripts/check_reference.py`.
It is work in progress: all 101 public names have an entry, 358 signatures match 0.17.0, all 36 old anchors land in
the right place, and the strict build passes. Left to do:

- The reviewer's log calls two sentences in `docs/reference/forecasting-workflow.md` wrong.
  Check them, then fix them. `ForecastSession` does
  work with the hierarchical mean when the series have equal lengths, and
  `BacktestResult.summary()` averages over observed outcomes, not over folds.
- In `building-models.md`, check the sentence on prior draws "reweighted by any `potential()`".
- The checker has three gaps: it counts an entry inside an HTML comment, it does not notice a
  positional-only `/`, and it accepts a link in the index with a wrong anchor.
- The independent review was stopped before it reported. Run it again in full.
- Add `python scripts/check_reference.py` to CI after the package is installed, and to the list
  in `CONTRIBUTING.md`.

Both branches change `mkdocs.yml` and `scripts/build_example_docs.py`, so the second one to
merge will need small conflicts resolved. The site goes live only with a release tag, or by
running the "Docs" workflow on one.

**Do not regenerate the example pages on a Mac.** Seeded draws differ between processors in
the last digits, and CI compares the pages with output from Linux x86-64.

## The five issues, not opened yet

I reproduced each of these on 0.17.0. The scripts are in `handoff/checks`.

1. **Expected amounts and costs can be meaningless while every check passes.**
   The hurdle model with 52 weeks of zeros and the priors of its guide reports an expected
   amount of 2.6 to 2.9 over six seeds. Integrating the model gives 4,283. At 12 and 26 weeks
   the two agree (8.87 and 4.83). Almost all of the expectation comes from variances that
   4,000 draws never reach. The reserve example is worse: it takes the exponential of a
   forecast with inverse-gamma variances, so its expected cost is infinite, and
   `docs/decisions.md` prints it as about 2.01. `docs/sparse-amounts.md` states the reason
   itself. Quantiles and the recommended reserve are fine. (`hurdle_expected_amount.py`)
2. **The count model does not learn how fast its level changes.** `process_sd` is fixed at 0.1
   by default, whatever the data say and whether they are daily or monthly. Two years of
   steady daily counts around 100 give a forecast for the next year with a mean of 116,000 and
   a 90% range of 10,000 to 395,000. The truth is 36,500, and no check fails. With 0.02 the
   mean is 40,100. `ROADMAP.md` lists learned scales as later work. (`count_growth.py`)
3. **Nothing checks forecast ranges against real data.** The gates simulate from the model
   they fit, and the coverage gate in CI accepts anything from 54% to 100% for a 90% interval
   (`docs/statistical-validation.md`). On real retail sales at ten dates, the 90% range held
   79% of months. `backtest` also scores a fold whose fit did not converge like any other: it
   stores the diagnostics and never looks at them (`python/rustmc/evaluation.py`).
4. **Long seasons are too slow for many series.** One series of 156 weeks, four chains, 500
   warmup and 1,000 draws: 10 CPU seconds with a season of 12, and 123 with 52. That is 34 CPU
   hours for 1,000 series. A structural season with five waves takes 5 seconds when it is
   fixed and 134 when it is learned, because each wave gets two variances of its own, updated
   one at a time. (`seasonal_cost.py`, two threads, Ryzen desktop)
5. **Most forecasting fits cannot be saved.** Only the structural and count models have
   `to_json`. Local level, seasonal, trend, hurdle, runoff and hierarchy fits have neither
   that nor pickle, so a job cannot fit at night and forecast in the morning. AR was not
   tested. (`saving_fits.py`)

Next in line: the pooled count model refuses 39 groups by 156 weeks, or 100 by 104, at 4,000
draws, because of the limit of 25 million stored values. Fewer draws get around it.
(`panel_limits.py`)

## Bugs to open as issues of their own

- **`reconcile` can give one program's forecast to another, without an error.** With a
  `BayesianHierarchicalForecast` and a hierarchy that lists the programs in another order, it
  matches them by position. Programs at 10 and 100 came back as 100 and 10, and the totals
  still add up. The guide says "matched to the forecast by structure", which does not warn
  anyone. This one deserves to be fixed first. (`reconcile_order.py`)
- **`ForecastSession.fit` drops column names**, so future predictors in another order are used
  without an error. The 0.17.0 notes say so.

- **`sample_iter` fits the wrong data when a generator reuses an array.** With `y` filled anew
  for each item, item `a` came back as 2.68 instead of -2.0, without an error. The guide warns
  about it, but a check or a copy would be better. (`stream_reused_array.py`)
- Small finds that can share one issue: `bind(check_finite=False)` has no effect;
  `required_keys` repeats a key that is used twice; `ForecastBatchFit.diagnostics()` is typed
  without the `None` it holds for failed cells; some batch errors show Rust debug text.
  Not reproduced by me.

Also reported by the independent review, and not reproduced by me: backtests that use the
real future values of predictors look better than live forecasts will; independent fits lose
the dependence between series, which makes totals too certain; runoff reads slower payment as
a smaller total; an AR model with a long lag on short data can explode.

Some older experiment branches exist only on the desktop. They are not part of this work.

## Decisions for the owner

- Protect `main`, so that nothing skips CI.
- Require an approval before publishing. `docs/releasing.md` says there is one. There is not:
  pushing a tag publishes at once.
- Delete about 60 merged branches on GitHub.
- Whether to fix the two bugs above and release them as 0.17.1. #74 (the license text in the
  crate) was in conflict with `main` when last checked. #64 is a draft.

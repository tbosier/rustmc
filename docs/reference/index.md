# API reference

Arguments, defaults, output shapes, errors and stated limits of every public name in
rustmc. These are lookup pages, not a tutorial: they assume you have already fitted
something in [Get started](../getting-started.md) and now need the exact behavior of one
call. Code uses `import numpy as np` and `import rustmc as rmc`.

Each section states what a model does not do as well as what it does. Those limits are
deliberate and current; where a thing is not supported, it says so next to the thing.

Each entry starts with the signature, and a class entry has the signatures of its methods.
A class shown as `class rmc.FitResult`, without arguments, has no constructor: a call
returns it.

<script>
  // This page was one long reference. Links to its old sections go to where they are now.
  (function () {
    var moved = {
      "linear-gaussian-state-space-models": "structural-models/#linear-gaussian-state-space-models",
      "what-may-vary-with-time": "structural-models/#what-may-vary-with-time",
      "joint-hierarchical-means-for-ragged-series": "forecasting-models/#bayesianhierarchicalmean",
      "bayesian-local-level-forecasting": "forecasting-models/#bayesianlocallevel",
      "bayesian-seasonal-local-level-forecasting": "forecasting-models/#bayesianseasonallocallevel",
      "correlated-observation-noise": "forecasting-models/#correlated-observation-noise",
      "bayesian-local-linear-trend-forecasting": "forecasting-models/#bayesianlocallineartrend",
      "bayesian-autoregression-arp": "forecasting-models/#bayesianautoregression",
      "limits-on-the-sampling-schedule": "fitting/#limits-on-the-sampling-schedule",
      "rmcsample": "fitting/#sample",
      "compiledmodelpathfinder": "fitting/#compiledmodelpathfinder",
      "when-it-fails": "fitting/#when-it-fails",
      "how-far-to-trust-it": "fitting/#how-far-to-trust-it",
      "initpathfinder": "fitting/#initpathfinder",
      "rmcbatch_sample": "fitting/#batch_sample",
      "rmcsample_prior_predictive": "fitting/#sample_prior_predictive",
      "forecast-seeds": "forecasting-workflow/#forecast-seeds",
      "exog-column-names": "forecasting-workflow/#exog-column-names",
      "modelbuilder": "building-models/#modelbuilder",
      "matrix-column-names": "building-models/#matrix-column-names",
      "priors": "building-models/#priors",
      "hierarchical-priors-and-automatic-non-centering": "building-models/#hierarchical-priors-and-automatic-non-centering",
      "likelihoods": "building-models/#likelihoods",
      "build": "building-models/#build",
      "compile": "building-models/#compile",
      "compiledmodel": "building-models/#compiledmodel",
      "context-manager-contract": "building-models/#context-manager-contract",
      "paramref-and-expr-operators": "building-models/#paramref-and-expr-operators",
      "fitresult": "results/#fitresult",
      "batchresult": "results/#batchresult",
      "fit-warnings-and-batch-triage": "results/#fit-warnings-and-batch-triage",
      "initial-state-far-from-the-data": "results/#initial-state-far-from-the-data",
      "state-variance-mixing": "results/#state-variance-mixing",
      "result-types": "results/#result-types",
      "decisions-from-predictive-draws": "decisions-and-reconciliation/#decisions-from-predictive-draws",
      "exceptions": "exceptions/#exceptions"
    };
    function follow() {
      var id = location.hash.slice(1);
      if (Object.prototype.hasOwnProperty.call(moved, id)) location.replace(moved[id]);
    }
    window.addEventListener("hashchange", follow);
    follow();
  })();
</script>

## Building models

Page: [building models](building-models.md).

| Name | What it does |
|---|---|
| [`ModelBuilder`](building-models.md#modelbuilder) | Collects the priors, likelihoods and data of a graph model |
| [`ModelSpec`](building-models.md#modelspec) | A model definition, ready to sample |
| [`CompiledModel`](building-models.md#compiledmodel) | A compiled model to fit to one dataset after another |
| [`BoundModel`](building-models.md#boundmodel) | One dataset checked against a compiled model |
| [`ParamRef`](building-models.md#paramref) | A scalar parameter, for use in expressions |
| [`VectorParamRef`](building-models.md#vectorparamref) | A vector parameter, to index by group or multiply by a matrix |
| [`Expr`](building-models.md#expr) | An expression of parameters, data keys and numbers |

## Fitting graph models

Page: [fitting](fitting.md).

| Name | What it does |
|---|---|
| [`sample`](fitting.md#sample) | Samples the posterior of one model with NUTS or HMC |
| [`batch_sample`](fitting.md#batch_sample) | Samples many models, which can differ in structure, in parallel |
| [`sample_prior_predictive`](fitting.md#sample_prior_predictive) | Draws parameters and responses from the prior |
| [`sample_iter`](fitting.md#sample_iter) | Fits a stream of datasets a chunk at a time |
| [`BatchStream`](fitting.md#batchstream) | The iterator `sample_iter` returns |
| [`BatchItem`](fitting.md#batchitem) | One dataset's fit or error from a stream |
| [`PathfinderResult`](fitting.md#pathfinderresult) | Draws and diagnostics of a Pathfinder approximation |

## Results and diagnostics

Page: [results and diagnostics](results.md), which also explains the
[fit warnings](results.md#fit-warnings-and-batch-triage).

| Name | What it does |
|---|---|
| [`FitResult`](results.md#fitresult) | Posterior draws, diagnostics and predictions of one graph model |
| [`BatchResult`](results.md#batchresult) | The same for one model of a batch |
| [`BatchFit`](results.md#batchfit) | The fits and errors of a batch, by dataset ID |

## Forecasting models

Page: [forecasting models](forecasting-models.md).

| Name | What it does |
|---|---|
| [`BayesianLocalLevel`](forecasting-models.md#bayesianlocallevel) | Model of a level that drifts |
| [`BayesianLocalLevelFit`](forecasting-models.md#bayesianlocallevelfit) | Its posterior |
| [`BayesianForecastResult`](forecasting-models.md#bayesianforecastresult) | Its forecast |
| [`BayesianSeasonalLocalLevel`](forecasting-models.md#bayesianseasonallocallevel) | Model of a level with one seasonal cycle, and optionally correlated noise |
| [`BayesianSeasonalLocalLevelFit`](forecasting-models.md#bayesianseasonallocallevelfit) | Its posterior |
| [`BayesianSeasonalForecast`](forecasting-models.md#bayesianseasonalforecast) | Its forecast |
| [`BayesianLocalLinearTrend`](forecasting-models.md#bayesianlocallineartrend) | Model of a level with a slope that drifts |
| [`BayesianLocalLinearTrendFit`](forecasting-models.md#bayesianlocallineartrendfit) | Its posterior |
| [`BayesianTrendForecast`](forecasting-models.md#bayesiantrendforecast) | Its forecast |
| [`BayesianRegressionFit`](forecasting-models.md#bayesianregressionfit) | Posterior of any of these three with known predictors |
| [`BayesianRegressionForecast`](forecasting-models.md#bayesianregressionforecast) | Its forecast, given future predictors |
| [`BayesianAutoRegression`](forecasting-models.md#bayesianautoregression) | Model that regresses a series on its last `p` values |
| [`BayesianAR`](forecasting-models.md#bayesianar) | The same class under a shorter name |
| [`BayesianARFit`](forecasting-models.md#bayesianarfit) | Its posterior |
| [`BayesianARForecast`](forecasting-models.md#bayesianarforecast) | Its forecast |
| [`BayesianHierarchicalMean`](forecasting-models.md#bayesianhierarchicalmean) | Constant means of many programs, pooled within groups |
| [`BayesianHierarchicalMeanFit`](forecasting-models.md#bayesianhierarchicalmeanfit) | Its posterior |
| [`BayesianHierarchicalForecast`](forecasting-models.md#bayesianhierarchicalforecast) | Its joint forecast, with group and overall totals |
| [`ForecastBatchFit`](forecasting-models.md#forecastbatchfit) | Independent fits of many series, by ID, from `fit_batch()` |
| [`ForecastBatchForecast`](forecasting-models.md#forecastbatchforecast) | Their forecasts |
| [`InverseGammaPrior`](forecasting-models.md#inversegammaprior) | Prior on a variance |
| [`GaussianCoefficientPrior`](forecasting-models.md#gaussiancoefficientprior) | Prior on the coefficients of predictors |
| [`ShiftedBetaPrior`](forecasting-models.md#shiftedbetaprior) | Prior on the coefficient of correlated noise |
| [`NormalInverseGammaPrior`](forecasting-models.md#normalinversegammaprior) | Prior of an autoregression |

## Structural and state-space models

Page: [structural and state-space models](structural-models.md).

| Name | What it does |
|---|---|
| [`StructuralModel`](structural-models.md#structuralmodel) | Model built from named components |
| [`StructuralComponent`](structural-models.md#structuralcomponent) | A level, trend, seasonal, regression or autoregressive component |
| [`VarianceParameter`](structural-models.md#varianceparameter) | A variance that is fixed or has a prior |
| [`StructuralFit`](structural-models.md#structuralfit) | Posterior of a structural model |
| [`StructuralForecast`](structural-models.md#structuralforecast) | Its forecast, split by component |
| [`LinearGaussianStateSpace`](structural-models.md#lineargaussianstatespace) | Kalman filter, smoother and forecast with parameters you supply |
| [`KalmanFilterResult`](structural-models.md#kalmanfilterresult) | What its `filter()` returns |
| [`KalmanSmootherResult`](structural-models.md#kalmansmootherresult) | What its `smooth()` returns |
| [`ForecastResult`](structural-models.md#forecastresult) | What its `forecast()` returns: means, variances and intervals, not draws |

## Counts and amounts

Page: [counts and amounts](counts-and-amounts.md).

| Name | What it does |
|---|---|
| [`BayesianDynamicGLM`](counts-and-amounts.md#bayesiandynamicglm) | Pooled dynamic regression for a panel of counts, amounts or continuous values |
| [`BayesianDynamicPoisson`](counts-and-amounts.md#bayesiandynamicpoisson) | Makes one for Poisson counts |
| [`BayesianDynamicNegativeBinomial`](counts-and-amounts.md#bayesiandynamicnegativebinomial) | Makes one for overdispersed counts |
| [`BayesianDynamicHurdleLogNormal`](counts-and-amounts.md#bayesiandynamichurdlelognormal) | Makes one for amounts that are often zero |
| [`BayesianHierarchicalDynamicRegression`](counts-and-amounts.md#bayesianhierarchicaldynamicregression) | Makes one for continuous values |
| [`DynamicGLMFit`](counts-and-amounts.md#dynamicglmfit) | Posterior of a dynamic GLM |
| [`DynamicGLMForecast`](counts-and-amounts.md#dynamicglmforecast) | Its joint forecast over groups |
| [`BayesianHurdleLogNormal`](counts-and-amounts.md#bayesianhurdlelognormal) | Model of one series of amounts that are often zero |
| [`BayesianHurdleLogNormalFit`](counts-and-amounts.md#bayesianhurdlelognormalfit) | Its posterior |
| [`BayesianHurdleLogNormalForecast`](counts-and-amounts.md#bayesianhurdlelognormalforecast) | Its forecast |
| [`hurdle_lognormal_logp`](counts-and-amounts.md#hurdle_lognormal_logp) | Log density of one amount |
| [`DirichletMultinomialRunoff`](counts-and-amounts.md#dirichletmultinomialrunoff) | Completes a triangle of event counts by cohort and lag |
| [`RunoffFit`](counts-and-amounts.md#runofffit) | The completed cohorts |

## Forecasting workflow

Page: [forecasting workflow](forecasting-workflow.md), which also explains
[forecast seeds](forecasting-workflow.md#forecast-seeds) and the
[columns of `exog`](forecasting-workflow.md#exog-column-names).

| Name | What it does |
|---|---|
| [`forecast_cell_seed`](forecasting-workflow.md#forecast_cell_seed) | The seed a batch derives for one cell |
| [`NamedDesign`](forecasting-workflow.md#nameddesign) | A design of predictors with column names |
| [`fourier_design`](forecasting-workflow.md#fourier_design) | Sine and cosine columns for a seasonal cycle |
| [`TimeDesign`](forecasting-workflow.md#timedesign) | Design of steps, ramps, seasonality and your own regressors |
| [`DesignTerm`](forecasting-workflow.md#designterm) | One term of a `TimeDesign` |
| [`ForecastDraws`](forecasting-workflow.md#forecastdraws) | Forecast draws in one form, to summarize, aggregate and save |
| [`ForecastSession`](forecasting-workflow.md#forecastsession) | Keeps a model with its data and refits it on new data |
| [`forecast_scenarios`](forecasting-workflow.md#forecast_scenarios) | Forecasts under several sets of future predictors |
| [`ScenarioForecast`](forecasting-workflow.md#scenarioforecast) | Those forecasts, and their mixture |
| [`backtest`](forecasting-workflow.md#backtest) | Refits and scores a model at past times |
| [`BacktestResult`](forecasting-workflow.md#backtestresult) | Its folds, scores and calibration |
| [`BacktestFold`](forecasting-workflow.md#backtestfold) | One past time: outcomes, draws and scores |
| [`compare_backtests`](forecasting-workflow.md#compare_backtests) | Scores several backtests on the same folds |
| [`BacktestComparison`](forecasting-workflow.md#backtestcomparison) | The table it returns |
| [`score_forecast`](forecasting-workflow.md#score_forecast) | All the scores below at once |
| [`crps`](forecasting-workflow.md#crps) | Continuous ranked probability score |
| [`interval_score`](forecasting-workflow.md#interval_score) | Score of one interval |
| [`weighted_interval_score`](forecasting-workflow.md#weighted_interval_score) | Score of the median and several intervals |
| [`pit`](forecasting-workflow.md#pit) | Where each outcome falls in its predictive draws |
| [`pit_histogram`](forecasting-workflow.md#pit_histogram) | Counts of those values in bins |
| [`calibration_table`](forecasting-workflow.md#calibration_table) | Coverage and width of central intervals by level |
| [`point_accuracy`](forecasting-workflow.md#point_accuracy) | MAE, RMSE, WAPE and MASE of the mean or median |
| [`naive_forecast`](forecasting-workflow.md#naive_forecast) | Baseline draws: the last cycle plus past differences |
| [`seasonal_naive`](forecasting-workflow.md#seasonal_naive) | Baseline point forecast: the last cycle |

## Decisions and reconciliation

Page: [decisions and reconciliation](decisions-and-reconciliation.md).

| Name | What it does |
|---|---|
| [`decide`](decisions-and-reconciliation.md#decide) | Finds the decision with the lowest expected loss |
| [`Decision`](decisions-and-reconciliation.md#decision) | That decision, its loss and their Monte Carlo errors |
| [`expected_loss`](decisions-and-reconciliation.md#expected_loss) | Expected loss of a decision you choose |
| [`ExpectedLoss`](decisions-and-reconciliation.md#expectedloss) | That loss and its Monte Carlo error |
| [`AsymmetricLinearLoss`](decisions-and-reconciliation.md#asymmetriclinearloss) | Different costs per unit too low and too high |
| [`SquaredLoss`](decisions-and-reconciliation.md#squaredloss) | Squared error |
| [`AbsoluteLoss`](decisions-and-reconciliation.md#absoluteloss) | Absolute error |
| [`PiecewiseLinearLoss`](decisions-and-reconciliation.md#piecewiselinearloss) | Cost that changes slope at the knots you give |
| [`Hierarchy`](decisions-and-reconciliation.md#hierarchy) | Which series add up to which |
| [`reconcile`](decisions-and-reconciliation.md#reconcile) | Makes the draws of every node add up |
| [`ReconciledForecast`](decisions-and-reconciliation.md#reconciledforecast) | The draws that add up |

## Exception classes

Page: [exceptions](exceptions.md).

| Name | What it does |
|---|---|
| [`InferenceError`](exceptions.md#inferenceerror) | A forecasting model refused its inputs or failed numerically |
| [`StateSpaceError`](exceptions.md#statespaceerror) | A state-space model or a structural specification is invalid |
| [`ParameterError`](exceptions.md#parametererror) | A parameter reference in a `ModelBuilder` cannot be resolved |

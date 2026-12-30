# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.4] - 2026-12-31

### Added

- `stratified_sample()` accepts `log1p_scale` for numeric panels when `visualize=True`. Set log1p_scale to a column name or a list of column names from key_measures to scale selected numeric measures. Set it to True to scale all numeric key measures. The default is `False`. The scale preserves zero and spreads out low values in long-tailed distributions. A measure with negative values stays on a linear scale and issues a warning.
- The sampling report computes each arithmetic mean in the original units, then positions its diamond at `log1p(mean)` on a scaled axis. Tick labels, quartiles, resampled mean intervals and `report["checks"]` use the original units. See the [stratified sampling example](examples/3.utils_stats.ipynb).

### Changed

- Updated the README examples with high-resolution evaluation reports, SHAP plots, a parallel coordinates chart from 500 tuning trials, time series plots and primary key diagnostics. Added a side-by-side comparison of linear and log1p scales.

## [0.6.3] - 2026-12-30

### Changed

- With `visualize=True`, `stratified_sample()` keeps each categorical legend to the right of its bars. If the panel needs more than half a row, it spans the full row. The report can widen for large legends and keeps the plotting areas equally tall.
- `plot_box_scatter()` now adjusts point opacity for each group based on how much the points overlap in the final layout. Set `point_alpha` to a number from 0 to 1 for fixed opacity. Numeric panels in `stratified_sample()` use the same automatic setting in place of the fixed value of 0.35.
- `plot_box_scatter()` draws the boxes, whiskers and median lines above the points with a thin white outline. This keeps the quartile boundaries visible even where points of the same color overlap densely. When you set `point_hue`, the boxes have transparent interiors so you can see the colored points inside.

## [0.6.2] - 2026-12-29

### Fixed

- Stacked bar legends follow the bars from top to bottom. `plot_stacked_bar()` and `plot_stacked_bar_over_time()` place legends on the right when space permits, use multiple columns for tall legends, and can move wide legends below the chart. Long labels may be shortened with `...` to keep the chart readable. Categorical panels in `stratified_sample()` use the same layout.

## [0.6.1] - 2026-12-22

### Added

- Added `stratified_sample()` to draw `n` rows without replacement from a known population using proportional quotas across one or more stratifiers. Use `random_seed` to reproduce the selected rows and `report["strata"]` to inspect planned and actual counts.
- With `visualize=True`, the sampling report combines all panels in one figure. The heading shows the resample count (`n_resamples` defaults to 10,000). Each panel title uses a green or red dot for its status. The observed statistics, thresholds, and statuses are available in `report["checks"]`. See the [stratified sampling example](examples/3.utils_stats.ipynb).
  - Numeric panels mark the population and sample means with white diamonds outlined in the color of each box. The title shows both means and the central 95% range of resampled means in the measure’s original units. The dot is green when the sample mean falls inside the range or on either endpoint, and red outside. In `report["checks"]`, `observed_value` gives the sample mean and the reference limits match the interval in the panel.
  - Categorical panels use two title lines for the largest absolute share gap across categories (in percentage points) and its resampling check. The dot is green at or below the 95th percentile of the resampled maxima and red above it. For stratifiers and categorical key measures, `observed_value` gives this largest absolute share gap.
- `plot_box_scatter()` and `plot_stacked_bar()` accept an `ax` argument for drawing into an existing Matplotlib subplot.
- `plot_box_scatter()` now accepts `show_mean=True` to mark each group’s arithmetic mean with a diamond. The option defaults to `False` and is enabled in numeric panels of the stratified sampling report.

### Fixed

- Corrected power, sample size, and minimum detectable effect calculations for A/B tests with independent groups.
- Stabilized `mde_numeric()` for lower-tailed tests at large sample sizes so it returns a negative detectable effect consistent with the requested power.

## [0.6.0] - 2026-10-08

### Added

- Published the [MLArena documentation site](https://menawang.github.io/mlarena/) with a Quickstart, user guide, generated API reference, example notebook links, and contributor and publishing guides.
- Added GitHub Actions checks for documentation builds and executable Quickstart examples, with automatic GitHub Pages deployment from the default branch.
- Added MLflow logging tests covering metadata and sample forwarding, input preservation, opt-in logging through `evaluate()`, and error propagation with run cleanup.
- Added isolated classification and regression model log/load round-trip tests using temporary SQLite tracking and local artifacts, verifying model metadata, artifact contents, prediction consistency, public evaluation and tuning logging, and run cleanup after an artifact failure.
- Added a Python 3.10–3.13 CI matrix testing both MLflow 3.0.1 and the latest stable MLflow 3.x, including dependency consistency checks.

### Changed

- **Breaking:** MLArena 0.6.0 requires `mlflow>=3.0.1,<4` and logs models with the MLflow 3 `name` API. Previously published MLArena releases retain their original dependency requirements. Users who need MLflow 2.x can remain on MLArena 0.5.2 or earlier with their existing dependency pins. See the [upgrade guide](docs/upgrading.md) for tracking-server and model-loading considerations.
- Updated README and `llms.txt` documentation links and package metadata to point to the published documentation site; updated the publishing guide for ongoing site updates.
- `MLPipeline.evaluate()`, `MLPipeline.tune()`, and `MLPipeline.threshold_analysis()` now accept one-dimensional array-like targets, including pandas Series, NumPy arrays, and Python lists. Inputs are normalized with scikit-learn validation, and inconsistent lengths or unsupported target shapes fail early with clear errors.

## [0.5.2] - 2026-08-09

### Added
- Added llms.txt, a machine-readable package guide for LLM/agent workflows, including API overview, defaults, side effects, headless usage guidance, and links for deeper docs.

### Changed
- Changed `MLPipeline.tune` default from `log_best_model=True` to `log_best_model=False` so tuning is safe-by-default outside active MLflow runs.
- Added full type annotations to the `MLPipeline.tune` method signature for better IDE/type-checker support.
- Changed top-level package imports so `MLPipeline` is loaded lazily, preventing pipeline dependencies such as SHAP from affecting unrelated imports like `mlarena.utils`.
- Capped NumPy to `<2.5` (`numpy>=1.23.5,<2.5`) for compatibility with SHAP/numba, which do not yet support NumPy 2.5+.

### Removed
- Removed the deprecated `ML_PIPELINE` alias (deprecated since v0.3.0, 2025-05-30). Use `MLPipeline` instead.


## [0.5.1] - 2025-12-21 

### Added
- Added automatic alignment of prediction column order:
  - Some tree-based libraries (e.g. XGBoost) rely on column position rather than column names during prediction. If the column order differs between training and prediction data, the model will silently use wrong feature values, leading to incorrect predictions without raising errors. To protect users against such silent errors, MLArena now automatically aligns column orders for prediction data.
  - Stores training feature column order during `fit()` method
  - Automatically reorders prediction data columns to match training order in `predict()` method
  - Added comprehensive tests to verify column order consistency:
    - Tests for both classification and regression models
    - Verifies predictions are identical regardless of input column order
    - Validates that missing columns raise appropriate errors
    - Confirms extra columns are ignored


## [0.5.0] - 2025-11-23

### Added
- Added support for Python 3.13
- Added `brier_score` to classification evaluation metrics:
  - Brier score (probability calibration quality)
  - Add brier score to the evaluation report
  - Support brier score in the tune method
- **Enhanced `calculate_cooks_d_like_influence` with binary classification support**:
  - **Classification model support**: 
    Added automatic model type detection using `hasattr(model, "predict_proba")`
    - For classification models, uses probability predictions instead of hard class predictions
    - Uses positive class probabilities ([:, 1]) for binary classification influence calculation
  - **Metrics**: Maintains MSE-based influence scoring for consistency with regression implementation
  - **Backward compatibility**: Preserves all existing functionality for regression models
  - **Enhanced visualization for classification tasks**:
    - Replaces continuous target distribution plot with class distribution stacked bar chart
    - Shows percentage of influential vs non-influential points within each class
    - Provides clear visual breakdown of how influence is distributed across different classes
  - **Documentation & Examples**: Added demonstration of new functionality in the 5.case_cooks_like_influence_demo notebook


## [0.4.7] - 2025-11-01

### Added
- **Enhanced Cross-Validation Flexibility**: Added flexible CV strategy support across the package:
  - **NEW**: Added `model_utils.py` module with `get_cv_strategy()` function for centralized CV handling
    - Centralizes CV strategy logic for consistent handling across the package
    - Supports both integer (default) and CV splitter object inputs
    - Automatically detects CV splitter objects using `hasattr(cv, "split")`
    - Provides consistent error handling for invalid CV strategy inputs
    - Maintains backward compatibility with existing integer `cv` parameter
  - **Enhanced `wrapper_feature_selection`**: Added support for custom CV splitter objects via `cv` parameter
    - Accepts either integer (backward compatible) or sklearn CV splitter objects (e.g., `TimeSeriesSplit`, `GroupKFold`)
    - Added optional `cv_groups` parameter for group-based cross-validation with automatic validation
    - Intelligent warnings when group information is provided but CV splitter doesn't support groups
    - Maintains full backward compatibility with existing integer `cv` parameter
  - **Comprehensive Testing**: Added focused test coverage for new CV functionality:
    - Tests for custom CV splitter objects (`StratifiedKFold`, `TimeSeriesSplit`)
    - Group-based CV testing with `GroupKFold` and `cv_groups` parameter
    - Warning system validation for incompatible CV splitter and group combinations
    - Error handling for invalid group column names
  - **Documentation & Examples**: Added demonstration of new CV capabilities in advanced usage notebook



## [0.4.6] - 2025-10-26

### Added
- Added `read_csv_with_encoding` function to `data_utils` for robust CSV file reading:
  - Automatically tries multiple character encodings when CSV encoding is unknown
  - Supports custom encoding lists, verbose mode, and all pandas.read_csv parameters
  - Useful for data from various sources or regions with different encodings
  - Added comprehensive unit tests covering various encoding scenarios

### Changed
- Enhanced `find_duplicates` function to accept both string and list inputs for the `cols` parameter:
  - Added support for single column as string (e.g., `find_duplicates(df, "name")`)
  - Maintains existing list input support (e.g., `find_duplicates(df, ["name", "age"])`)
  - Consistent with other functions like `is_primary_key` and `value_counts_with_pct`
  - Added test coverage to verify both input types produce identical results
- Added tips in docstring for `calculate_cooks_d_like_influence` function to explain estimator consistency
- Added note in docstring for adjusted R² to explain the penalty based on training set characteristics
- Improved headings in the evaluation reports for regression and classification models
- Enhanced docstring for `mde_numeric` and `mde_proportion` functions' to clarify equal sample size assumption
- Added business-friendly interpretation for MDE in the demo. 


## [0.4.5] - 2025-08-24

### Added
- Added `mde_numeric` and `mde_proportion` functions in `stats_utils`:
  - Provide minimum detectable effect size calculations for numeric and proportion data.
  - Include verbose mode for detailed guidance on interpreting effect sizes.
  - When standard deviation (numeric) or baseline proportion (proportion) is provided, calculate and report the minimum detectable difference based on the effect size.
  - Structured output with sections for effect size, interpretation, and assumptions.
  - Professional format for verbose output, suitable for communication with business stakeholders.
  - Cprehensive test coverage for both functions.


## [0.4.4] - 2025-08-19 

### Added
- Enhanced influence point detection in `calculate_cooks_d_like_influence`:
  - Added "mean_multiple" as new method for influential points detection:
    - New 'mean_multiple' method to select points with influence scores > N times the mean
    - Clear threshold visualization with mean multiple line
    - Comprehensive error handling and validation
  - Available when calculating influence scores for all points (no max_loo_points)

## [0.4.3] - 2025-08-17

### Added
- Enhanced influence point detection in `calculate_cooks_d_like_influence`:
  - Added new methods for identifying influential points:
    - 'top_k': Select K points with highest influence scores
    - 'iqr': Select points above Q3 + k*IQR threshold (when max_loo_points not set)
  - Added clear threshold visualization for all methods:
    - Percentile: Shows percentile threshold line
    - Z-score: Shows standard deviation threshold line
    - Top K: Shows Kth point threshold line
    - IQR: Shows Q3 + k*IQR threshold line
  - Improved warning messages:
    - Clear warnings when K exceeds max_loo_points
    - Consistent warning format across all methods
    - Better visibility of important messages

### Changed
- Improved influence score visualization in `calculate_cooks_d_like_influence`:
  - Combined all plots into a single cohesive figure using GridSpec
  - Enhanced layout with proper spacing between subplots
  - Fixed threshold calculation when using `max_loo_points` to be consistent with point selection
  - Added height ratios to give distribution plots more space
  - Improved overall readability and visual organization


## [0.4.2] - 2025-08-10

### Changed
- Renamed `calculate_cooks_like_influence`to `calculate_cooks_d_like_influence` for technical accuracy
- Improved influence point selection:
  - Simplified point selection for LOO analysis to use direct residual sorting
  - Added clear influence-based outlier detection with new parameters:
    - `influence_outlier_method`: Method to identify influential points ('percentile' or 'zscore')
    - `influence_outlier_threshold`: Threshold for marking points as influential (e.g., 95 for top 5%)
  - Better handling of max_loo_points:
    - Points are selected purely by residual magnitude for efficiency
    - Number of influential points is capped at max_loo_points
    - Clear warnings when not all influence scores are calculated
  - Improved documentation with clear examples and parameter descriptions
  - Now returns influence scores, influential indices, and normal indices for better usability
  - Deprecated get_normal_data() in favor of the more flexible calculate_cooks_d_like_influence()

- Enhanced visualization in `calculate_cooks_d_like_influence`:
  - Comprehensive multi-panel visualization with three key components:
    1. Influence Score Distribution:
       - Shows distribution of influence scores with KDE curve
       - Marks threshold used for influential point detection
       - Helps understand score distribution and optimize threshold selection
    2. Target Distribution:
       - Shows high-influence points in target space
       - Triangular markers with y-axis offset for better visibility
    3. Feature Relationships:
       - Shows how influential points relate to each feature
       - Adapts visualization for categorical vs numeric features
  - Uses color scheme consistent with other plotting functions in the package 
  - Provides complete picture of influence patterns across influence scores, target, and feature spaces
  - Enable informed decisions about how best to handle influential observations in each use case


## [0.4.1] - 2025-08-03

### Added
- **NEW**: Added Spark-based distributed hyperparameter tuning in `tune` method:
  - Added `use_spark` parameter to enable Spark-based tuning when available
  - Added `n_jobs` parameter for controlling parallel Spark jobs
  - Added `study_name` and `mlflow_storage` parameters for MLflow integration
  - Intelligent environment detection for Databricks and Spark availability
  - Graceful fallback to standard Optuna when Spark is unavailable
  - Comprehensive error handling and informative messages
  - Zero overhead when not using Spark (no additional dependencies)
  - Perfect for distributed hyperparameter optimization in Spark environments
- **NEW**: Added influence analysis capabilities in `stats_utils`:
  - Added `calculate_cooks_like_influence` function:
    - Extends Cook's Distance concept to any scikit-learn compatible model
    - Identifies influential observations that significantly impact model behavior
    - Supports both regression and classification tasks
    - Features efficient computation with selective point analysis
    - Includes visualization of influence scores with reference thresholds
    - Provides progress tracking for long computations
  - Added `get_normal_data` function for robust model training:
    - Identifies and filters out highly influential observations
    - Returns cleaned dataset suitable for more robust model training
    - Preserves input data types (DataFrame/Series or ndarray)
    - Includes detailed reporting of filtered points
  - Both functions support:
    - Efficient processing with `max_loo_points` parameter
    - Multiple methods for point selection ('percentile' or 'isolation_forest')
    - Comprehensive visualization options
    - Detailed progress reporting


## [0.3.11] - 2025-07-27

### Added
- **NEW**: Enhanced power analysis capabilities in `stats_utils`:
  - Added comprehensive power analysis functions:
    - `power_analysis_numeric`: Calculate power for numeric outcomes (t-tests)
    - `power_analysis_proportion`: Calculate power for proportion tests
    - `sample_size_numeric`: Calculate required sample size for numeric tests
    - `sample_size_proportion`: Calculate required sample size for proportion tests
  - All above functions support:
    - Two-sided and one-sided hypothesis testing
    - Different test types (two-sample, one-sample, paired)
    - Customizable significance levels (alpha)
    - Clear documentation with practical examples
  - Added `numeric_effectsize` function for computing Cohen's d:
    - Flexible input options (mean difference or separate means)
    - Support for both pooled and separate standard deviations
    - Comprehensive validation and error handling
    - Clear documentation of statistical assumptions
  - Added extensive test coverage:
    - Precise validation of effect size calculations with exact formulas
    - Accurate power calculations verified against statsmodels implementations
    - Comprehensive error handling and input validation tests
    - Real-world scenarios with practical sample sizes and effect sizes
    - Edge cases and boundary conditions for all functions


## [0.3.10] - 2025-07-23

### Added
- **NEW**: Added `pivot_by_group` function to data_utils for reshaping data from long to wide format:
  - Transforms data by pivoting values based on group column into suffixed columns
  - Intelligent duplicate handling with 'raise' or 'warn' options
  - Supports multiple aggregation functions ('first', 'last', 'mean', 'sum', 'min', 'max')
  - Optional column sorting for consistent output structure
  - Comprehensive error handling for:
    - Missing or invalid columns
    - Null values in group column
    - Duplicate id-group combinations
  - Extensive test coverage including edge cases and error conditions

- **NEW**: Added `clean_null_representations` function to data_utils for standardizing null values:
  - Comprehensive cleaning of both numeric and categorical columns
  - Handles multiple null representations:
    - Categorical: Converts string nulls ('nan', 'NULL', etc.) to None
    - Numeric: Converts inf, sentinel values, and out-of-range values to NaN
  - Flexible configuration options:
    - Custom sentinel values per column (e.g., -999, 9999)
    - Range validation with min/max limits
    - Zero-as-null handling for specific columns
    - Custom string null patterns beyond defaults
  - Detailed progress reporting with verbose mode
  - Preserves original data types where possible
  - Comprehensive test coverage for all features


## [0.3.9] - 2025-07-19

### Added
- **NEW**: Added SHAP dependence plot functionality with `explain_dependence` method:
  - Visualizes feature relationships and interactions using SHAP values
  - Supports both single feature and interaction analysis
  - Works with both classification and regression tasks
  - Handles both binary and continuous target variables
  - Proper error handling for missing features and uninitialized SHAP values
  - Comprehensive test coverage across different algorithms:
    - Classification algorithms tested:
      - RandomForestClassifier
      - DecisionTreeClassifier
      - LogisticRegression
      - LightGBM Classifier
    - Regression algorithms tested:
      - RandomForestRegressor
      - DecisionTreeRegressor
      - LinearRegression
      - LightGBM Regressor
    - Validates both single feature and interaction plots
    - Includes error handling tests for:
      - Non-existent features
      - Calling before explain_model()
      - Invalid feature combinations



## [0.3.8] - 2025-07-14

### Added
- Enhanced algorithm compatibility in `tune` method:
  - Added intelligent detection of verbose parameter support
  - Gracefully handles algorithms without verbose parameter
  - Added `_supports_verbose` helper method using Python's inspect module
  - Added comprehensive test coverage for both verbose and non-verbose algorithms
  - Maintains backward compatibility with existing verbose-supporting algorithms


## [0.3.6] - 2025-07-13

### Added
- **NEW**: Wrapper-based feature selection in `PreProcessor` class:
  - Added `wrapper_feature_selection` static method using Recursive Feature Elimination (RFE)
  - Intelligent task type detection (classification/regression)
  - Variance penalty for stable feature selection
  - Comprehensive visualization of selection process
  - Returns detailed results including:
    - Selected features and rankings
    - Cross-validation scores
    - Performance metrics
  - Maximum features parameter with smart default to avoid overfitting
    - The function will look for the best features set within the `n_max_features` constraint
    - n_max_features can be specified by the user, or 
    - If left unspecified, automatically set to be n_samples/10
  - Extensive test coverage 
  - Demo added in the 2.advanced_usage notebook
- **Documentation on Smart Target Type detection**
  - Robust detection of binary classification vs regression tasks
  - Prevents silent failures in count/continuous data being misclassified as multiclass
  - Ensures correct selection of preprocessing strategies and evaluation metrics
  - Documented in advanced usage notebook with detailed examples

## [0.3.5] - 2025-07-02

### Added
- **Model Evaluation Diagnostics** section appears only when potential red flags are detected:           
    - **Regression Diagnostics**
      - ⚠️ Sample-to-feature ratio warnings: Alerts when n/k < 10, indicating high overfitting risk
      - ℹ️ MAPE transparency: Reports how many observations were excluded from MAPE due to zero target values     
    - **Classification Diagnostics**  
      - ⚠️ Data leakage detection: Flags near-perfect AUC (>99%) that often indicates leakage
      - ⚠️ Overfitting alerts: Same n/k ratio warnings as regression
      - ℹ️ Class imbalance awareness: Flags severely imbalanced class distributions
- `target_type` parameter to `PreProcessor` for explicit target variable type control ('binary' or 'continuous')
  - Auto-detects if not specified, with consistency validation
- `mcc` (Matthews Correlation Coefficient) to classification evaluation with updated reporting and tests

### Changed
- Refactored `PreProcessor` class for improved clarity:
  - `cat_features` now contains all identified categorical features that are either target- or onehot-encoded
  - Added `onehot_encode_cols` attribute for columns designated for one-hot encoding
  - Renamed `get_transformed_cat_cols()` to `_get_onehot_col_names()` for clarity
  - No public API changes


## [0.3.4] - 2025-06-22

### Added
- **NEW DEPENDENCY**: Added `statsmodels` (>=0.14.0) for enhanced statistical analysis capabilities
- **More Data Quality Utilities**: Added comprehensive duplicate detection and resolution functions in `data_utils`:
  - **`find_duplicates`**: Intelligent duplicate row detection with detailed analysis:
    - Identifies duplicate rows based on specified columns (single or multiple)
    - Returns complete duplicate records with count information for investigation
    - Automatically excludes rows with NULL values in key columns
    - Perfect for data quality assessment and duplicate investigation workflows
    - Essential for ML preprocessing to identify problematic records before model training
  - **`deduplicate_by_rank`**: Smart duplicate resolution by keeping best-ranked records:
    - Intelligent deduplication based on ranking criteria (date, score, priority, etc.)
    - Flexible ascending/descending sort order (keep latest/earliest, highest/lowest scores)
    - Advanced tiebreaker system: prefers records with non-missing values in specified columns
    - Support for single or multiple ID columns (composite keys like customer_id + product_id)
    - Comprehensive input validation and error handling for production use
    - Optional verbose mode with detailed progress reporting and statistics
    - Business-focused design for real-world scenarios like customer master data cleanup
  - **Complete Duplicate Management Workflow**: Together, these functions provide a systematic "Discover → Investigate → Resolve" approach:
    - Use `is_primary_key` to discover the existance of duplication issues
    - Use `find_duplicates` to analyze duplicate patterns
    - Use `deduplicate_by_rank` to intelligently resolve duplicates with business logic
    - Seamless integration for comprehensive data quality management in ML pipelines
  - **Comprehensive Testing and Documentation**: Added extensive test coverage covering edge cases, business scenarios, error handling, and verbose output validation

- **NEW**: Statistical threshold calculation utilities in `stats_utils`:
  - **`calculate_threshold_stats`**: Calculate statistics and thresholds for numeric data:
    - Supports multiple threshold calculation methods:
      - Standard deviation based (`mean + n*std`)
      - IQR based (`Q3 + 1.5*IQR`)
      - Percentile based (95th percentile)
    - Handles different input types (list, numpy array, pandas Series)
    - Optional visualization with histogram and threshold markers
    - Comprehensive error handling and empty input detection
  - **`calculate_group_thresholds`**: Calculate thresholds for grouped data:
    - Applies threshold calculations per group
    - Configurable threshold methods and parameters
    - Supports minimum group size validation
    - Visualization control for first group analysis
    - Informative warnings for empty/small groups
  - Added comprehensive test coverage for both functions:
    - Input type handling
    - Different statistical distributions
    - Edge cases (empty data, single value)
    - Visualization control
    - Group size validation

### Improved
- **Enhanced Statistical Analysis**: Added Welch ANOVA implementation in `plot_box_scatter`:
  - Good for data with unequal variance
  - Updated the stats methods comparison table in the demo

- **Major UX Enhancement**: Redesigned parameter intelligent configuration in `plot_box_scatter` and `plot_stacked_bar` for intuitive, intent-driven usage:
  
  **Three simplified usage scenarios:**
  
  1. **Plot only (default)**: 
     ```python
     fig, ax = plot_box_scatter(data=df, x='category', y='value')
     ```
     No statistical tests performed - just creates the visualization.
  
  2. **Plot with statistical annotation**:
     ```python
     fig, ax = plot_box_scatter(data=df, x='category', y='value', stat_test="anova")
     # OR
     fig, ax = plot_stacked_bar(data=df, x='dept', y='level', stat_test="chi2") 
     ```
     Automatically shows test results on plot. Uses intelligent defaults (anova/chi2) when `show_stat_test=True`.
  
  3. **Access statistical results**:
     ```python
     fig, ax, results = plot_box_scatter(..., stat_test="anova", return_stats=True)
     # OR
     results = plot_box_scatter(..., stats_only=True)  # No plotting
     ```
     Returns statistical data for further analysis.
  
  **Breaking change**: Removed `stat_summary` parameter - summary statistics now automatically included when tests are computed.
  
  **Design philosophy**: Eliminates parameter confusion by supporting common use cases with minimal manual configuration.

- **Enhanced stratification optimization** in `optimize_stratification_strategy`:
  - **NEW**: Added `include_random_baseline` parameter (default=True) to include random 50/50 group assignment as a baseline comparison
  - Allows users to validate whether any stratification strategy actually performs better than random chance
  - Provides scientific rigor by establishing a proper baseline for strategy evaluation
  - Enhanced error handling with cleaner user feedback and reduced redundant warnings



## [0.3.3] - 2025-06-15

### Added
- **NEW MODULE**: Statistical utilities (`mlarena.utils.stats_utils`) for A/B testing and experimental design:
  - **`compare_groups`** - Statistical comparison of groups across multiple variables:
    - Automatic test selection (ANOVA for numeric, Chi-square for categorical variables)
    - Effect size calculation and significance testing with configurable alpha threshold
    - Weighted scoring system for prioritizing important variables in composite analysis
    - Optional visualization integration with `plot_box_scatter` and `plot_stacked_bar`
    - Returns weighted effect size sum and detailed summary DataFrame with test results
    - Essential for A/B testing validation and stratification quality assessment
  - **`add_stratified_groups`** - Create balanced experimental groups via stratification:
    - Maintains distribution of key characteristics across groups using sklearn's stratified splitting
    - Supports single or multiple column stratification with automatic column combination
    - Customizable group labels (numeric, string) and column naming for flexibility
    - Reproducible results with random seed control for experiment consistency
    - Graceful failure handling with informative warnings when stratification is impossible
    - Perfect for creating balanced control/treatment groups in A/B testing scenarios
  - **`optimize_stratification_strategy`** - Automated stratification strategy selection:
    - Tests multiple combinations of stratification variables automatically (up to `max_combinations`)
    - Composite scoring system balancing effect sizes with significance count penalties
    - Configurable `significance_penalty` parameter for different experiment requirements:
      - 0.0 for pure effect size optimization (academic research)
      - 0.2 for balanced approach (recommended for business use cases)
      - 0.5+ for strict balance requirements (regulatory/high-stakes experiments)
    - Returns comprehensive results with rankings, detailed metrics, and best strategy recommendation
    - **NEW**: Summary DataFrame for easy performance comparison and analysis of all tested strategies
    - Intelligent failure detection to skip strategies that don't create multiple groups
    - Supports weighted target metrics for business-critical variable prioritization
- **Comprehensive testing suite** for stats_utils module:
  - Function-specific test: classes covering all edge cases and functionality:
    - `TestCompareGroups`: Basic functionality, weights, missing data, visualization, alpha thresholds
    - `TestAddStratifiedGroups`: Single/multiple column stratification, custom labels, error handling, reproducibility
    - `TestOptimizeStratificationStrategy`: Optimization logic, max combinations, composite scoring, custom penalties
  - Integration tests: demonstrating complete A/B testing workflows
  - Realistic test: data with proper statistical properties to avoid scipy warnings
  - Edge case handling: including stratification failures and empty candidate lists

## Changed
- Statistical Testing Updates for `plot_stacked_bar`:
  - Replaced Fisher's exact test with G-test of independence (likelihood ratio test)
  - G-test provides more flexibility by working with any contingency table size

## [0.3.2] - 2025-06-10

### Added
- **Major Enhancement**: Statistical testing capabilities to plotting functions:
  - **`plot_box_scatter`** - Statistical tests for continuous outcomes across categorical groups:
    - Added support for "anova" (One-way ANOVA with η² effect size) and "kruskal" (Kruskal-Wallis with ε² effect size)
    - Automatic validation requiring at least 2 groups for testing
    - Returns descriptive statistics (count, mean, median, std) per category
  - **`plot_stacked_bar`** - Statistical tests for categorical associations:
    - Added support for "chi2" (Chi-square test with Cramér's V effect size) and "fisher" (Fisher's exact test for 2×2 tables)
    - Automatic validation ensuring Fisher's test only used with 2×2 tables
    - Returns contingency tables with totals, percentage tables, and sample size information
  - **Common features across both functions**:
    - `stat_summary` parameter: Returns relevant statistical summaries (renamed from `return_summary` for consistency)
    - `stat_test` parameter: Performs statistical tests with standardized lowercase method names
    - `stats_only` parameter: Skip plotting entirely for analysis workflows - perfect for Jupyter notebooks
    - `show_stat_test` parameter: Display test results as annotations on plots with professional formatting
      - Scientific p-value conventions (p < 0.001, p < 0.01, p < 0.05, exact values for p ≥ 0.05)
      - Customizable positioning (`stat_annotation_pos`), font size, and background styling
      - Publication-ready annotations with proper test names and effect sizes
    - Enhanced return structure: Unified `results` dictionary with optional `summary_table` and `stat_test` outputs
    - Maintains full backward compatibility for existing function calls

### Changed
- **Breaking Change**: Renamed `return_summary` parameter to `stat_summary` in `plot_box_scatter`:
  - Provides consistent naming convention with other stat-related parameters
  - Creates intuitive "stat" prefix pattern: `stat_summary`, `stat_test`, `stats_only`
  - Updated all documentation and examples to reflect new parameter name
- Enhanced statistical analysis robustness:
  - Added comprehensive input validation and warning messages
  - Improved error handling for edge cases (insufficient groups, missing data)

### Improved
- Optimized `plot_box_scatter` performance and code organization:
  - Moved statistical calculations before plotting code for `stats_only` efficiency
  - Reorganized function structure with early returns for better flow
  - Enhanced parameter validation with clear error messages
  - Improved documentation with comprehensive parameter descriptions and usage examples

## [0.3.1] - 2025-06-03

### Added
- Enhanced plotting utilities:
  - Added `plot_stacked_bar` function for visualizing categorical distributions
    - Supports percentage and count-based visualization
    - Includes custom labeling and color palette options
    - Features configurable transparency with `bar_alpha` parameter
    - Provides consistent styling with other plotting functions
- Enhanced data utility functions for DataFrame filtering:
  - Added `filter_rows_by_substring` function for filtering DataFrame rows based on substring matches in specified columns
    - Supports case-sensitive and case-insensitive matching (default: case-insensitive)
    - Handles NaN values gracefully by converting to strings
    - Includes comprehensive error handling for non-existent columns
    - Ideal for real-world data cleaning tasks like transaction categorization
  - Added `filter_columns_by_substring` function for filtering DataFrame columns based on naming patterns
    - Supports case-sensitive and case-insensitive matching (default: case-insensitive)  
    - Handles non-string column names safely
    - Returns empty DataFrame with preserved index when no columns match
    - Perfect for selecting related columns by naming conventions (e.g., all "price_*" columns)
  - Added comprehensive test coverage with realistic business scenarios
    - Transaction data filtering examples demonstrating practical use cases
    - Edge case handling and error condition testing
    - Integration with existing test suite

### Changed
- Standardized parameter naming across data utility functions for consistency:
  - Renamed `strict` parameter to `case_sensitive` in `select_existing_cols` function
  - All filtering functions now use consistent `case_sensitive` parameter naming
  - Improves API consistency and user experience across the module
  - Updated function signatures, docstrings, and examples to reflect the change

### Improved
- Enhanced test organization and reliability:
  - Added pytest markers to `test_io_utils.py` for better test categorization
    - Added `@pytest.mark.file_io` markers to all file I/O operations
    - Usage: `pytest -m "not file_io"` to skip file operations during development if preferred
  - Added information regarding anti-virus software compatibility considerations in I/O tests
  - Improved test maintainability and developer experience

## [0.3.0] - 2025-05-30

### ⚠️ Breaking Changes
- **Renamed ML_PIPELINE to MLPipeline** to follow Python naming conventions (PEP 8):
  - The old `ML_PIPELINE` class name has been renamed to `MLPipeline`
  - The old name is now deprecated but still available for backward compatibility
  - Users will see deprecation warnings when using `ML_PIPELINE` with instructions to migrate
  - See [upgrading.md](docs/upgrading.md) for migration instructions
  - Reasoning: Class names should use CapWords (PascalCase) convention per PEP 8
  - Migration Timeline
    - Current version: `ML_PIPELINE` deprecated but functional with warnings
    - From v0.4.0: `ML_PIPELINE` support will be removed
    - Recommended action: Replace `ML_PIPELINE` with `MLPipeline`

### Added
- Enhanced SHAP visualization controls in `explain_model` method:
  - Added `max_features` parameter (default=20) to control how many features are displayed in SHAP plots
  - Added `group_remaining_features` parameter (default=True) to control whether remaining features are grouped together
    - When True: shows collective impact of all remaining features beyond `max_features`
    - When False: excludes remaining features for cleaner display
    - Note: Only applies to beeswarm plots; ignored for legacy summary plots
  - Improved plot type naming for clarity:
    - `"interactive"` → `"beeswarm"` (uses modern `shap.plots.beeswarm()`)
    - `"static"` → `"summary"` (uses legacy `shap.summary_plot()`)
    - `"auto"` remains unchanged (tries beeswarm first, falls back to summary)
  - Parameter names matching official SHAP documentation
  - Provides granular control over SHAP visualization presentation and feature focus

## [0.2.10] - 2025-05-25

### Added
- Added intelligent feature name sanitization to `PreProcessor`:
  - New `sanitize_feature_names` parameter (default=True) automatically converts problematic special characters in categorical feature names into ML-pipeline-friendly alternatives
  - Smart semantic replacements preserve important meaning:
    - `+` → `_plus` (range indicators like "60+")
    - `%` → `_pct` (percentages like "50%")
    - `<`, `>`, `=` → `_lt_`, `_gt_`, `_eq_` (comparisons like "X=Y" → "X_eq_Y")
  - Clean separator handling for better readability:
    - `&`, `|`, `/`, `*`, `-` → `_` (connectors like "A&B" → "A_B")
  - Comprehensive cleanup with regex fallback for any remaining special characters
  - Prevents common production failures by converts problematic characters to safe alternatives.
  - Added comprehensive test coverage for sanitization functionality
  - Added demo for user experimentation

### Improved
- Enhanced I/O utility functions in `io_utils`:
  - Improved parameter naming for better clarity and consistency:
    - In `save_object`: Changed `path` to `directory` and `filename` to `basename`
    - In `load_object`: Changed `file_path` to `filepath`
  - Fixed variable name bug in the `save_object` function
  - Enhanced internal variable naming with `final_filepath` for better code readability
  - Updated docstrings to clearly indicate return value compatibility between functions
  - Strengthened conceptual connection between `save_object` and `load_object`

### Documentation
- Added example notebook `3.utils_io.ipynb` demonstrating I/O utilities:
  - Examples showing how to save and load different types of objects:
    - Python dictionaries using pickle backend
    - Pandas DataFrames using joblib backend with compression
    - Complete ML_PIPELINE instances for model persistence
  - Data integrity verification after loading objects

## [0.2.9] - 2025-05-19

### Added
- Enhanced `plot_box_scatter` function with better error handling
  - Added warning when `point_hue` column is not found in DataFrame
  - Added graceful fallback to single-color plot when `point_hue` is missing
- Added new tests for `plot_box_scatter`
  - Test for warning when point_hue column is missing
  - Test for fallback to single-color behavior
  - Test for correct color assignment with valid point_hue
- Added `n_top_features` parameter to `filter_feature_selection`
  - Allows selecting top N features based on mutual information scores
  - Applies after basic filtering (missing values and unique values)
  - Provides alternative to threshold-based selection
  - Includes warning when requested features exceed available features

### Fixed
- Removed redundant `subplots_adjust` call in `plot_metric_event_over_time`
  - Eliminated layout warnings by relying on `constrained_layout`
  - Improved consistency with other plotting functions
  - Better compatibility with matplotlib's automatic layout management


## [0.2.8] - 2025-05-17

### Added
- Enhanced data utility functions:
  - Added `print_schema_alphabetically` function to display DataFrame schemas in sorted order
  - Added `is_primary_key` function to verify if column(s) can serve as a primary key
    - Supports both single column and composite key validation
    - Provides detailed feedback about missing values and uniqueness
    - Practical approach to handle real-world data with missing values
  - Added `select_existing_cols` function for safe column selection
    - Supports both case-sensitive and case-insensitive matching
    - Provides verbose mode for debugging column selection
    - Handles both single column and list inputs
  - Enhanced `value_counts_with_pct` function:
    - Added support for analyzing multiple columns (value combinations)
  - Improved `drop_fully_null_cols` function:
    - Added `verbose` parameter (default=False) to control output messaging
    - Better aligned with common data science practices for optional verbosity
  - Added comprehensive test coverage for all data utility functions
  - Updated example notebook with demonstrations of new functions
- Enhanced plotting utilities:
  - Optimized `plot_box_scatter` performance with `point_hue`
    - Significantly improved computational efficiency by plotting points by hue value
    - Reduced redundant scatter operations and memory usage
    - Enhanced label formatting and positioning
  - Standardized layout management across all plotting functions using `constrained_layout`
    - Improved handling of complex layouts with multiple subplots, colorbars, and legends
    - Better automatic adjustment of spacing between plot elements
    - More robust handling of rotated labels and varying font sizes
  - Added some test coverage for plotting utilities in pytest
- [EXPERIMENTAL] Added I/O utility functions in `io_utils`:
  - Added `save_object` and `load_object` for flexible object serialization
  - Supports both pickle and joblib backends with automatic defaults
  - Robust safety measures:
    - Validates backend selection ('pickle' or 'joblib')
    - Ensures file extension matches the chosen backend
    - Verifies joblib availability before use
    - Validates file existence before loading
    - Creates directories safely if they don't exist
  - Features include:
    - Date-based versioning in filenames
    - Automatic directory creation
    - Optional compression for joblib backend
    - Backward compatibility options via pickle protocol selection
  - Added extensive test coverage with safety considerations:
    - Tests for all error conditions
    - Validation of data integrity after save/load
    - Safe cleanup of test files
    - Windows-compatible file handling


### Changed
- Standardized function naming conventions in data utilities:
  - Adopted "cols" instead of "columns" for consistency and clarity
  - Rationale:
    - Reduces potential naming collisions 
    - More concise while maintaining clarity
    - Aligns with common data science community conventions
  - Updated functions:
    - `clean_dollar_cols`
    - `transform_date_cols`
    - `drop_fully_null_cols`
  - Unchanged functions (already following convention):
    - `value_counts_with_pct`
    - `print_schema_alphabetically`
    - `is_primary_key`
- Updated corresponding test files and documentation to reflect new naming convention


## [0.2.7] - 2025-05-14

### Added
- Added progress bar display during hyperparameter optimization in `tune` method
- Added early stopping functionality to the `tune` method to stop optimization when no improvement is seen
- Simplified pruning mechanism to use only MedianPruner for clearer functionality

### Changed
- Removed `patience` parameter in favor of `early_stopping` for more intuitive optimization control
- Default `early_stopping` set to 50 trials


## [0.2.6] - 2025-05-13

### Added / Improved
- Methodology updates:
  - Updated `threshold_anlaysis` method to use bootstrap as the default method for more robust result
- Utility enhancements:
  - Added `drop_fully_null_columns` utility function to handle DataFrame display issues in Databricks
  - Added comprehensive test coverage for the new utility function
- Documentation improvements:
  - Updated metrics and plots summary tables in demo notebooks for both classification and regression tasks
- Visualization enhancements:
  - Improved legend positioning in classification metric plots to avoid overlap with threshold lines


## [0.2.5] - 2025-05-10

### Added
- Enhanced classification metrics visualization:
  - Added confusion matrix to complement existing metrics vs threshold and ROC curve plots
  - Implemented new layout with metrics vs threshold at top, ROC curve and confusion matrix at bottom
  - Color highlighting in confusion matrix to highlight True Positives and True Negatives
- Enhanced SHAP visualization reliability:
  - Updated SHAP plot implementation to use modern beeswarm with legacy fallback
  - Fixed NumPy random generator warnings while maintaining compatibility

### Changed
- Improved metrics reporting organization and readability:
  - Regression metrics now grouped into three logical sections:
    - Error Metrics (RMSE, MAE, NRMSE variants, MAPE, SMAPE)
    - Goodness of Fit (R², Adjusted R²)
    - Improvement over Baseline (vs mean, vs median)
  - Classification metrics reorganized into three sections:
    - Evaluation Parameters (threshold, beta)
    - Core Performance Metrics (accuracy, AUC, precision, recall, F-scores)
    - Prediction Distribution (positive rate, base rate)
- Consolidated color scheme across all visualizations:
  - Standardized color constants based on matplotlib's default color cycle   
    (MPL_BLUE, MPL_RED, MPL_ORANGE, MPL_GREEN, MPL_GRAY)
  - Updated regression plots to use consistent colors
- Enhanced `plot_metric_event_over_time` function for better usability:
  - Simplified metrics parameter to accept either a single string or list of strings
  - rename `metrics` parameter to be y 
  - Standardized color handling using matplotlib's default color cycle

## [0.2.4] - 2025-05-06

### Added
- Added log_loss as optimization metric in tune function
  - Supports minimization of log_loss with proper variance penalty
  - Maintains consistent visualization where red indicates better performance

### Changed
- Enhanced `plot_metric_event_over_time` function for better event label handling
  - Fixed event label positioning to ensure visibility with dual axes
  - Improved label placement using axes fraction coordinates
  - Better support for different data scales between metrics
  - Ensured event labels always appear on top of plot elements
- Enhanced regression metrics in evaluation and tuning:
  - Renamed metrics for clarity:
    - `nrmse` → `nrmse_mean` (RMSE normalized by mean)
    - `rmse_improvement` → `rmse_improvement_over_mean`
  - Added new normalization variants for RMSE:
    - `nrmse_std`: RMSE normalized by standard deviation
    - `nrmse_iqr`: RMSE normalized by interquartile range
  - Added new error metrics:
    - `mae`: Mean Absolute Error
    - `median_ae`: Median Absolute Error
    - `smape`: Symmetric Mean Absolute Percentage Error
    - `rmse_improvement_over_median`: RMSE improvement over median baseline
  - Improved MAPE calculation:
    - Now handles zero values in target variable
    - Returns nan when all target values are zero
    - Clearly indicates when zeros are excluded from calculation
  - Updated tune function to support new metrics:
    - Added support for `nrmse_iqr`, `nrmse_std`, `mae`, `smape` as optimization targets
    - All regression metrics properly handled as minimization objectives

### Documentation
- Enhanced example notebook (3.utils_plot.ipynb)
  - Added explanations for each plotting utility function
  - Improved clarity and understanding of function purposes and use cases


## [0.2.3] - 2025-05-04

### Added
- Enhanced `threshold_analysis` function with bootstrap resampling capabilities
  - Added bootstrap method as alternative to cross-validation for more robust threshold estimation
  - Introduced separate `cv_splits` and `bootstrap_iterations` parameters for better method control
  - Returns 95% confidence intervals when using bootstrap method
  - Maintains backward compatibility with existing cross-validation implementation
  - Default values optimized for each method (5 splits for CV, 100 iterations for bootstrap)

### Changed
- Renamed `plot_medical_timeseries` to `plot_metric_event_over_time` for more generic naming
  - Updated function to be domain-agnostic while preserving original functionality
  - Renamed parameters from domain-specific terms (e.g., `treatment_dates` to `event_dates`)
  - Improved event label placement and readability across different scales
  - Added customization parameters for event styling:
    - `event_line_color`, `event_line_style`, `event_line_alpha` for vertical marker lines
    - `event_label_color`, `event_label_fontsize` for label text appearance
    - `event_label_y_pos`, `event_label_x_offset` for precise label positioning
    - `event_label_background` to toggle white background behind labels
  - Fixed label positioning to work correctly with different data scales and ranges
  - Ensured event labels remain visible regardless of metric scales
  - Implemented adaptive x-axis formatting based on data timespan:
    - Automatically selects appropriate date format (hourly/daily/monthly/yearly)
    - Adjusts tick frequency for optimal readability
    - Uses proportional padding instead of fixed padding for better display
    - Provide detailed documentation of format selection thresholds


## [0.2.2] - 2025-05-03

### Added
- Added `plot_distribution_over_time` function for visualizing continuous variable distributions over time
  - Implements boxplots with scatter overlay visualization to display both central tendency and dispersion
  - Supports flexible time frequencies (minutes to years) with automatic formatting
  - Allows coloring points by category with the `point_hue` parameter for pattern identification
  - Ensures chronological ordering for accurate trend visualization
  - Provides optional summary statistics (count, mean, median, std)
  - Uses helper functions `_get_date_format_for_freq` and `_get_label_for_freq` for code reusability
  - Maintains consistent parameter naming with matplotlib/seaborn
- Enhanced `plot_box_scatter` function with point coloring capabilities
  - Added `point_hue` parameter to color points by categorical or numerical variables
  - Maintained backward compatibility with single-color visualization
- Enhanced `transform_date_cols` function with improved usability
  - Added flexible input handling for single or multiple columns
  - Implemented format customization with standard Python strftime directives
  - Added smart case handling for month abbreviations

### Changed
- Improved code quality and documentation:
  - Standardized docstring format across all functions using numpy/scipy style, with consistent parameter descriptions and return value documentation
  - Added proper type annotations to all function parameters and return values, following Python typing conventions
- Standardized parameter naming in visualization functions
  - Renamed parameters from "dot" to "point" for consistency with matplotlib/seaborn conventions (e.g., `dot_size` → `point_size`, `dot_alpha` → `point_alpha`)
  - Renamed `boxplot_scatter_overlay` to `plot_box_scatter` to follow a consistent naming pattern with other functions like `plot_distribution_over_time`
  - Renamed `date_col` to `x` in `plot_medical_timeseries` for consistency with other time-series functions
  - Reordered parameters to group related options together, improving readability and usability
  - Improved API consistency across all plotting functions for better usability


### Documentation
- Added example notebooks demonstrating new functionality
  - `3.utils_plot.ipynb`: Examples of enhanced plotting capabilities including time-based distributions with single-color and hue-based visualizations
  - `3.utils_data.ipynb`: Demonstrations of data utility functions and their applications


## [0.2.1] - 2025-04-30

### Added
- Customizable metric selection in `tune` function
  - Added `tune_metric` parameter to specify which metric to optimize
  - Defaults to 'auc' for classification and 'rmse' for regression
  - Supports multiple metrics:
    - Classification: 'auc', 'f1', 'accuracy'
    - Regression: 'rmse', 'nrmse', 'mape'
  - Maintains all other metrics in results for reference
- Auto-detection of task type (classification/regression) in `tune` function
  - Automatically detects whether the algorithm is a classifier or regressor based on its capabilities
  - Maintains backward compatibility by allowing manual task specification
- Enhanced `boxplot_scatter_overlay` function
  - Added `return_summary` parameter to optionally return summary statistics
  - Returns DataFrame with count, mean, median, and standard deviation per category
  - Maintains backward compatibility with default return of figure and axis objects
- Added time granularity control to `plot_stacked_bar_over_time`
  - New `freq` parameter to specify time aggregation frequency
  - Supports multiple time frequencies:
    - 'm' for minutes
    - 'h' for hours
    - 'D' for days
    - 'ME'/'MS' for month end/start
    - 'YE'/'YS' for year end/start
  - Automatic date formatting based on selected frequency
  - Default frequency set to 'ME' (month end)
- Improved plotting utilities consistency
  - Added descriptive default titles to all plotting functions
  - Added customizable xlabel and ylabel parameters to all plotting functions
  - Removed hardcoded styling elements to align with matplotlib practices
  - Enhanced documentation for all plotting functions
- Added some data utility functions for common data manipulation tasks
  - `clean_dollar_cols`: Clean dollar amount columns by removing '$' and commas
  - `value_counts_with_pct`: Calculate value counts with percentages
  - `transform_date_cols`: Convert string dates to datetime format
  - Added tests for data utility functions

## [0.2.0] - 2025-04-26

## Added
- Switched hyperparameter tuning framework from `hyperopt` to `Optuna`
  - Support for parallel coordinate plots with consistent colorscales (red for higher score)
  - Implemented patient pruning for early stopping in hyperparameter search
  - Utilize n_startup_trials to delay pruning until sufficient baseline trials are completed
  - Added disable_optuna_logging parameter to control Optuna's verbosity
  - Note that `hyperopt` will be [removed from the Databricks DBR ML Runtime](https://docs.databricks.com/aws/en/machine-learning/automl-hyperparam-tuning/hyperopt-concepts#:~:text=The%20open%2Dsource%20version%20of,Hyperopt%20distributed%20hyperparameter%20tuning%20functionality.)
- Add `plot_medical_timeseries` function to plot_utils
  - Support 1-2 metrics with medical standard colors (black/red)
  - Support treatment markers and min/max annotations
  - Display alternating year backgrounds
- Add `plot_stacked_bar_over_time` function to plot_utils
  - Display time-based categorical distributions
  - Support percentage and count visualization
  - Include custom color palettes and label mapping
  

## [0.1.9] - 2025-04-19

## Added
- Doc: Add example notebook `3.utils_plot.ipynb` demonstrating plot utilities
- Doc: Add `4.ml_discussions.ipynb` explaining MLflow integration challenges and solutions for Pandas category dtype.
- Add model signature to `_log_model` method, improving MLflow logging in both `evaluate` and `tune` methods

## Fixed
- update naming of `boxplot_scatter_overlay` parameters to be consistent with seaborn and matplotlib style
- Add automatic type conversion for pandas category and integer columns in MLflow models
- Improve MLflow model loading compatibility with proper handling of pandas category dtypes
- Fix SHAP visualization warnings by using explicit random number generator


## [0.1.8] - 2025-04-14

### Added
- Add MLflow model logging functionality:
  - Add `_log_model` method to ML_PIPELINE class
  - Add optional `log_model` parameter to `evaluate` method
  - Add optional `log_best_model` parameter to `tune` method
  - Return model logging info in evaluation results when logging enabled
  - Update basic and advanced usage examples to demonstrate MLflow integration
- Add utility functions:
  - New utils module with initial plotting utilities (`boxplot_scatter_overlay`)
  - Modular structure for utility functions with clean import paths

### Fixed
- Handle SHAP visualization errors in tests/test_pipeline.py
- Add testing for all feature types in test/test_preprocessor
- Leverage `drop` parameter and "if_binary" option in sklearn OneHotEncoder rather than rewrite the logic

## [0.1.7] - 2025-04-08

### Added
- New `drop_first` (boolean) parameter in PreProcessor to fine tune one-hot encoding
- Intelligent handling of binary vs multi-category features in one-hot encoding
  - Binary features always use `drop="first"` 
  - Multi-category features behavior controlled by the `drop_first` parameter
- Update get_transformed_cat_cols to handle dropped categories and ColumnTransformer

### Fixed
- Replace fit with fit_transform to leverage TargetEncoder's cross-fitting ability

## [0.1.6] - 2025-04-03

### Fixed
- The `tune` methods only need to produce comprehensive reports automatically for the best run

## [0.1.5] - 2025-04-02

### Changed
- Updated core dependencies for better compatibility with Databricks ML Runtime 15.2
- Dynamic package versioning 

## [0.1.4] - 2025-03-30

### Changed
- Improved documentation clarity
  - Updated Python version badge to explicitly show supported versions (3.10, 3.11, 3.12)

### Fixed
- Fixed PyPI badge reliability by switching to badge.fury.io

## [0.1.3] - 2025-03-30

### Changed
- Updated README.md with improved documentation and images
- Updated PyPI badge to use shields.io for better reliability

## [0.1.2] - 2025-03-29

### Added
- Added pytest-cov for code coverage reporting
- Added comprehensive test assertions for pipeline evaluation results

### Changed
- Improved test structure with proper assertions instead of return statements
- Added warning filters in pytest.ini to suppress third-party deprecation warnings
- Improved code formatting with black (line length set to 88)

## [0.1.1] - 2025-03-29

### Fixed
- Added `setuptools` as a dependency to fix compatibility issues with hyperopt's ATPE module
- This fix is particularly important for Python 3.12+ users where setuptools is not automatically installed

## [0.1.0] - 2025-03-27

### Added
- Initial release of MLArena
- `PreProcessor` class for data preprocessing
  - Filter Feature Selection
  - Categorical encoding (OneHot, Target)
  - Recommendation of encoding strategy
  - Plot to compare target encoding smoothing parameters
  - Numeric scaling
  - Missing value imputation
- `ML_PIPELINE` class for machine learning workflow
  - Algorithm agnostic model wrapper
  - Support both classification (binary) and regression algorithms
  - Model training and scoring
  - Model global and local explanation
  - Model evaluation with comprehensive reporting and plots
  - Iterative hyperparameter tuning with diagnostic plot
  - Threshold analysis and optimization for classification models
- Comprehensive documentation
  - Installation guide
  - Usage guide
  - API reference
  - Examples
  - Contributing guidelines
- Test suite with pytest
- Development tools configuration
  - black for code formatting
  - flake8 for linting
  - isort for import sorting
  - mypy for type checking

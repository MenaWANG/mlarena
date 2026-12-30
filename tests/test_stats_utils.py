import warnings
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from mlarena.utils.plot_utils import _scatter_opacity
from mlarena.utils.stats_utils import (
    add_stratified_groups,
    calculate_group_thresholds,
    calculate_threshold_stats,
    compare_groups,
    mde_numeric,
    mde_proportion,
    numeric_effectsize,
    optimize_stratification_strategy,
    power_analysis_numeric,
    power_analysis_proportion,
    sample_size_numeric,
    sample_size_proportion,
    stratified_sample,
)


class TestCompareGroups:
    """Test the compare_groups function."""

    def test_basic_functionality(self):
        """Test basic functionality with mixed data types."""
        # Create test data
        df = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "A", "B"] * 5,
                "numeric_var": np.random.normal(100, 15, 30),
                "categorical_var": ["X", "Y"] * 15,
                "another_numeric": np.random.normal(50, 10, 30),
            }
        )

        # Test function execution
        effect_size_sum, summary_df = compare_groups(
            df, "group", ["numeric_var", "categorical_var", "another_numeric"]
        )

        # Basic checks
        assert isinstance(effect_size_sum, (int, float))
        assert isinstance(summary_df, pd.DataFrame)
        assert len(summary_df) == 3  # Three target variables

        # Check summary DataFrame structure
        expected_cols = [
            "grouping_col",
            "target_var",
            "stat_test",
            "p_value",
            "effect_size",
            "is_significant",
            "weight",
        ]
        assert all(col in summary_df.columns for col in expected_cols)

        # Check grouping column is preserved correctly
        assert all(summary_df["grouping_col"] == "group")

        # Check target variables are recorded correctly
        assert set(summary_df["target_var"]) == {
            "numeric_var",
            "categorical_var",
            "another_numeric",
        }

    def test_weights_functionality(self):
        """Test weighted effect size calculation."""
        np.random.seed(42)  # For reproducible test
        df = pd.DataFrame(
            {
                "group": ["A", "B"] * 20,
                "var1": np.concatenate(
                    [
                        np.random.normal(10, 2, 20),  # Group A: mean=10, std=2
                        np.random.normal(12, 2, 20),  # Group B: mean=12, std=2
                    ]
                ),
                "var2": np.concatenate(
                    [
                        np.random.normal(50, 5, 20),  # Group A: mean=50, std=5
                        np.random.normal(55, 5, 20),  # Group B: mean=55, std=5
                    ]
                ),
            }
        )

        weights = {"var1": 2.0, "var2": 0.5}

        effect_size_sum, summary_df = compare_groups(
            df, "group", ["var1", "var2"], weights=weights
        )

        # Check weights are applied correctly
        assert (
            summary_df.loc[summary_df["target_var"] == "var1", "weight"].iloc[0] == 2.0
        )
        assert (
            summary_df.loc[summary_df["target_var"] == "var2", "weight"].iloc[0] == 0.5
        )

    def test_missing_data_handling(self):
        """Test handling of missing data."""
        np.random.seed(123)
        df = pd.DataFrame(
            {
                "group": ["A"] * 10 + ["B"] * 10,
                "var_with_missing": np.concatenate(
                    [
                        [None, None],  # Some missing values
                        np.random.normal(10, 2, 8),  # Group A data
                        [None],  # Missing in group B
                        np.random.normal(15, 2, 9),  # Group B data
                    ]
                ),
            }
        )

        # Should not raise error with missing data
        effect_size_sum, summary_df = compare_groups(df, "group", ["var_with_missing"])

        assert isinstance(effect_size_sum, (int, float))
        assert len(summary_df) == 1

    @patch("mlarena.utils.plot_utils.plot_box_scatter")
    def test_visualization_numeric(self, mock_plot):
        """Test visualization for numeric variables."""
        # Mock the plot function to return expected structure
        mock_plot.return_value = (
            None,
            None,
            {"stat_test": {"method": "anova", "p_value": 0.05, "effect_size": 0.1}},
        )

        np.random.seed(456)
        df = pd.DataFrame(
            {
                "group": ["A", "B"] * 10,
                "numeric_var": np.concatenate(
                    [
                        np.random.normal(100, 10, 10),  # Group A
                        np.random.normal(105, 10, 10),  # Group B
                    ]
                ),
            }
        )

        effect_size_sum, summary_df = compare_groups(
            df, "group", ["numeric_var"], visualize=True
        )

        # Check that plot function was called
        mock_plot.assert_called_once()

    def test_alpha_threshold(self):
        """Test custom alpha threshold."""
        df = pd.DataFrame({"group": ["A", "B"] * 10, "var": np.random.normal(0, 1, 20)})

        # Test with different alpha values
        _, summary_strict = compare_groups(df, "group", ["var"], alpha=0.01)
        _, summary_lenient = compare_groups(df, "group", ["var"], alpha=0.10)

        # Both should have one row for the one variable
        assert len(summary_strict) == 1
        assert len(summary_lenient) == 1


class TestAddStratifiedGroups:
    """Test the add_stratified_groups function."""

    def test_basic_stratification(self):
        """Test basic stratification with single column."""
        df = pd.DataFrame(
            {"category": ["A", "B", "A", "B", "A", "B"] * 10, "value": range(60)}
        )

        result = add_stratified_groups(df, "category")

        # Check structure
        assert "stratified_group" in result.columns
        assert len(result) == len(df)

        # Check that both groups are present
        unique_groups = result["stratified_group"].unique()
        assert len(unique_groups) == 2
        assert set(unique_groups) == {0, 1}

        # Check stratification worked (roughly equal distribution)
        group_counts = result["stratified_group"].value_counts()
        assert abs(group_counts[0] - group_counts[1]) <= 2  # Allow small imbalance

    def test_multiple_column_stratification(self):
        """Test stratification with multiple columns."""
        df = pd.DataFrame(
            {
                "region": ["North", "South"] * 20,
                "segment": ["A", "B"] * 20,
                "value": range(40),
            }
        )

        result = add_stratified_groups(df, ["region", "segment"])

        # Check that groups are created
        assert "stratified_group" in result.columns
        assert len(result["stratified_group"].unique()) == 2

    def test_custom_group_labels(self):
        """Test custom group labels."""
        df = pd.DataFrame({"category": ["A", "B"] * 10, "value": range(20)})

        # Test with string labels
        result = add_stratified_groups(
            df, "category", group_labels=("control", "treatment")
        )
        unique_groups = result["stratified_group"].unique()
        assert set(unique_groups) == {"control", "treatment"}

        # Test with custom numeric labels
        result = add_stratified_groups(df, "category", group_labels=(100, 200))
        unique_groups = result["stratified_group"].unique()
        assert set(unique_groups) == {100, 200}

    def test_custom_group_column_name(self):
        """Test custom group column name."""
        df = pd.DataFrame({"category": ["A", "B"] * 10, "value": range(20)})

        result = add_stratified_groups(df, "category", group_col_name="treatment_group")

        assert "treatment_group" in result.columns
        assert "stratified_group" not in result.columns

    def test_missing_columns_error(self):
        """Test error handling for missing columns."""
        df = pd.DataFrame({"existing_col": [1, 2, 3]})

        with pytest.raises(ValueError, match="not found in DataFrame"):
            add_stratified_groups(df, "non_existent_col")

        with pytest.raises(ValueError, match="not found in DataFrame"):
            add_stratified_groups(df, ["existing_col", "non_existent_col"])

    def test_stratification_failure_warning(self):
        """Test warning when stratification fails."""
        # Create data where stratification will fail (groups with single member)
        df = pd.DataFrame(
            {
                "category": ["A", "B", "C"],  # Each category has only one member
                "value": [1, 2, 3],
            }
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = add_stratified_groups(df, "category")

            # Check that warning was issued
            assert len(w) == 1
            assert "Stratifier 'category' failed:" in str(w[0].message)

            # Check that all rows are assigned to first group
            assert all(result["stratified_group"] == 0)

    def test_random_seed_reproducibility(self):
        """Test that random seed produces reproducible results."""
        df = pd.DataFrame({"category": ["A", "B"] * 20, "value": range(40)})

        result1 = add_stratified_groups(df, "category", random_seed=42)
        result2 = add_stratified_groups(df, "category", random_seed=42)

        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2)


class TestStratifiedSample:
    def test_joint_quotas_and_sampling_by_row_position(self):
        population = pd.DataFrame(
            {
                "region": ["a_b"] * 7 + ["a"] * 4 + ["rare"],
                "tier": ["c"] * 7 + ["b_c"] * 4 + ["c"],
                "row_id": range(12),
            },
            index=[0] * 12,
        )
        with patch("matplotlib.pyplot.show") as show:
            sample, report = stratified_sample(
                population, n=5, stratifiers=["region", "tier"]
            )
            show.assert_not_called()
        repeated_sample, _ = stratified_sample(
            population, n=5, stratifiers=["region", "tier"]
        )
        pd.testing.assert_frame_equal(sample, repeated_sample)
        pd.testing.assert_frame_equal(sample, population.iloc[sample["row_id"]])
        assert len(sample) == sample["row_id"].nunique() == 5
        assert sample["row_id"].is_monotonic_increasing

        strata = report["strata"]
        assert strata["population_n"].tolist() == [7, 4, 1]
        assert strata["planned_n"].tolist() == [3, 2, 0]
        assert strata["sample_n"].tolist() == [3, 2, 0]
        assert strata["covered"].tolist() == [True, True, False]
        assert strata["delta_pp"].tolist() == pytest.approx(
            [60 - 700 / 12, 40 - 400 / 12, -100 / 12]
        )
        assert report["measures"].empty
        assert report["figures"] == {}
        assert report["figure"] is None

    def test_missing_levels_and_measure_differences(self):
        population = pd.DataFrame(
            {
                "region": pd.Categorical(
                    ["East", "East", "East", None, None], categories=["East", "Unused"]
                ),
                "spend": pd.Series([10, 30, 50, 80, pd.NA], dtype="Float64"),
                "converted": pd.Series(
                    [True, False, False, pd.NA, True], dtype="boolean"
                ),
            }
        )
        sample, report = stratified_sample(
            population, n=2, stratifiers="region", key_measures=["spend", "converted"]
        )
        assert report["strata"]["planned_n"].tolist() == [1, 1]
        margins = report["stratifiers"]
        assert margins.loc[margins["level"].isna(), "sample_pct"].item() == 50
        assert margins["population_n"].sum() == 5

        measures = report["measures"]
        spend = measures[measures["measure"] == "spend"].set_index("statistic")
        assert spend["population_value"].to_dict() == pytest.approx(
            {"mean": 42.5, "p25": 25, "median": 40, "p75": 57.5}
        )
        assert spend.loc["mean", "sample_value"] == sample["spend"].mean()
        assert spend.loc["mean", "difference"] == sample["spend"].mean() - 42.5
        converted = measures[measures["measure"] == "converted"]
        assert set(converted["statistic"]) == {"pct"}
        assert set(converted["difference_unit"]) == {"pp"}
        assert converted.loc[converted["level"].isna(), "population_value"].item() == 20
        assert converted["sample_value"].sum() == 100

    def test_quota_ties_follow_first_appearance(self):
        population = pd.DataFrame({"population_n": ["B", "A"]})
        sample, report = stratified_sample(
            population, n=np.uint64(1), stratifiers="population_n"
        )
        assert sample["population_n"].tolist() == ["B"]
        assert report["strata"]["stratifier:population_n"].tolist() == ["B", "A"]
        assert report["strata"]["sample_n"].tolist() == [1, 0]

    def test_visualize_shows_and_returns_figures(self):
        population = pd.DataFrame(
            {
                "region": ["East", "West", "East", None],
                "spend": [2, 3, 4, 5],
                "converted": [False, True, False, True],
            }
        )
        subplots = plt.subplots

        def make_subplots(*args, **kwargs):
            assert not plt.isinteractive()
            return subplots(*args, **kwargs)

        open_figures = set(plt.get_fignums())
        with (
            plt.ion(),
            patch("matplotlib.pyplot.show") as show,
            patch("matplotlib.pyplot.subplots", side_effect=make_subplots),
        ):
            _, report = stratified_sample(
                population,
                n=3,
                stratifiers="region",
                key_measures=["spend", "converted"],
                visualize=True,
            )
            assert plt.isinteractive()
        figures = report["figures"]
        try:
            assert set(figures) == {
                "stratifier:region",
                "measure:spend",
                "measure:converted",
            }
            show.assert_called_once_with()
            combined = report["figure"]
            assert set(plt.get_fignums()) - open_figures == {combined.number}
            combined.canvas.draw()
            region, spend, converted = combined.axes
            assert region.bbox.y0 == pytest.approx(spend.bbox.y0)
            assert region.bbox.x0 == pytest.approx(converted.bbox.x0)
            assert region.bbox.x1 < spend.bbox.x0
            assert (
                combined.texts[0].get_text()
                == "Stratified sample · 3 of 4 rows (75.0%)\nStratified by region · Resamples: 10,000"
            )
            assert [ax.get_title() for ax in combined.axes] == [
                fig.axes[0].get_title() for fig in figures.values()
            ]
            assert figures["stratifier:region"].axes[0].get_title() == (
                "region · Largest share gap ≤ 16.67 pp"
                "\nWithin resampled 95th percentile of max share gaps (16.67 pp)"
            )
            assert figures["measure:spend"].axes[0].get_title() == (
                "spend · Mean\nPopulation 3.5 vs sample 3.333"
                "\nWithin central 95% of resampled means [3.333, 4]"
            )
            check = report["checks"].loc["measure:spend"]
            assert check["statistic"] == "mean"
            assert check["observed_value"] == pytest.approx(10 / 3)
            for ax in (combined.axes[1], figures["measure:spend"].axes[0]):
                diamonds = [line for line in ax.lines if line.get_marker() == "D"]
                np.testing.assert_array_equal(
                    [m.get_xdata()[0] for m in diamonds], ax.get_xticks()
                )
                np.testing.assert_allclose(
                    [m.get_ydata()[0] for m in diamonds], [3.5, 10 / 3]
                )
                np.testing.assert_allclose(
                    [m.get_markeredgecolor() for m in diamonds],
                    [box.get_edgecolor() for box in ax.patches],
                )
                assert [label.get_text() for label in ax.get_legend().get_texts()] == [
                    "Mean"
                ]
            assert figures["measure:converted"].axes[0].get_title() == (
                "converted · Largest share gap ≤ 16.67 pp"
                "\nWithin resampled 95th percentile of max share gaps (16.67 pp)"
            )
            for ax in (combined.axes[0], figures["stratifier:region"].axes[0]):
                legend = [text.get_text() for text in ax.get_legend().get_texts()]
                assert "<missing>" in legend
                assert legend == [bars.get_label() for bars in reversed(ax.containers)]
        finally:
            plt.close(report["figure"])
            for fig in figures.values():
                plt.close(fig)

    @pytest.mark.parametrize(
        "count, prefix",
        [(40, "North America - Enterprise Accounts - Region"), (50, "Team")],
    )
    def test_combined_report_fits_two_large_legends(self, count, prefix):
        labels = [f"{prefix} {i:02d}" for i in range(count)]
        population = pd.DataFrame({"region": labels * 2, "office": labels[::-1] * 2})
        _, report = stratified_sample(
            population,
            n=count,
            stratifiers="region",
            key_measures="office",
            visualize=True,
            n_resamples=10,
        )
        figure = report["figure"]
        try:
            figure.canvas.draw()
            for ax in figure.axes:
                legend = ax.get_legend()
                assert len({text.get_text() for text in legend.get_texts()}) == count
                bounds = legend.get_window_extent()
                assert figure.bbox.contains(*bounds.p0)
                assert figure.bbox.contains(*bounds.p1)
                assert all(not bounds.overlaps(other.bbox) for other in figure.axes)
                assert ax.bbox.height >= 2 * figure.dpi
        finally:
            plt.close(figure)
            for panel in report["figures"].values():
                plt.close(panel)

    @pytest.mark.parametrize("count", [40, 100, 200])
    def test_combined_report_with_many_strata_and_two_numeric_measures(self, count):
        total = 10 * count
        population = pd.DataFrame(
            {
                "region": [f"Team {i:02d}" for i in range(count)] * 10,
                "sales": np.arange(total),
                "units": np.arange(total) % 5,
            }
        )
        _, report = stratified_sample(
            population,
            n=total // 4,
            stratifiers="region",
            key_measures=["sales", "units"],
            visualize=True,
            n_resamples=10,
        )
        figure = report["figure"]
        try:
            figure.canvas.draw()
            region, sales, units = figure.axes
            legend = region.get_legend()
            assert len({text.get_text() for text in legend.get_texts()}) == count
            bounds = legend.get_window_extent()
            assert figure.bbox.contains(*bounds.p0)
            assert figure.bbox.contains(*bounds.p1)
            assert all(not bounds.overlaps(ax.bbox) for ax in figure.axes)
            assert bounds.x0 >= region.bbox.x1
            assert bounds.height <= region.bbox.height
            assert region.bbox.y0 > sales.bbox.y1
            assert sales.bbox.y0 == pytest.approx(units.bbox.y0)
            assert sales.bbox.x1 < units.bbox.x0
            assert bounds.x1 > units.bbox.x0
            assert region.bbox.height == pytest.approx(sales.bbox.height, abs=1)
            assert region.bbox.height == pytest.approx(units.bbox.height, abs=1)
            for ax in (sales, units):
                assert [len(points.get_offsets()) for points in ax.collections] == [
                    total,
                    total // 4,
                ]
                assert sum(line.get_marker() == "D" for line in ax.lines) == 2
        finally:
            plt.close(figure)
            for panel in report["figures"].values():
                plt.close(panel)

    def test_numeric_opacity_uses_final_report_layout(self):
        population = pd.DataFrame(
            {"region": ["East", "West"] * 500, "sales": np.arange(1000)}
        )
        with patch(
            "numpy.random.normal",
            side_effect=lambda loc, scale, size: np.full(size, loc),
        ):
            _, report = stratified_sample(
                population,
                n=500,
                stratifiers="region",
                key_measures="sales",
                visualize=True,
                n_resamples=10,
            )
        try:
            for figure in (report["figure"], report["figures"]["measure:sales"]):
                figure.canvas.draw()
                ax = figure.axes[-1]
                for points in ax.collections:
                    expected = _scatter_opacity(
                        ax, points.get_offsets(), points.get_sizes()[0]
                    )
                    assert points.get_alpha() == pytest.approx(expected)
        finally:
            plt.close(report["figure"])
            for panel in report["figures"].values():
                plt.close(panel)

    def test_log1p_scale_preserves_zero_and_original_statistics(self):
        population = pd.DataFrame(
            {
                "region": ["East", "West"] * 5,
                "spend_90d": pd.Series(
                    [0, 0, 1, 2, 5, 10, 20, 100, 1000, pd.NA], dtype="Float64"
                ),
                "minutes": np.arange(10),
            }
        )
        options = dict(
            n=6,
            stratifiers="region",
            key_measures=["spend_90d", "minutes"],
            visualize=True,
            n_resamples=20,
        )
        sample, linear = stratified_sample(population, **options)
        scaled_sample, scaled = stratified_sample(
            population, **options, log1p_scale=["spend_90d"]
        )
        try:
            pd.testing.assert_frame_equal(sample, scaled_sample)
            for key in ("strata", "stratifiers", "measures", "checks"):
                pd.testing.assert_frame_equal(linear[key], scaled[key])
            for report in (linear, scaled):
                report["figure"].canvas.draw()
                assert report["figure"].axes[2].get_yscale() == "linear"
                assert (
                    report["figures"]["measure:minutes"].axes[0].get_yscale()
                    == "linear"
                )
            assert linear["figure"].axes[1].get_yscale() == "linear"
            for ax in (
                scaled["figure"].axes[1],
                scaled["figures"]["measure:spend_90d"].axes[0],
            ):
                assert "log1p" in ax.get_ylabel()
                values = np.array([0, 1, 10, 100])
                np.testing.assert_allclose(
                    ax.yaxis.get_transform().transform(values), np.log1p(values)
                )
                assert set(values).issubset(ax.get_yticks())
                assert ax.get_ylim()[0] <= 0
                for points, data in zip(ax.collections, (population, sample)):
                    np.testing.assert_allclose(
                        points.get_offsets()[:, 1],
                        data["spend_90d"].dropna().to_numpy(dtype=float),
                    )
                    expected = _scatter_opacity(
                        ax, points.get_offsets(), points.get_sizes()[0]
                    )
                    assert points.get_alpha() == pytest.approx(expected)
                diamonds = [line for line in ax.lines if line.get_marker() == "D"]
                assert [line.get_ydata()[0] for line in diamonds] == pytest.approx(
                    [population["spend_90d"].mean(), sample["spend_90d"].mean()]
                )
                for box, data in zip(ax.patches, (population, sample)):
                    ys = box.get_path().vertices[:, 1]
                    assert [ys.min(), ys.max()] == pytest.approx(
                        data["spend_90d"].quantile([0.25, 0.75]).to_numpy()
                    )
        finally:
            for report in (linear, scaled):
                plt.close(report["figure"])
                for figure in report["figures"].values():
                    plt.close(figure)

    @pytest.mark.parametrize("maximum", [1_000, 1_000_000, 1_000_000_000])
    def test_log1p_ticks_fit_panel_height_and_preserve_decades(self, maximum):
        population = pd.DataFrame({"region": ["A", "B", "A"], "spend": [0, 1, maximum]})
        _, report = stratified_sample(
            population,
            n=2,
            stratifiers="region",
            key_measures="spend",
            visualize=True,
            n_resamples=5,
            log1p_scale=True,
        )
        combined = report["figure"]
        standalone = report["figures"]["measure:spend"]
        try:
            for figure in (combined, standalone):
                canvas = FigureCanvasAgg(figure)
                ax = figure.axes[-1]
                counts = []
                for height in (3.5, 8):
                    figure.set_figheight(height)
                    canvas.draw()
                    labels = ax.get_yticklabels()
                    bounds = [label.get_window_extent() for label in labels]
                    assert all(a.y1 <= b.y0 for a, b in zip(bounds, bounds[1:]))
                    assert 0 in ax.get_yticks()
                    counts.append(len(labels))
                assert counts[1] > counts[0]
                assert {1, 10, 100}.issubset(ax.get_yticks())
        finally:
            plt.close(combined)
            for panel in report["figures"].values():
                plt.close(panel)

    def test_log1p_all_numeric_keeps_negative_measure_linear(self):
        population = pd.DataFrame(
            {"region": ["A", "B"] * 2, "spend": [0] * 4, "net": [-1, 0, 1, 4]}
        )
        with pytest.warns(UserWarning, match="net.*negative.*linear"):
            _, report = stratified_sample(
                population,
                n=2,
                stratifiers="region",
                key_measures=["spend", "net"],
                visualize=True,
                n_resamples=5,
                log1p_scale=True,
            )
        try:
            _, spend, net = report["figure"].axes
            assert spend.get_yscale() == "function"
            assert spend.get_yticks().tolist() == [0]
            assert net.get_yscale() == "linear"
            assert report["figures"]["measure:net"].axes[0].get_yscale() == "linear"
            assert report["figures"]["measure:spend"].axes[0].get_yscale() == "function"
        finally:
            plt.close(report["figure"])
            for figure in report["figures"].values():
                plt.close(figure)

    def test_log1p_single_column_without_visualization(self):
        population = pd.DataFrame({"region": ["East", "West"], "spend": [0, 100]})
        _, report = stratified_sample(
            population,
            n=2,
            stratifiers="region",
            key_measures="spend",
            log1p_scale="spend",
        )
        assert report["figure"] is None
        assert report["checks"].empty
        assert report["measures"].loc[0, "population_value"] == 50

    @pytest.mark.parametrize(
        "scale", ["missing", "region", "flag", ["spend", "spend"], 1]
    )
    def test_log1p_scale_requires_distinct_numeric_key_measures(self, scale):
        population = pd.DataFrame({"region": ["A"], "spend": [0], "flag": [True]})
        with pytest.raises(ValueError, match="log1p_scale"):
            stratified_sample(
                population,
                n=1,
                stratifiers="region",
                key_measures=["spend", "flag"],
                log1p_scale=scale,
            )

    def test_titles_for_matching_shares_absent_true_and_missing_sample_values(self):
        population = pd.DataFrame(
            {
                "tier": [1, 1],
                "region": ["East", "East"],
                "converted": pd.Series([False, pd.NA], dtype="boolean"),
                "spend": [np.nan, 7.5],
            }
        )
        _, report = stratified_sample(
            population,
            n=1,
            stratifiers=["tier", "region"],
            key_measures=["converted", "spend"],
            visualize=True,
        )
        figures = report["figures"]
        try:
            assert set(figures) == {
                "stratifier:tier",
                "stratifier:region",
                "measure:converted",
                "measure:spend",
            }
            assert figures["stratifier:tier"].axes[0].get_title() == (
                "tier · All sample shares match the population"
                "\nWithin resampled 95th percentile of max share gaps (0 pp)"
            )
            assert figures["measure:converted"].axes[0].get_title() == (
                "converted · Largest share gap ≤ 50 pp"
                "\nWithin resampled 95th percentile of max share gaps (50 pp)"
            )
            assert figures["measure:spend"].axes[0].get_title() == (
                "spend · Mean\nPopulation 7.5 vs sample unavailable (all sample values missing)"
                "\nCentral 95% of resampled means [7.5, 7.5]"
            )
            assert not figures["measure:spend"].axes[0].texts
            (marker,) = [
                line
                for line in figures["measure:spend"].axes[0].lines
                if line.get_label() == "Mean"
            ]
            np.testing.assert_array_equal(marker.get_ydata(), [7.5])
        finally:
            plt.close(report["figure"])
            for fig in figures.values():
                plt.close(fig)

    @pytest.mark.parametrize(
        ("values", "expected_status", "bounds"),
        [
            ([-1, 1], "Within range", (-1, 1)),
            ([1, -1], "Within range", (-1, 1)),
            ([0, -1, 1], "Within range", (-1, 1)),
            ([0] * 8 + [1] + [0] * 91, "Outside range", (0, 0)),
            ([1e20] + [0] * 7 + [1] + [0] * 91, "Outside range", (0, 0)),
        ],
    )
    def test_mean_range_status(self, values, expected_status, bounds):
        _, report = stratified_sample(
            pd.DataFrame({"group": "A", "value": values}),
            n=1,
            stratifiers="group",
            key_measures="value",
            visualize=True,
        )
        try:
            mean = report["checks"].loc["measure:value"]
            assert tuple(mean[["reference_low", "reference_high"]]) == bounds
            assert mean["status"] == expected_status
            for ax in (
                report["figure"].axes[1],
                report["figures"]["measure:value"].axes[0],
            ):
                assert [dot.get_text() for dot in ax.texts] == ["●"]
                assert f"\n{expected_status.split()[0]} central 95%" in ax.get_title()
                assert ax.title.get_color() != ax.texts[0].get_color()
                assert ax.texts[0].get_color() == (
                    "#16723a" if expected_status == "Within range" else "#af2525"
                )
        finally:
            plt.close(report["figure"])

    def test_mean_range_uses_fixed_joint_quotas(self):
        df = pd.DataFrame(
            {
                "a": [0, 0, 1, 1] * 2,
                "b": [0, 1, 0, 1] * 2,
                "value": [0, 100, 100, 0] * 2,
            }
        )
        _, report = stratified_sample(
            df, n=4, stratifiers=["a", "b"], key_measures="value", visualize=True
        )
        try:
            mean = report["checks"].loc["measure:value"]
            assert (
                mean["observed_value"]
                == mean["reference_low"]
                == mean["reference_high"]
                == 50
            )
            assert mean["status"] == "Within range"
        finally:
            plt.close(report["figure"])

    def test_categorical_checks_use_one_inclusive_upper_limit(self):
        df = pd.DataFrame({"region": ["A"] * 51 + ["B"] * 49})
        _, report = stratified_sample(
            df, n=10, stratifiers="region", key_measures="region", visualize=True
        )
        try:
            checks = report["checks"]
            assert checks.loc["stratifier:region"].equals(checks.loc["measure:region"])
            assert (
                checks["observed_value"].tolist()
                == checks["reference_high"].tolist()
                == [1, 1]
            )
            assert checks["status"].eq("Within range").all()
            assert all(
                ax.texts[0].get_color() == "#16723a" for ax in report["figure"].axes
            )
        finally:
            plt.close(report["figure"])

    def test_unusually_large_categorical_gap_is_red(self):
        df = pd.DataFrame({"group": "A", "event": [False] * 100})
        df.loc[8, "event"] = True
        _, report = stratified_sample(
            df, n=1, stratifiers="group", key_measures="event", visualize=True
        )
        try:
            event = report["checks"].loc["measure:event"]
            assert event["observed_value"] == 99
            assert event["reference_high"] == 1
            assert event["status"] == "Outside range"
            ax = report["figure"].axes[1]
            assert ax.texts[0].get_color() == "#af2525"
            assert ax.title.get_color() != ax.texts[0].get_color()
            assert "Above resampled 95th percentile of max share gaps" in ax.get_title()
            assert ax.texts[0].get_text() == "●"
        finally:
            plt.close(report["figure"])

    def test_custom_reference_draw_count_preserves_seeded_sample(self):
        df = pd.DataFrame({"group": ["A", "B"] * 10, "value": range(20)})
        args = dict(n=4, stratifiers="group", key_measures="value", random_seed=7)
        selected, _ = stratified_sample(df, **args)
        sample, report = stratified_sample(
            df, **args, visualize=True, n_resamples=np.int64(1)
        )
        try:
            pd.testing.assert_frame_equal(selected, sample)
            mean = report["checks"].loc["measure:value"]
            assert mean.reference_low == mean.reference_high
            assert "Resamples: 1" in report["figure"].texts[0].get_text()
        finally:
            plt.close(report["figure"])

    @pytest.mark.parametrize("n_resamples", [0, -1, 2.5, True])
    def test_invalid_reference_draw_count(self, n_resamples):
        with pytest.raises(ValueError, match="n_resamples must be a positive integer"):
            stratified_sample(
                pd.DataFrame({"g": [1]}), n=1, stratifiers="g", n_resamples=n_resamples
            )

    @pytest.mark.parametrize("n", [0, 3, 1.5, True])
    def test_invalid_sample_size(self, n):
        population = pd.DataFrame({"region": ["East", "West"]})
        with pytest.raises(ValueError, match="n must be an integer"):
            stratified_sample(population, n=n, stratifiers="region")

    def test_missing_stratifiers_or_measures(self):
        population = pd.DataFrame({"region": ["East", "West"]})
        with pytest.raises(ValueError, match="stratifiers must contain"):
            stratified_sample(population, n=1, stratifiers=[])
        with pytest.raises(ValueError, match="spend.*not found"):
            stratified_sample(
                population, n=1, stratifiers="region", key_measures="spend"
            )


class TestOptimizeStratificationStrategy:
    """Test the optimize_stratification_strategy function."""

    def test_basic_functionality(self):
        """Test basic optimization functionality."""
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "region": ["North", "South"] * 50,
                "segment": ["A", "B"] * 50,
                "metric1": np.random.normal(100, 15, 100),
                "metric2": np.random.normal(50, 10, 100),
                "category": ["X", "Y"] * 50,
            }
        )

        results = optimize_stratification_strategy(
            df, ["region", "segment"], ["metric1", "metric2"]
        )

        # Check structure
        assert "best_stratifier" in results
        assert "results" in results
        assert "rankings" in results
        assert "summary" in results

        # Check that we got results for different stratifiers
        assert len(results["results"]) >= 2  # At least single columns

        # Check that rankings are in correct order
        rankings = results["rankings"]
        scores = [results["results"][k]["composite_score"] for k in rankings]
        assert scores == sorted(scores)  # Should be in ascending order

        # Check summary DataFrame structure
        summary_df = results["summary"]
        expected_cols = [
            "stratifier",
            "effect_size_sum",
            "n_significant",
            "composite_score",
            "rank",
        ]
        assert all(col in summary_df.columns for col in expected_cols)
        assert len(summary_df) == len(results["results"])
        assert summary_df["rank"].tolist() == list(range(1, len(summary_df) + 1))

    def test_max_combinations(self):
        """Test max_combinations parameter."""
        df = pd.DataFrame(
            {
                "col1": ["A", "B"] * 20,
                "col2": ["X", "Y"] * 20,
                "col3": ["P", "Q"] * 20,
                "metric": np.random.normal(0, 1, 40),
            }
        )

        # Test with max_combinations=1 (only single columns) and no random baseline for predictable results
        results = optimize_stratification_strategy(
            df,
            ["col1", "col2", "col3"],
            ["metric"],
            max_combinations=1,
            include_random_baseline=False,
        )

        # Should only have single column stratifiers
        expected_stratifiers = {"col1", "col2", "col3"}
        assert set(results["results"].keys()) == expected_stratifiers

        # Test with max_combinations=2 (single + pairs) and no random baseline
        results = optimize_stratification_strategy(
            df,
            ["col1", "col2", "col3"],
            ["metric"],
            max_combinations=2,
            include_random_baseline=False,
        )

        # Should have more stratifiers (singles + combinations)
        assert len(results["results"]) > 3

        # Test with random baseline included (default behavior)
        results_with_baseline = optimize_stratification_strategy(
            df, ["col1", "col2", "col3"], ["metric"], max_combinations=1
        )

        # Should include the random baseline plus the single columns
        expected_with_baseline = {"col1", "col2", "col3", "random_baseline"}
        assert set(results_with_baseline["results"].keys()) == expected_with_baseline

    def test_composite_scoring(self):
        """Test that composite scoring includes both effect size and significance count."""
        np.random.seed(999)
        df = pd.DataFrame(
            {
                "stratifier": ["A", "B"] * 25,
                "metric1": np.concatenate(
                    [
                        np.random.normal(10, 1, 25),  # Group A: small variance
                        np.random.normal(10.2, 1, 25),  # Group B: very small difference
                    ]
                ),
                "metric2": np.concatenate(
                    [
                        np.random.normal(10, 2, 25),  # Group A
                        np.random.normal(20, 2, 25),  # Group B: large difference
                    ]
                ),
            }
        )

        results = optimize_stratification_strategy(
            df, ["stratifier"], ["metric1", "metric2"]
        )

        # Check that composite score and components are calculated
        result_data = results["results"]["stratifier"]
        assert "effect_size_sum" in result_data
        assert "n_significant" in result_data
        assert "composite_score" in result_data

        # Composite score should be effect_size_sum + penalty (default 0.1)
        expected_composite = result_data["effect_size_sum"] + (
            result_data["n_significant"] * 0.1
        )
        assert abs(result_data["composite_score"] - expected_composite) < 1e-10

    def test_empty_candidate_list(self):
        """Test handling of empty candidate list."""
        df = pd.DataFrame({"metric": [1, 2, 3, 4], "group": ["A", "B", "A", "B"]})

        # With include_random_baseline=False, should have empty results
        results = optimize_stratification_strategy(
            df, [], ["metric"], include_random_baseline=False
        )

        assert results["best_stratifier"] is None
        assert results["results"] == {}
        assert results["rankings"] == []
        assert len(results["summary"]) == 0  # Empty DataFrame

        # With include_random_baseline=True (default), should have random baseline
        results_with_baseline = optimize_stratification_strategy(
            df, [], ["metric"], include_random_baseline=True
        )

        assert results_with_baseline["best_stratifier"] == "random_baseline"
        assert "random_baseline" in results_with_baseline["results"]
        assert len(results_with_baseline["rankings"]) == 1
        assert len(results_with_baseline["summary"]) == 1

    def test_stratification_failure_handling(self):
        """Test graceful handling when stratification fails."""
        # Create problematic data
        df = pd.DataFrame(
            {"bad_stratifier": ["A", "B", "B"], "metric": [1, 2, 3]}  # All same value
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # Disable random baseline to make test more predictable
            results = optimize_stratification_strategy(
                df, ["bad_stratifier"], ["metric"], include_random_baseline=False
            )

            # Should handle gracefully and continue
            assert isinstance(results, dict)

            # Should have issued warnings about stratification failure
            # Check for the updated warning message pattern
            warning_messages = [str(warning.message) for warning in w]
            assert len(warning_messages) > 0  # At least one warning should be issued

            # Check for expected warning patterns
            stratification_warnings = any(
                "stratifier 'bad_stratifier' failed:" in msg.lower()
                or "failed to evaluate stratifier" in msg.lower()
                for msg in warning_messages
            )
            assert (
                stratification_warnings
            ), f"Expected stratification warning not found. Warnings: {warning_messages}"

            # Should have no results since stratification failed
            assert len(results["results"]) == 0
            assert results["best_stratifier"] is None
            assert results["rankings"] == []
            assert len(results["summary"]) == 0  # Empty DataFrame

    def test_weights_integration(self):
        """Test that weights are properly passed to compare_groups."""
        np.random.seed(111)
        df = pd.DataFrame(
            {
                "stratifier": ["A", "B"] * 15,
                "metric1": np.concatenate(
                    [
                        np.random.normal(100, 10, 15),  # Group A
                        np.random.normal(110, 10, 15),  # Group B
                    ]
                ),
                "metric2": np.concatenate(
                    [
                        np.random.normal(50, 5, 15),  # Group A
                        np.random.normal(55, 5, 15),  # Group B
                    ]
                ),
            }
        )

        weights = {"metric1": 2.0, "metric2": 0.5}

        results = optimize_stratification_strategy(
            df, ["stratifier"], ["metric1", "metric2"], weights=weights
        )

        # Check that weights were used in the summary
        summary = results["results"]["stratifier"]["summary"]
        weight_values = summary["weight"].values
        assert 2.0 in weight_values
        assert 0.5 in weight_values

    def test_custom_significance_penalty(self):
        """Test custom significance penalty parameter."""
        np.random.seed(789)
        df = pd.DataFrame(
            {
                "stratifier": ["A", "B"] * 30,
                "metric1": np.concatenate(
                    [
                        np.random.normal(10, 2, 30),  # Group A
                        np.random.normal(12, 2, 30),  # Group B
                    ]
                ),
                "metric2": np.concatenate(
                    [
                        np.random.normal(50, 5, 30),  # Group A
                        np.random.normal(55, 5, 30),  # Group B
                    ]
                ),
            }
        )

        # Test with different penalty values
        results_low_penalty = optimize_stratification_strategy(
            df, ["stratifier"], ["metric1", "metric2"], significance_penalty=0.01
        )

        results_high_penalty = optimize_stratification_strategy(
            df, ["stratifier"], ["metric1", "metric2"], significance_penalty=1.0
        )

        # Both should have same effect_size_sum and n_significant
        low_data = results_low_penalty["results"]["stratifier"]
        high_data = results_high_penalty["results"]["stratifier"]

        assert low_data["effect_size_sum"] == high_data["effect_size_sum"]
        assert low_data["n_significant"] == high_data["n_significant"]

        # But different composite scores due to different penalties
        expected_low = low_data["effect_size_sum"] + (low_data["n_significant"] * 0.01)
        expected_high = high_data["effect_size_sum"] + (
            high_data["n_significant"] * 1.0
        )

        assert abs(low_data["composite_score"] - expected_low) < 1e-10
        assert abs(high_data["composite_score"] - expected_high) < 1e-10

        # Test with zero penalty (effect size only)
        results_no_penalty = optimize_stratification_strategy(
            df, ["stratifier"], ["metric1", "metric2"], significance_penalty=0.0
        )

        no_penalty_data = results_no_penalty["results"]["stratifier"]
        assert no_penalty_data["composite_score"] == no_penalty_data["effect_size_sum"]


class TestIntegrationTests:
    """Integration tests for the stats_utils functions working together."""

    def test_stratification_validation_workflow(self):
        """Test the complete workflow: stratify -> validate."""
        # Create test data with known patterns
        df = pd.DataFrame(
            {
                "region": ["North", "South"] * 50,
                "age_group": ["Young", "Old"] * 50,
                "income": np.random.normal(50000, 15000, 100),
                "satisfaction": np.random.normal(7, 2, 100),
            }
        )

        # Step 1: Create stratified groups
        df_stratified = add_stratified_groups(df, "region")

        # Step 2: Validate stratification
        effect_size, summary = compare_groups(
            df_stratified, "stratified_group", ["income", "satisfaction"]
        )

        # Check that both steps completed successfully
        assert "stratified_group" in df_stratified.columns
        assert isinstance(effect_size, (int, float))
        assert len(summary) == 2  # Two target metrics

    def test_optimization_workflow(self):
        """Test the optimization workflow with validation."""
        np.random.seed(123)
        df = pd.DataFrame(
            {
                "region": ["North", "South"] * 30,
                "segment": ["A", "B"] * 30,
                "age": ["Young", "Old"] * 30,
                "metric1": np.random.normal(100, 20, 60),
                "metric2": np.random.normal(50, 15, 60),
            }
        )

        # Find best stratification strategy
        optimization_results = optimize_stratification_strategy(
            df, ["region", "segment"], ["metric1", "metric2"]
        )

        # Use the best strategy
        best_stratifier = optimization_results["best_stratifier"]
        df_final = add_stratified_groups(
            df, best_stratifier, group_labels=("control", "treatment")
        )

        # Validate final result
        effect_size, validation_summary = compare_groups(
            df_final, "stratified_group", ["metric1", "metric2"]
        )

        # Check complete workflow
        assert best_stratifier is not None
        assert set(df_final["stratified_group"].unique()) == {"control", "treatment"}
        assert len(validation_summary) == 2
        assert isinstance(effect_size, (int, float))


class TestCalculateThresholdStats:
    """Test the calculate_threshold_stats function."""

    def test_basic_functionality(self):
        """Test basic functionality with different input types."""
        # Test with list
        data_list = [1, 2, 2, 3, 3, 3, 4, 4, 10]
        stats_list = calculate_threshold_stats(data_list)

        # Test with numpy array
        data_np = np.array(data_list)
        stats_np = calculate_threshold_stats(data_np)

        # Test with pandas Series
        data_pd = pd.Series(data_list)
        stats_pd = calculate_threshold_stats(data_pd)

        # All should give same results
        for stats in [stats_list, stats_np, stats_pd]:
            assert isinstance(stats, dict)
            assert set(stats.keys()) == {
                "mean",
                "median",
                "std",
                "count",
                "method",
                "threshold",
            }
            assert stats["count"] == len(data_list)
            assert stats["method"] == "std"
            assert np.isclose(stats["mean"], np.mean(data_list))
            assert np.isclose(stats["median"], np.median(data_list))
            assert np.isclose(stats["std"], np.std(data_list))

    def test_threshold_methods(self):
        """Test different threshold calculation methods."""
        data = [1, 2, 2, 3, 3, 3, 4, 4, 10]  # Intentionally include outlier

        # Test std method
        stats_std = calculate_threshold_stats(data, n_std=2, threshold_method="std")
        expected_threshold_std = np.mean(data) + 2 * np.std(data)
        assert np.isclose(stats_std["threshold"], expected_threshold_std)

        # Test IQR method
        stats_iqr = calculate_threshold_stats(data, threshold_method="iqr")
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        expected_threshold_iqr = q3 + 1.5 * iqr
        assert np.isclose(stats_iqr["threshold"], expected_threshold_iqr)

        # Test percentile method
        stats_percentile = calculate_threshold_stats(
            data, threshold_method="percentile"
        )
        expected_threshold_percentile = np.percentile(data, 95)
        assert np.isclose(stats_percentile["threshold"], expected_threshold_percentile)

    def test_invalid_method(self):
        """Test error handling for invalid threshold method."""
        data = [1, 2, 3, 4, 5]
        with pytest.raises(ValueError, match="Invalid threshold_method"):
            calculate_threshold_stats(data, threshold_method="invalid_method")

    def test_empty_input(self):
        """Test handling of empty input."""
        # Test that appropriate warning is raised
        with pytest.warns(UserWarning, match="Empty input provided"):
            stats = calculate_threshold_stats([])

        # Verify expected values for empty input
        assert np.isnan(stats["mean"])
        assert np.isnan(stats["median"])
        assert np.isnan(stats["std"])
        assert stats["count"] == 0
        assert np.isnan(stats["threshold"])
        assert stats["method"] == "std"  # Default method should be preserved

    def test_single_value(self):
        """Test handling of single value input."""
        data = [42]
        stats = calculate_threshold_stats(data)
        assert stats["mean"] == 42
        assert stats["median"] == 42
        assert stats["count"] == 1
        assert stats["std"] == 0

    @patch("matplotlib.pyplot.show")
    def test_visualization(self, mock_show):
        """Test visualization option."""
        data = list(range(10))
        calculate_threshold_stats(data, visualize=True)
        mock_show.assert_called_once()

        # Test without visualization
        mock_show.reset_mock()
        calculate_threshold_stats(data, visualize=False)
        mock_show.assert_not_called()


class TestCalculateGroupThresholds:
    """Test the calculate_group_thresholds function."""

    def test_basic_functionality(self):
        """Test basic functionality with simple grouped data."""
        df = pd.DataFrame(
            {"group": ["A", "A", "A", "B", "B", "B"], "value": [1, 2, 3, 4, 5, 6]}
        )

        results = calculate_group_thresholds(df, "group", "value")

        # Check structure
        assert isinstance(results, pd.DataFrame)
        expected_cols = {
            "group",
            "method",
            "mean",
            "median",
            "std",
            "threshold",
            "count",
        }
        assert set(results.columns) == expected_cols

        # Check groups
        assert set(results["group"].unique()) == {"A", "B"}

        # Check methods
        assert set(results["method"].unique()) == {"std", "iqr", "percentile"}

        # Basic value checks
        group_a_stats = results[results["group"] == "A"]
        assert np.isclose(
            group_a_stats[group_a_stats["method"] == "std"]["mean"].iloc[0], 2.0
        )
        assert np.isclose(
            group_a_stats[group_a_stats["method"] == "std"]["median"].iloc[0], 2.0
        )

    def test_multiple_methods(self):
        """Test with specific methods selection."""
        df = pd.DataFrame({"group": ["A", "A", "B", "B"], "value": [1, 2, 3, 4]})

        # Test with single method
        results_single = calculate_group_thresholds(
            df, "group", "value", methods=["std"]
        )
        assert len(results_single["method"].unique()) == 1
        assert results_single["method"].iloc[0] == "std"

        # Test with multiple methods
        methods = ["std", "iqr"]
        results_multiple = calculate_group_thresholds(
            df, "group", "value", methods=methods
        )
        assert set(results_multiple["method"].unique()) == set(methods)

    def test_visualization_control(self):
        """Test visualization control for first group."""
        df = pd.DataFrame({"group": ["A", "A", "B", "B"], "value": [1, 2, 3, 4]})

        with patch("matplotlib.pyplot.show") as mock_show:
            # With visualization
            calculate_group_thresholds(df, "group", "value", visualize_first_group=True)
            assert mock_show.call_count == len(["std", "iqr", "percentile"])

            # Without visualization
            mock_show.reset_mock()
            calculate_group_thresholds(
                df, "group", "value", visualize_first_group=False
            )
            mock_show.assert_not_called()

    def test_empty_groups(self):
        """Test handling of empty groups and DataFrames."""
        # Test empty DataFrame
        empty_df = pd.DataFrame({"group": [], "value": []})
        with pytest.warns(UserWarning, match="Empty DataFrame provided"):
            results = calculate_group_thresholds(empty_df, "group", "value")
            assert len(results) == 0
            assert set(results.columns) == {
                "group",
                "method",
                "mean",
                "median",
                "std",
                "threshold",
                "count",
            }

        # Test small group warning
        df_small = pd.DataFrame({"group": ["A", "B", "B", "B"], "value": [1, 2, 3, 4]})
        with pytest.warns(UserWarning, match="Group 'A' has fewer than 2 values"):
            results = calculate_group_thresholds(
                df_small, "group", "value", min_group_size=2
            )
            assert len(results["group"].unique()) == 2
            assert set(results["group"].unique()) == {"A", "B"}

    def test_invalid_column_names(self):
        """Test error handling for invalid column names."""
        df = pd.DataFrame({"group": ["A", "B"], "value": [1, 2]})

        with pytest.raises(KeyError):
            calculate_group_thresholds(df, "nonexistent_group", "value")

        with pytest.raises(KeyError):
            calculate_group_thresholds(df, "group", "nonexistent_value")

    def test_non_numeric_values(self):
        """Test error handling for non-numeric values."""
        df = pd.DataFrame({"group": ["A", "B"], "value": ["not", "numeric"]})

        with pytest.raises(Exception):  # Should raise some kind of error
            calculate_group_thresholds(df, "group", "value")

    def test_n_std_parameter(self):
        """Test that n_std parameter affects threshold calculation."""
        df = pd.DataFrame(
            {
                "group": ["A"] * 10,
                "value": [1, 2, 2, 3, 3, 3, 4, 4, 5, 10],  # mean=3.7, std≈2.45
            }
        )

        # Test with different n_std values
        results_2std = calculate_group_thresholds(
            df, "group", "value", methods=["std"], n_std=2.0
        )
        results_3std = calculate_group_thresholds(
            df, "group", "value", methods=["std"], n_std=3.0
        )

        # Get thresholds
        threshold_2std = results_2std[results_2std["method"] == "std"][
            "threshold"
        ].iloc[0]
        threshold_3std = results_3std[results_3std["method"] == "std"][
            "threshold"
        ].iloc[0]

        # 3 std threshold should be higher than 2 std
        assert threshold_3std > threshold_2std

        # Verify exact calculations
        mean = results_2std["mean"].iloc[0]
        std = results_2std["std"].iloc[0]
        assert np.isclose(threshold_2std, mean + 2.0 * std)
        assert np.isclose(threshold_3std, mean + 3.0 * std)

    def test_different_distributions(self):
        """Test with different underlying distributions."""
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "group": ["normal"] * 100 + ["uniform"] * 100 + ["exponential"] * 100,
                "value": np.concatenate(
                    [
                        np.random.normal(10, 2, 100),  # Normal distribution
                        np.random.uniform(0, 20, 100),  # Uniform distribution
                        np.random.exponential(10, 100),  # Exponential distribution
                    ]
                ),
            }
        )

        results = calculate_group_thresholds(df, "group", "value")

        # Each distribution should have different characteristics
        for group in df["group"].unique():
            group_stats = results[results["group"] == group]

            # Basic checks that make sense for the distributions
            if group == "normal":
                # For normal, mean and median should be similar
                std_stats = group_stats[group_stats["method"] == "std"]
                assert (
                    np.abs(std_stats["mean"].iloc[0] - std_stats["median"].iloc[0]) < 1
                )

            elif group == "exponential":
                # For exponential, mean should be greater than median (right-skewed)
                std_stats = group_stats[group_stats["method"] == "std"]
                assert std_stats["mean"].iloc[0] > std_stats["median"].iloc[0]


class TestNumericEffectSize:
    """Test numeric_effectsize function."""

    def test_basic_functionality(self):
        """Test basic functionality with mean difference and common std."""
        d = numeric_effectsize(mean_diff=0.5, std=1.0)
        assert d == 0.5

        d = numeric_effectsize(mean1=10, mean2=8, std=2)
        assert d == 1.0

    def test_pooled_std_calculation(self):
        """Test calculation with separate standard deviations."""
        # Example where n1=n2=50, std1=10, std2=12
        # Pooled std should be sqrt((49*100 + 49*144)/98) ≈ 11.045
        # Effect size for means 100 and 95 should be 5/11.045 ≈ 0.4527
        d = numeric_effectsize(mean1=100, mean2=95, std1=10, std2=12, n1=50, n2=50)
        expected_d = (100 - 95) / np.sqrt(
            ((50 - 1) * 10**2 + (50 - 1) * 12**2) / (50 + 50 - 2)
        )
        assert abs(d - expected_d) < 0.001

    def test_input_validation(self):
        """Test input validation and error messages."""
        # Test missing required parameters
        with pytest.raises(
            ValueError, match="must provide either mean_diff or both mean1 and mean2"
        ):
            numeric_effectsize(std=1.0)

        with pytest.raises(ValueError, match="must provide either a common std"):
            numeric_effectsize(mean_diff=0.5)

        # Test invalid standard deviations
        with pytest.raises(ValueError, match="must be positive"):
            numeric_effectsize(mean_diff=0.5, std=-1.0)

        with pytest.raises(ValueError, match="must be positive"):
            numeric_effectsize(mean1=10, mean2=8, std1=-1, std2=1, n1=10, n2=10)

        # Test invalid sample sizes
        with pytest.raises(ValueError, match="must be positive"):
            numeric_effectsize(mean1=10, mean2=8, std1=1, std2=1, n1=0, n2=10)


class TestPowerAnalysisNumeric:
    """Test power_analysis_numeric function."""

    def test_basic_functionality(self):
        """Test basic power calculation."""
        result = power_analysis_numeric(
            effect_size=0.5,
            sample_size_per_group=50,
            alpha=0.05,
            test_type="two_sample",
            alternative="two-sided",
        )
        assert result["power"] == pytest.approx(0.6968934)
        assert result["effect_size"] == 0.5
        assert result["alpha"] == 0.05
        assert result["sample_size_per_group"] == 50

    def test_input_validation(self):
        """Test input validation."""
        with pytest.raises(ValueError, match="Alpha must be between 0 and 1"):
            power_analysis_numeric(effect_size=0.5, sample_size_per_group=64, alpha=1.5)

        with pytest.raises(
            ValueError, match="Sample size per group must be at least 2"
        ):
            power_analysis_numeric(effect_size=0.5, sample_size_per_group=1)

        with pytest.raises(ValueError, match="Invalid test_type"):
            power_analysis_numeric(
                effect_size=0.5, sample_size_per_group=64, test_type="invalid"
            )

    def test_warnings(self):
        """Test warning for unusual effect sizes."""
        with pytest.warns(UserWarning, match="Effect size .* is outside typical range"):
            power_analysis_numeric(effect_size=4.0, sample_size_per_group=64)


class TestPowerAnalysisProportion:
    """Test power_analysis_proportion function."""

    def test_basic_functionality(self):
        """Test basic power calculation for proportions."""
        result = power_analysis_proportion(
            baseline_rate=0.2,
            treatment_rate=0.3,
            sample_size_per_group=200,
            alpha=0.05,
            alternative="two-sided",
        )
        assert 0.6 < result["power"] < 0.9
        assert result["baseline_rate"] == 0.2
        assert result["treatment_rate"] == 0.3
        assert abs(result["relative_lift"] - 0.5) < 0.001  # 50% relative lift
        assert abs(result["absolute_lift"] - 0.1) < 0.001

    def test_input_validation(self):
        """Test input validation."""
        with pytest.raises(ValueError, match="Baseline rate must be between 0 and 1"):
            power_analysis_proportion(
                baseline_rate=1.5, treatment_rate=0.3, sample_size_per_group=200
            )

        with pytest.raises(ValueError, match="Treatment rate must be between 0 and 1"):
            power_analysis_proportion(
                baseline_rate=0.2, treatment_rate=-0.1, sample_size_per_group=200
            )

        with pytest.raises(
            ValueError, match="Sample size per group must be at least 2"
        ):
            power_analysis_proportion(
                baseline_rate=0.2, treatment_rate=0.3, sample_size_per_group=1
            )


class TestSampleSizeNumeric:
    """Test sample_size_numeric function."""

    def test_basic_functionality(self):
        """Test basic sample size calculation."""
        result = sample_size_numeric(
            effect_size=0.5, power=0.93, alpha=0.05, test_type="two_sample"
        )
        assert result["sample_size_per_group"] == 96
        assert result["total_sample_size"] == 192
        assert result["power"] == 0.93
        assert result["effect_size"] == 0.5

    def test_rounds_up_to_reach_target_power(self):
        sample_size = sample_size_numeric(effect_size=0.5)["sample_size_per_group"]
        assert sample_size == 64
        assert power_analysis_numeric(0.5, sample_size - 1)["power"] < 0.8
        assert power_analysis_numeric(0.5, sample_size)["power"] >= 0.8

    @pytest.mark.parametrize("test_type", ["one_sample", "paired"])
    def test_one_sample_and_paired_use_a_single_sample_size(self, test_type):
        result = sample_size_numeric(effect_size=0.5, test_type=test_type)
        assert result["sample_size_per_group"] == result["total_sample_size"] == 34
        power = power_analysis_numeric(0.5, 50, test_type=test_type)["power"]
        assert power == pytest.approx(0.9338976)

    def test_input_validation(self):
        """Test input validation."""
        with pytest.raises(ValueError, match="Power must be between 0 and 1"):
            sample_size_numeric(effect_size=0.5, power=1.5)

        with pytest.raises(ValueError, match="Alpha must be between 0 and 1"):
            sample_size_numeric(effect_size=0.5, alpha=1.5)

        with pytest.raises(ValueError, match="Effect size must match the direction"):
            sample_size_numeric(effect_size=0.5, alternative="less")


class TestSampleSizeProportion:
    """Test sample_size_proportion function."""

    def test_basic_functionality(self):
        """Test basic sample size calculation for proportions."""
        result = sample_size_proportion(
            baseline_rate=0.2, treatment_rate=0.3, power=0.8, alpha=0.05
        )
        assert result["sample_size_per_group"] > 0
        assert result["total_sample_size"] == result["sample_size_per_group"] * 2
        assert result["power"] == 0.8
        assert result["baseline_rate"] == 0.2
        assert result["treatment_rate"] == 0.3

    def test_input_validation(self):
        """Test input validation."""
        with pytest.raises(ValueError, match="Baseline rate must be between 0 and 1"):
            sample_size_proportion(baseline_rate=1.5, treatment_rate=0.3)

        with pytest.raises(ValueError, match="Treatment rate must be between 0 and 1"):
            sample_size_proportion(baseline_rate=0.2, treatment_rate=2.0)

        with pytest.raises(ValueError, match="Power must be between 0 and 1"):
            sample_size_proportion(baseline_rate=0.2, treatment_rate=0.3, power=1.5)


class TestMDENumeric:
    """Test mde_numeric function."""

    def test_basic_functionality(self):
        """Test basic functionality of mde_numeric."""
        result = mde_numeric(power=0.8, alpha=0.05, sample_size=100)
        assert isinstance(result, float)
        assert result == pytest.approx(0.3981391)

    def test_with_std(self, capsys):
        """Test mde_numeric with standard deviation provided."""
        result = mde_numeric(
            power=0.8, alpha=0.05, sample_size=100, std=10, verbose=True
        )
        assert result == pytest.approx(0.3981391)
        assert "Minimum Detectable Difference: 3.981 units" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("alternative", "statsmodels_alternative", "sign"),
        [("greater", "larger", 1), ("less", "smaller", -1)],
    )
    def test_one_sided_alternatives(self, alternative, statsmodels_alternative, sign):
        effect_size = mde_numeric(0.8, 0.05, 100, alternative=alternative)
        assert effect_size == pytest.approx(sign * 0.3528482)
        assert mde_numeric(0.8, 0.05, 100, alternative=statsmodels_alternative) == (
            effect_size
        )
        power = power_analysis_numeric(effect_size, 100, alternative=alternative)
        assert power["power"] == pytest.approx(0.8)
        sample_size = sample_size_numeric(sign * 0.5, alternative=alternative)
        assert sample_size["sample_size_per_group"] == 51

    @pytest.mark.parametrize("sample_size", [1_000, 10_000])
    def test_lower_tail_mde_symmetry_and_power(self, sample_size):
        lower = mde_numeric(0.8, 0.05, sample_size, alternative="less")
        upper = mde_numeric(0.8, 0.05, sample_size, alternative="greater")
        assert lower < 0
        assert lower == pytest.approx(-upper)
        power = power_analysis_numeric(lower, sample_size, alternative="less")
        assert power["power"] == pytest.approx(0.8, abs=2e-5)


class TestMDEProportion:
    """Test mde_proportion function."""

    def test_basic_functionality(self):
        """Test basic functionality of mde_proportion."""
        result = mde_proportion(power=0.8, alpha=0.05, sample_size=100)
        assert isinstance(result, float)
        assert result > 0

    def test_with_baseline_rate(self):
        """Test mde_proportion with baseline rate provided."""
        result = mde_proportion(
            power=0.8, alpha=0.05, sample_size=100, baseline_rate=0.2, verbose=True
        )
        assert isinstance(result, float)
        assert result > 0

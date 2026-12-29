import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from mlarena.utils.plot_utils import (
    plot_box_scatter,
    plot_stacked_bar,
    plot_stacked_bar_over_time,
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B", "C", "C"] * 5,
            "values": np.random.normal(0, 1, 30),
            "color_group": ["X", "Y", "X", "Y", "X", "Y"] * 5,
        }
    )
    return data


@pytest.fixture
def time_series_data():
    """Create sample time series data for testing."""
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq="D")
    data = pd.DataFrame(
        {
            "date": dates,
            "values": np.random.normal(0, 1, len(dates)),
            "group": ["A", "B"] * (len(dates) // 2) + ["A"] * (len(dates) % 2),
        }
    )
    return data


@pytest.mark.parametrize("plot", [plot_stacked_bar, plot_stacked_bar_over_time])
@pytest.mark.parametrize("n_categories", [10, 40])
def test_stacked_bar_legend_fits_and_follows_stack(plot, n_categories):
    data = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=n_categories),
            "team": [f"Team {i:02d}" for i in range(n_categories)],
        }
    )
    fig, ax = plot(data, "date", "team")
    try:
        fig.canvas.draw()
        legend = ax.get_legend()
        labels = legend.get_texts()
        assert [label.get_text() for label in labels] == data["team"].tolist()[::-1]
        bounds = legend.get_window_extent()
        assert bounds.height <= ax.bbox.height
        assert bounds.x0 >= ax.bbox.x1
        assert 0 <= ax.bbox.y1 - bounds.y1 <= labels[0].get_window_extent().height
        columns = {label.get_window_extent().x0 for label in labels}
        if n_categories == 10:
            assert len(columns) == 1
        else:
            assert len(columns) > 1
    finally:
        plt.close(fig)


@pytest.mark.parametrize("plot", [plot_stacked_bar, plot_stacked_bar_over_time])
def test_stacked_bar_shortens_only_wide_legend_labels(plot):
    teams = ["A", "B"] + [
        f"North America - Enterprise Accounts - Region {i:02d}" for i in range(38)
    ]
    data = pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=40), "team": teams}
    )
    fig, ax = plot(data, "date", "team")
    try:
        fig.canvas.draw()
        legend = ax.get_legend()
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels[-2:] == ["B", "A"]
        assert len(set(labels)) == len(teams)
        for shown, original in zip(labels[:-2], reversed(teams[2:])):
            prefix, suffix = shown.split("...")
            assert prefix and original.startswith(prefix)
            assert original.endswith(suffix)
        assert [bars.get_label() for bars in ax.containers] == teams
        bounds = legend.get_window_extent()
        assert bounds.x1 <= fig.bbox.x1
        assert bounds.y0 >= 0
        assert ax.bbox.height >= fig.bbox.height / 2
    finally:
        plt.close(fig)


def test_stacked_bar_legend_respects_fixed_subplots():
    data = pd.DataFrame({"day": ["Monday", "Tuesday"], "team": ["North", "South"]})
    fig, axes = plt.subplots(1, 2)
    try:
        for ax in axes:
            plot_stacked_bar(data, "day", "team", ax=ax)
        fig.canvas.draw()
        left, right = axes
        assert not left.get_legend().get_window_extent().overlaps(right.bbox)
        assert right.get_legend().get_window_extent().x1 <= fig.bbox.x1
    finally:
        plt.close(fig)


def test_plot_box_scatter_missing_point_hue(sample_data):
    """Test that plot_box_scatter handles missing point_hue column correctly."""
    # Given: Data without the specified point_hue column
    data = sample_data.drop(columns=["color_group"])

    # When: We try to plot with a non-existent point_hue
    with pytest.warns(
        UserWarning, match="point_hue column 'non_existent_column' not found"
    ) as warn_record:
        fig, ax = plot_box_scatter(
            data=data, x="category", y="values", point_hue="non_existent_column"
        )

    # Then: Should raise a warning and create plot without point_hue
    assert len(warn_record) == 1  # Should raise exactly one warning
    assert "Proceeding with plot without point_hue coloring" in str(
        warn_record[0].message
    )

    # Verify the plot was created with default styling (no point_hue coloring)
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points
    # All points should have the same color (no point_hue coloring)
    unique_colors = set(tuple(color) for color in scatter_points[0].get_facecolors())
    assert len(unique_colors) == 1

    plt.close(fig)


def test_plot_box_scatter_with_valid_point_hue(sample_data):
    """Test that plot_box_scatter works correctly with valid point_hue column."""
    # When: We plot with a valid point_hue column
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Convert warnings to errors
        fig, ax = plot_box_scatter(
            data=sample_data, x="category", y="values", point_hue="color_group"
        )

    # Then: Should create plot with point_hue coloring
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points

    # Get all unique colors across all scatter collections
    all_colors = set()
    for points in scatter_points:
        colors = points.get_facecolors()
        all_colors.update(tuple(color) for color in colors)

    # Should have two unique colors for 'X' and 'Y'
    assert len(all_colors) == 2

    # The outlines sit above the scatter, so the box interiors must be clear.
    assert all(box.get_facecolor()[-1] == 0 for box in ax.patches)
    scatter_zorder = max(points.get_zorder() for points in scatter_points)
    assert all(box.get_zorder() > scatter_zorder for box in ax.patches)

    plt.close(fig)


def test_plot_box_scatter_without_point_hue(sample_data):
    """Test that plot_box_scatter works correctly when point_hue is not specified."""
    # When: We plot without specifying point_hue
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Convert warnings to errors
        fig, ax = plot_box_scatter(data=sample_data, x="category", y="values")
    assert all(line.get_marker() != "D" for line in ax.lines)
    assert ax.get_legend() is None

    # Then: Should create plot without any warnings
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points
    # All points should have the same color
    unique_colors = set(tuple(color) for color in scatter_points[0].get_facecolors())
    assert len(unique_colors) == 1

    plt.close(fig)


@pytest.mark.parametrize("point_hue", [None, "segment"])
def test_plot_box_scatter_adapts_opacity_per_group(point_hue):
    data = pd.DataFrame(
        {
            "group": ["dense"] * 100 + ["sparse"] * 2,
            "value": [1.0] * 100 + [0.0, 2.0],
            "segment": ["A", "B"] * 51,
        }
    )
    for opacity in (None, 0.25):
        fig, ax = plot_box_scatter(
            data, "group", "value", point_hue=point_hue, point_alpha=opacity, jitter=0
        )
        try:
            alphas = [points.get_alpha() for points in ax.collections]
            if opacity is None:
                assert 0 < alphas[0] < alphas[-1] == 0.6
                if point_hue:
                    assert alphas[0] == alphas[1]
            else:
                assert all(alpha == opacity for alpha in alphas)
        finally:
            plt.close(fig)


def test_plot_box_scatter_dense_peak_with_sparse_tail():
    data = pd.DataFrame(
        {"group": "A", "value": np.r_[np.zeros(1000), np.arange(1, 41)]}
    )
    fig, ax = plot_box_scatter(data, "group", "value", jitter=0)
    try:
        assert ax.collections[0].get_alpha() == pytest.approx(0.03)
    finally:
        plt.close(fig)


def test_plot_box_scatter_opacity_uses_final_layout():
    data = pd.DataFrame({"group": "A", "value": np.arange(500)})
    fig, ax = plot_box_scatter(data, "group", "value", jitter=0, figsize=(6, 2))
    try:
        fig.canvas.draw()
        points = ax.collections[0]
        width = np.sqrt(points.get_sizes()[0]) * fig.dpi / 72
        pixels = ax.transData.transform(points.get_offsets())
        # With zero jitter, each horizontal strip is one occupied cell.
        _, rows, counts = np.unique(
            np.floor(pixels[:, 1] / width), return_inverse=True, return_counts=True
        )
        overlap = np.percentile(counts[rows], 95)
        assert points.get_alpha() == pytest.approx(1 - 0.1 ** (1 / overlap))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("point_hue", [None, "segment"])
def test_plot_box_scatter_show_mean(point_hue):
    data = pd.DataFrame(
        {
            "group": ["B", "A", "A", "A", "A", "B"],
            "value": [4, 1, 1, 10, np.nan, 8],
            "segment": ["X", "X", "Y", "X", "Y", "Y"],
        }
    )
    fig, ax = plot_box_scatter(
        data, "group", "value", point_hue=point_hue, show_mean=True
    )
    try:
        markers = [line for line in ax.lines if line.get_marker() == "D"]
        assert len(markers) == 2
        for marker, box, expected_mean in zip(markers, ax.patches, [4, 6]):
            np.testing.assert_allclose(marker.get_ydata(), [expected_mean])
            np.testing.assert_allclose(
                marker.get_markeredgecolor(), box.get_edgecolor()
            )
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert sorted(labels) == (["Mean", "X", "Y"] if point_hue else ["Mean"])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("segments", "mean_label"),
    [
        (["Mean"], "Group mean"),
        (["Mean", "Group mean"], "Group mean (2)"),
        (["Mean", "Group mean", "Group mean (2)"], "Group mean (3)"),
    ],
)
def test_plot_box_scatter_mean_legend_preserves_categories(segments, mean_label):
    data = pd.DataFrame({"group": "A", "value": range(len(segments)), "hue": segments})
    fig, ax = plot_box_scatter(data, "group", "value", point_hue="hue", show_mean=True)
    try:
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert sorted(labels) == sorted([*segments, mean_label])
        (diamond,) = [line for line in ax.lines if line.get_marker() == "D"]
        assert diamond.get_label() == mean_label
    finally:
        plt.close(fig)


def test_plot_distribution_over_time_missing_point_hue(time_series_data):
    """Test that plot_distribution_over_time handles missing point_hue column correctly."""
    from mlarena.utils.plot_utils import plot_distribution_over_time

    # Given: Data without the specified point_hue column
    data = time_series_data.drop(columns=["group"])

    # When: We try to plot with a non-existent point_hue
    with pytest.warns(
        UserWarning, match="point_hue column 'non_existent_column' not found"
    ) as warn_record:
        fig, ax = plot_distribution_over_time(
            data=data, x="date", y="values", freq="MS", point_hue="non_existent_column"
        )

    # Then: Should raise a warning and create plot without point_hue
    assert len(warn_record) == 1  # Should raise exactly one warning
    assert "Proceeding with plot without point_hue coloring" in str(
        warn_record[0].message
    )

    # Verify the plot was created with default styling (no point_hue coloring)
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points

    # All points should have the same color (no point_hue coloring)
    unique_colors = set(tuple(color) for color in scatter_points[0].get_facecolors())
    assert len(unique_colors) == 1

    plt.close(fig)


def test_plot_distribution_over_time_without_point_hue(time_series_data):
    """Test that plot_distribution_over_time works correctly when point_hue is not specified."""
    from mlarena.utils.plot_utils import plot_distribution_over_time

    # When: We plot without specifying point_hue
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Convert warnings to errors
        fig, ax = plot_distribution_over_time(
            data=time_series_data, x="date", y="values", freq="MS"
        )

    # Then: Should create plot without any warnings
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points

    # All points should have the same color
    unique_colors = set(tuple(color) for color in scatter_points[0].get_facecolors())
    assert len(unique_colors) == 1

    plt.close(fig)


def test_plot_distribution_over_time_with_valid_point_hue(time_series_data):
    """Test that plot_distribution_over_time works correctly with valid point_hue column."""
    from mlarena.utils.plot_utils import plot_distribution_over_time

    # When: We plot with a valid point_hue column
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Convert warnings to errors
        fig, ax = plot_distribution_over_time(
            data=time_series_data, x="date", y="values", freq="MS", point_hue="group"
        )

    # Then: Should create plot with point_hue coloring
    scatter_points = [
        c
        for c in ax.collections
        if isinstance(c, plt.matplotlib.collections.PathCollection)
    ]
    assert len(scatter_points) > 0  # Should have scatter points

    # Get all unique colors across all scatter collections
    all_colors = set()
    for points in scatter_points:
        colors = points.get_facecolors()
        all_colors.update(tuple(color) for color in colors)

    # Should have two unique colors for 'A' and 'B'
    assert len(all_colors) == 2

    plt.close(fig)


@pytest.fixture
def unequal_variance_data():
    """Create sample data with unequal variances for Welch ANOVA testing."""
    np.random.seed(42)

    # Group A: small variance
    group_a = np.random.normal(loc=10, scale=1, size=20)

    # Group B: medium variance
    group_b = np.random.normal(loc=12, scale=3, size=15)

    # Group C: large variance
    group_c = np.random.normal(loc=8, scale=5, size=25)

    data = pd.DataFrame(
        {
            "category": ["A"] * 20 + ["B"] * 15 + ["C"] * 25,
            "values": np.concatenate([group_a, group_b, group_c]),
        }
    )
    return data


def test_plot_box_scatter_welch_anova_basic(unequal_variance_data):
    """Test basic Welch ANOVA functionality in plot_box_scatter."""
    # When: We perform Welch ANOVA
    fig, ax = plot_box_scatter(
        data=unequal_variance_data, x="category", y="values", stat_test="welch"
    )

    # Then: Plot should be created successfully
    assert fig is not None
    assert ax is not None

    # Should have annotation on the plot (since show_stat_test defaults to True when stat_test is specified)
    annotations = [child for child in ax.get_children() if hasattr(child, "get_text")]
    annotation_texts = [
        ann.get_text() for ann in annotations if hasattr(ann, "get_text")
    ]
    welch_annotations = [text for text in annotation_texts if "Welch's ANOVA" in text]
    assert len(welch_annotations) > 0

    plt.close(fig)


def test_plot_box_scatter_welch_anova_return_stats(unequal_variance_data):
    """Test Welch ANOVA with return_stats=True."""
    # When: We perform Welch ANOVA and request stats
    fig, ax, results = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        return_stats=True,
    )

    # Then: Should return results with proper structure
    assert "summary_table" in results
    assert "stat_test" in results

    # Check summary table structure
    summary_df = results["summary_table"]
    assert isinstance(summary_df, pd.DataFrame)
    assert set(summary_df.columns) == {"category", "n", "mean", "median", "sd"}
    assert len(summary_df) == 3  # Three groups

    # Check statistical test results
    stat_test_results = results["stat_test"]
    assert stat_test_results["method"] == "welch"
    assert "statistic" in stat_test_results
    assert "p_value" in stat_test_results
    assert "effect_size" in stat_test_results

    # Statistical values should be numeric
    assert isinstance(stat_test_results["statistic"], (int, float))
    assert isinstance(stat_test_results["p_value"], (int, float))
    assert isinstance(stat_test_results["effect_size"], (int, float))

    # P-value should be between 0 and 1
    assert 0 <= stat_test_results["p_value"] <= 1

    plt.close(fig)


def test_plot_box_scatter_welch_anova_stats_only(unequal_variance_data):
    """Test Welch ANOVA with stats_only=True."""
    # When: We request only statistics without plotting
    results = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        stats_only=True,
    )

    # Then: Should return only results dictionary
    assert isinstance(results, dict)
    assert "summary_table" in results
    assert "stat_test" in results

    # Check statistical test results
    stat_test_results = results["stat_test"]
    assert stat_test_results["method"] == "welch"
    assert "statistic" in stat_test_results
    assert "p_value" in stat_test_results
    assert "effect_size" in stat_test_results


def test_plot_box_scatter_welch_anova_no_show_stat_test(unequal_variance_data):
    """Test Welch ANOVA with show_stat_test=False."""
    # When: We perform Welch ANOVA but don't want to show the test on plot
    fig, ax = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        show_stat_test=False,
    )

    # Then: Plot should be created without statistical annotation
    annotations = [child for child in ax.get_children() if hasattr(child, "get_text")]
    annotation_texts = [
        ann.get_text() for ann in annotations if hasattr(ann, "get_text")
    ]
    welch_annotations = [text for text in annotation_texts if "Welch's ANOVA" in text]
    assert len(welch_annotations) == 0

    plt.close(fig)


def test_plot_box_scatter_welch_anova_zero_variance_warning():
    """Test Welch ANOVA behavior with zero variance groups."""
    # Given: Data with one group having zero variance
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "category": ["A"] * 10 + ["B"] * 10 + ["C"] * 10,
            "values": [5.0] * 10
            + list(np.random.normal(10, 2, 10))
            + list(np.random.normal(15, 3, 10)),
        }
    )

    # When: We perform Welch ANOVA with zero variance group
    # Note: Zero variance groups will cause NaN results, which is mathematically correct
    # Suppress expected RuntimeWarnings from statsmodels division by zero
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in divide",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
        )

        fig, ax, results = plot_box_scatter(
            data=data, x="category", y="values", stat_test="welch", return_stats=True
        )

    # Then: Should still compute results (though they may be NaN due to zero variance)
    assert "stat_test" in results
    assert results["stat_test"]["method"] == "welch"

    # With zero variance groups, NaN results are mathematically correct
    # This is expected behavior, not an error
    stat_result = results["stat_test"]
    # We just verify that the statistical test was attempted and returned some result
    assert "statistic" in stat_result
    assert "p_value" in stat_result
    assert "effect_size" in stat_result

    plt.close(fig)


def test_plot_box_scatter_welch_vs_anova_different_results(unequal_variance_data):
    """Test that Welch ANOVA gives different results than regular ANOVA for unequal variances."""
    # When: We perform both regular ANOVA and Welch ANOVA
    anova_results = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="anova",
        stats_only=True,
    )

    welch_results = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        stats_only=True,
    )

    # Then: Results should be different (due to unequal variances)
    anova_stat = anova_results["stat_test"]["statistic"]
    welch_stat = welch_results["stat_test"]["statistic"]

    anova_p = anova_results["stat_test"]["p_value"]
    welch_p = welch_results["stat_test"]["p_value"]

    # Statistics should be different (allowing for small numerical differences)
    assert abs(anova_stat - welch_stat) > 0.001
    assert abs(anova_p - welch_p) > 0.001


def test_plot_box_scatter_welch_anova_effect_size_bounds(unequal_variance_data):
    """Test that Welch ANOVA effect size is within reasonable bounds."""
    # When: We perform Welch ANOVA
    results = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        stats_only=True,
    )

    # Then: Effect size should be between 0 and 1 for omega squared approximation
    effect_size = results["stat_test"]["effect_size"]
    assert 0 <= effect_size <= 1


def test_plot_box_scatter_welch_anova_annotation_content(unequal_variance_data):
    """Test that Welch ANOVA annotation contains correct content."""
    # When: We perform Welch ANOVA with annotation
    fig, ax = plot_box_scatter(
        data=unequal_variance_data,
        x="category",
        y="values",
        stat_test="welch",
        show_stat_test=True,
    )

    # Then: Annotation should contain Welch-specific text
    annotations = [child for child in ax.get_children() if hasattr(child, "get_text")]
    annotation_texts = [
        ann.get_text() for ann in annotations if hasattr(ann, "get_text")
    ]
    welch_annotations = [text for text in annotation_texts if "Welch's ANOVA" in text]

    assert len(welch_annotations) > 0

    # Check that the annotation contains expected elements
    annotation_text = welch_annotations[0]
    assert "Welch's ANOVA" in annotation_text
    assert "ω²" in annotation_text  # Omega squared symbol
    assert "p" in annotation_text.lower()

    plt.close(fig)

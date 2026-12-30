
"""Visualisation utilities for GMM-based customer segmentation.

Theme:
- Background: Black
- Primary accent: Pink
- Typography: White
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# 1. VISUALISATION THEME: Consistent project-wide styling

BACKGROUND = "#0D0D0D"
PINK = "#EC4899"
LIGHT_PINK = "#F9A8D4"
DARK_PINK = "#831843"
WHITE = "#FFFFFF"
GREY = "#A3A3A3"


def set_visualisation_theme():
    """Apply a consistent pink, black and white plotting theme."""

    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "axes.edgecolor": WHITE,
        "axes.labelcolor": WHITE,
        "axes.titlecolor": WHITE,
        "xtick.color": WHITE,
        "ytick.color": WHITE,
        "text.color": WHITE,
        "grid.color": GREY,
        "grid.alpha": 0.20,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.titlesize": 16,
        "legend.facecolor": BACKGROUND,
        "legend.edgecolor": GREY,
        "savefig.facecolor": BACKGROUND,
    })


def style_axis(ax):
    """Apply consistent axis styling."""

    ax.set_facecolor(BACKGROUND)

    for spine in ax.spines.values():
        spine.set_color(GREY)
        spine.set_alpha(0.5)

    ax.tick_params(colors=WHITE)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)

    ax.grid(
        True,
        color=GREY,
        alpha=0.20,
        linestyle="--"
    )


# 2. RFM DISTRIBUTION PLOTS: Understand customer feature distributions

def plot_rfm_distributions(rfm):
    """
    Plot the distributions of Recency, Frequency and Monetary.

    Parameters
    ----------
    rfm : pd.DataFrame
        Customer-level RFM dataset.

    Returns
    -------
    matplotlib.figure.Figure
    """

    required = ["Recency", "Frequency", "Monetary"]

    missing = [column for column in required if column not in rfm.columns]

    if missing:
        raise ValueError(f"Missing RFM columns: {missing}")

    set_visualisation_theme()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    fig.suptitle(
        "Customer RFM Distributions",
        color=WHITE,
        fontweight="bold"
    )

    for column, ax in zip(required, axes):

        sns.histplot(
            data=rfm,
            x=column,
            kde=True,
            color=PINK,
            edgecolor=WHITE,
            alpha=0.75,
            ax=ax
        )

        ax.set_title(f"{column} Distribution")
        ax.set_xlabel(column)
        ax.set_ylabel("Number of Customers")

        style_axis(ax)

    plt.tight_layout()

    return fig


# 3. GMM MODEL SELECTION: Compare AIC and BIC


def plot_gmm_model_selection(results):
    """
    Plot AIC and BIC against the number of GMM components.

    Parameters
    ----------
    results : list of dict
        Output from select_gmm_components().

        Expected keys:
        n_components, aic, bic

    Returns
    -------
    matplotlib.figure.Figure
    """

    required = {"n_components", "aic", "bic"}

    if not results:
        raise ValueError("Model selection results cannot be empty.")

    results_df = pd.DataFrame(results)

    missing = required.difference(results_df.columns)

    if missing:
        raise ValueError(
            f"Missing model selection fields: {sorted(missing)}"
        )

    set_visualisation_theme()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        results_df["n_components"],
        results_df["aic"],
        marker="o",
        markersize=8,
        linewidth=2,
        color=PINK,
        label="AIC"
    )

    ax.plot(
        results_df["n_components"],
        results_df["bic"],
        marker="s",
        markersize=8,
        linewidth=2,
        color=LIGHT_PINK,
        label="BIC"
    )

    ax.set_title(
        "GMM Model Selection: AIC vs BIC",
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Number of Gaussian Components")
    ax.set_ylabel("Information Criterion Score")

    ax.set_xticks(results_df["n_components"])

    ax.legend(
        facecolor=BACKGROUND,
        edgecolor=GREY,
        labelcolor=WHITE
    )

    style_axis(ax)

    plt.tight_layout()

    return fig


# 4. CUSTOMER SEGMENTATION SCATTERPLOT: Visualise GMM cluster assignments

def plot_customer_segments(
    rfm,
    x="Recency",
    y="Monetary"
):
    """
    Visualise customer clusters using two selected RFM features.

    Parameters
    ----------
    rfm : pd.DataFrame
        Customer-level RFM data containing a Segment column.

    x : str
        Feature for the x-axis.

    y : str
        Feature for the y-axis.

    Returns
    -------
    matplotlib.figure.Figure
    """

    required = [x, y, "Segment"]

    missing = [column for column in required if column not in rfm.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    set_visualisation_theme()

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.scatterplot(
        data=rfm,
        x=x,
        y=y,
        hue="Segment",
        palette="husl",
        alpha=0.75,
        s=55,
        edgecolor=WHITE,
        linewidth=0.2,
        ax=ax
    )

    ax.set_title(
        "Customer Segmentation Using Gaussian Mixture Models",
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(x)
    ax.set_ylabel(y)

    legend = ax.legend(
        title="Customer Segment",
        facecolor=BACKGROUND,
        edgecolor=GREY
    )

    if legend:
        legend.get_title().set_color(WHITE)

        for text in legend.get_texts():
            text.set_color(WHITE)

    style_axis(ax)

    plt.tight_layout()

    return fig


# 5. RFM CLUSTER PROFILE HEATMAP: Compare segment characteristics

def plot_rfm_cluster_profiles(rfm):
    """
    Plot median RFM profiles for each customer segment.

    Values are standardised across segment medians for each
    feature to make relative differences easier to compare.

    Parameters
    ----------
    rfm : pd.DataFrame
        Customer-level RFM data containing a Segment column.

    Returns
    -------
    matplotlib.figure.Figure
    """

    required = [
        "Recency",
        "Frequency",
        "Monetary",
        "Segment"
    ]

    missing = [column for column in required if column not in rfm.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    set_visualisation_theme()

    # Calculate median RFM values for each segment.
    cluster_profiles = (
        rfm.groupby("Segment")[
            ["Recency", "Frequency", "Monetary"]
        ]
        .median()
    )

    # Standardise feature values across segment profiles.
    profile_std = cluster_profiles.std(ddof=0).replace(0, 1)

    profile_mean = cluster_profiles.mean()

    scaled_profiles = (
        cluster_profiles - profile_mean
    ) / profile_std

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        scaled_profiles,
        annot=True,
        fmt=".2f",
        cmap="RdPu",
        center=0,
        linewidths=1,
        linecolor=BACKGROUND,
        cbar_kws={
            "label": "Relative Standardised Profile"
        },
        annot_kws={
            "color": WHITE,
            "fontsize": 11,
            "fontweight": "bold"
        },
        ax=ax
    )

    ax.set_title(
        "Customer Segment RFM Profiles",
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("RFM Features")
    ax.set_ylabel("Customer Segment")

    ax.tick_params(colors=WHITE)

    colorbar = ax.collections[0].colorbar
    colorbar.ax.yaxis.label.set_color(WHITE)
    colorbar.ax.tick_params(colors=WHITE)

    style_axis(ax)

    plt.tight_layout()

    return fig
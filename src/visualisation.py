"""Customer segmentation visualisation utilities."""
import matplotlib.pyplot as plt
import seaborn as sns

def plot_rfm_distributions(rfm):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for column, ax in zip(["Recency", "Frequency", "Monetary"], axes):
        sns.histplot(rfm[column], kde=True, ax=ax)
        ax.set_title(f"{column} distribution")
    plt.tight_layout()
    return fig

def plot_customer_segments(rfm, x="Recency", y="Monetary"):
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=rfm, x=x, y=y, hue="Segment", ax=ax)
    ax.set_title("Customer segments")
    return fig

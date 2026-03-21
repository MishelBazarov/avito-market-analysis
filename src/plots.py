import os
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

def price_distribution(df):
    plt.figure(figsize=(10, 6))
    df["price"].hist(bins=100)
    plt.title("Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Count")

    path = f"{FIGURES_DIR}/price_distribution.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def price_distribution_log(df):
    plt.figure(figsize=(10, 6))
    df["price"].hist(bins=100, log=True)
    plt.title("Price Distribution (Log Scale)")
    plt.xlabel("Price")
    plt.ylabel("Count (log)")

    path = f"{FIGURES_DIR}/price_distribution_log.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def top_categories_plot(df):
    plt.figure(figsize=(10, 6))
    (
        df.groupby("category_name")["price"]
        .median()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
        .plot(kind="barh")
    )
    plt.title("Top 10 Categories by Median Price")
    plt.xlabel("Median Price")

    path = f"{FIGURES_DIR}/top_categories.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def top_regions_plot(df):
    plt.figure(figsize=(10, 6))
    (
        df.groupby("region")["price"]
        .median()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
        .plot(kind="barh")
    )
    plt.title("Top 10 Regions by Median Price")
    plt.xlabel("Median Price")

    path = f"{FIGURES_DIR}/top_regions.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def category_region_heatmap(df):
    pivot = (
        df.pivot_table(
            values="price",
            index="category_name",
            columns="region",
            aggfunc="median",
        )
        .loc[df["category_name"].value_counts().head(5).index,
             df["region"].value_counts().head(5).index]
    )

    plt.figure(figsize=(12, 6))
    sns.heatmap(pivot, cmap="coolwarm")
    plt.title("Category × Region Median Price Heatmap")

    path = f"{FIGURES_DIR}/category_region_heatmap.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path
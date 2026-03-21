#%%
from src.load_data import load_data
from src.preprocess import clean_data
from src.plots import (
    price_distribution,
    price_distribution_log,
    top_categories_plot,
    top_regions_plot,
    category_region_heatmap,
)
from src.pdf_report import build_pdf
#%%
def main():
    df = load_data()
    df_clean = clean_data(df)

    images = [
        (price_distribution(df_clean), "Price Distribution"),
        (price_distribution_log(df_clean), "Price Distribution (Log Scale)"),
        (top_categories_plot(df_clean), "Top Categories by Median Price"),
        (top_regions_plot(df_clean), "Top Regions by Median Price"),
        (category_region_heatmap(df_clean), "Category × Region Analysis"),
    ]

    build_pdf("reports/avito_market_analysis.pdf", images)

if __name__ == "__main__":
    main()
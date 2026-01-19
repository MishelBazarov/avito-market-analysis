Avito Marketplace Price Analysis

Project Overview

This project presents an exploratory data analysis (EDA) of the Avito marketplace dataset with a focus on pricing patterns across product categories and regions.

The goal of the analysis is to understand how prices are distributed, identify key factors influencing pricing, and derive business-relevant insights using robust statistical methods.


Key Objectives
	•	Analyze price distribution and detect outliers
	•	Compare pricing across product categories
	•	Explore regional price differences
	•	Examine Category × Region interactions
	•	Produce clear business conclusions and recommendations


Dataset
	•	Source: Avito marketplace dataset (Kaggle)
	•	Size: approximately 200,000 listings
	•	Key features:
	•	price
	•	category_name
	•	region
	•	listing metadata


Analysis Workflow

1. Data Loading and Cleaning
	•	Removed listings with missing or zero prices
	•	Filtered extreme price outliers
	•	Ensured data consistency for analysis

2. Price Distribution Analysis
	•	Identified a highly right-skewed price distribution
	•	Demonstrated why median price is more reliable than mean
	•	Visualized raw and log-scaled price distributions

3. Category Analysis
	•	Compared median prices across product categories
	•	Identified high-price and low-price segments
	•	Highlighted structurally different market segments

4. Region Analysis
	•	Analyzed regional median prices
	•	Identified the most expensive and most affordable regions
	•	Discussed the influence of category composition on regional pricing

5. Category × Region Analysis
	•	Built pivot tables with median prices
	•	Visualized interactions using heatmaps
	•	Revealed localized pricing patterns within the same categories


Key Insights
	•	The Avito marketplace is not a single homogeneous market but a set of distinct sub-markets.
	•	Price distribution is highly skewed, making median a robust analytical metric.
	•	Pricing depends strongly on both product category and region.
	•	Regional price differences are partially driven by category mix.
	•	Aggregated analysis can hide important local effects, which are revealed through segmented analysis.


Business Conclusions
	•	Robust statistics and segmentation are essential for marketplace analysis.
	•	Category-specific and region-specific strategies are required for pricing decisions.
	•	Local market conditions significantly influence listing prices.


Recommendations and Next Steps
	•	Perform deeper category-specific regional analysis
	•	Incorporate demand-related metrics such as views and contacts
	•	Apply price normalization techniques
	•	Build baseline predictive models
	•	Extend analysis with temporal data if available


Tools and Technologies
	•	Python
	•	Pandas, NumPy
	•	Matplotlib, Seaborn
	•	Jupyter Notebook


Project Structure
├── notebooks/
│   └── avito_price_analysis.ipynb
├── README.md


Author

Aspiring Data Analyst / Business Analyst
Location: Saint Petersburg
Background: Programming Engineering (GUAP)

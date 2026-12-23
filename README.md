# Predicting House Prices

My second machine learning project: predicting house price from floor area with linear regression.

## How it works

1. Loads `home_dataset.csv` (59 rows) with pandas.
2. Holds back 20% of the data for testing.
3. Fits a scikit-learn `LinearRegression` model on the rest.
4. Plots the predictions against the actual values with Matplotlib.

## Result

On the 12 held-out rows, the model scores **R² = 0.90**, with a mean absolute error of about $143,000.

The dataset is small and uses only size. Location, age and condition would all matter in a realistic model.

## Run it

```bash
pip install numpy pandas matplotlib scikit-learn
python main.py
```

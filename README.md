# Ames House Price Prediction

Predicting the sale price of a house from 79 property features with a neural network. Built during my data-science internship at MERSYS LLC.

**Stack:** Python · pandas · scikit-learn · TensorFlow / Keras

## Data

[Ames Housing](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Kaggle): 1,460 houses sold in Ames, Iowa, with 79 features: size, quality, location, year built, garage, basement and more. Sale prices range from \$35k to \$755k (mean ≈ \$181k).

## Approach

1. **Encoding:** categories with a natural order (e.g. lot shape, quality grades) mapped to ordered integer codes; the remaining text columns label-encoded.
2. **Missing values:** filled with the column mean.
3. **Scaling:** `StandardScaler` on all 79 features; 80 / 20 train / validation split.
4. **Model:** fully connected network (128 → 64 → 32 → 16 → 8 → 1, ReLU), trained with Adam on mean squared error, **early stopping** (patience 20) and checkpointing of the best epoch.

## Result

| Metric | Validation set (292 houses) |
|---|---|
| RMSE | **≈ \$32,800** |

That is roughly 18 % of the average sale price.

## What I'd improve

- Compare against simpler baselines (linear regression, random forest, gradient boosting). On 1,460 rows tree ensembles often beat a neural network.
- Predict `log(SalePrice)`: prices are right-skewed, and the Kaggle competition scores on log error.
- Use one-hot encoding for unordered categories (label encoding invents an order) and cross-validation instead of a single split.

## Files

| File | Description |
|---|---|
| `ames_house_prices.ipynb` | Full analysis and model training |
| `train.csv` | Training data |
| `data_description.txt` | Description of all 79 features |
| `best_model.h5` | Best Keras model (lowest validation loss) |
| `submission.csv` | Predictions for the Kaggle test set |

## Run it

Download `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) into this folder, then:

```bash
pip install -r requirements.txt
jupyter notebook ames_house_prices.ipynb
```

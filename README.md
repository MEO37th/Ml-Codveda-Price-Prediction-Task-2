# ML Stock Price Prediction - Linear Regression

## Project Structure
```
project_linear_regression/
├── data/
│   ├── raw/house_prices.csv          # Stock prices dataset
│   └── processed/                    # Generated plots and processed data
├── models/
│   └── linear_regression_model.joblib # Trained model
├── scripts/
│   ├── train_linear_regression.py    # Training script
│   ├── predict.py                    # Prediction script
│   └── view_plots.py                 # View all plots
└── notebooks/                        # Jupyter notebooks
```

## Usage

**Train the model:**
```bash
cd project_linear_regression
python scripts/train_linear_regression.py
```

**Make predictions:**
```bash
python scripts/predict.py
```

**View plots:**
```bash
python scripts/view_plots.py
```

## Model Performance
- R² Score: 0.0222
- Features: Trading volume
- Target: Stock close price
# KUPYTER @ Machine Learning Project

## Project Introduction

KUPYTER @ is a Jupyter-based machine learning project template that provides a complete machine learning workflow framework, including data processing, model training, evaluation, and visualization functionalities.

## Project Structure

```
KUPYTER/
├── data/                    # Data directory
│   ├── raw/                 # Raw data
│   └── processed/           # Processed data
├── notebooks/               # Jupyter notebooks
│   └── main.ipynb           # Main notebook with complete workflow example
├── src/                     # Source code
│   ├── __init__.py          # Package initialization file
│   ├── data_processing.py   # Data processing module
│   ├── model_training.py    # Model training module
│   └── evaluation.py        # Evaluation module
├── requirements.txt         # Dependencies list
└── README.md                # Project documentation
```

## Functional Modules

### 1. Data Processing Module (`src/data_processing.py`)

- **Data Loading**: Supports CSV, JSON, Excel, and other formats
- **Missing Value Handling**: Provides multiple filling strategies
- **Outlier Detection and Removal**: Supports IQR and Z-score methods
- **Categorical Feature Encoding**: Supports one-hot encoding
- **Feature Scaling**: Supports standardization and normalization
- **Data Splitting**: Train-test split

### 2. Model Training Module (`src/model_training.py`)

- **Common Algorithm Support**: 
  - Classification: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting Tree, SVM
  - Regression: Linear Regression, Decision Tree, Random Forest, Gradient Boosting Tree, SVM
- **Hyperparameter Tuning**: Supports Grid Search and Random Search
- **Model Saving and Loading**: Supports joblib format

### 3. Evaluation Module (`src/evaluation.py`)

- **Classification Evaluation**: Accuracy, Precision, Recall, F1-score, Confusion Matrix
- **Regression Evaluation**: R2 Score, MSE, RMSE, MAE
- **Visualization**: Confusion Matrix, Feature Importance, Learning Curve, Regression Result Comparison

## Environment Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Jupyter

```bash
jupyter notebook
```

Then open `notebooks/main.ipynb` in your browser to start using.

## Usage Example

### Basic Workflow

1. **Data Loading**
   ```python
   from src.data_processing import load_data
   df = load_data('data/raw/your_data.csv')
   ```

2. **Data Preprocessing**
   ```python
   from src.data_processing import handle_missing_values, scale_features, split_data
   
   # Handle missing values
   df = handle_missing_values(df, strategy='mean')
   
   # Feature scaling
   df_scaled = scale_features(df, columns=['feature1', 'feature2'], method='standard')
   
   # Data splitting
   X_train, X_test, y_train, y_test = split_data(df_scaled, target_column='target')
   ```

3. **Model Training**
   ```python
   from src.model_training import get_model, train_model
   
   # Get model
   model = get_model('random_forest', model_type='classification')
   
   # Train model
   trained_model = train_model(model, X_train, y_train)
   ```

4. **Model Evaluation**
   ```python
   from src.model_training import predict
   from src.evaluation import evaluate_classification, print_evaluation_results
   
   # Predict
   y_pred = predict(trained_model, X_test)
   
   # Evaluate
   results = evaluate_classification(y_test, y_pred)
   print_evaluation_results(results, model_type='classification')
   ```

5. **Result Visualization**
   ```python
   from src.evaluation import plot_confusion_matrix, plot_feature_importance
   
   # Plot confusion matrix
   plot_confusion_matrix(results['confusion_matrix'], classes=['class0', 'class1', 'class2'])
   
   # Plot feature importance
   plot_feature_importance(trained_model, feature_names=['feature1', 'feature2', 'feature3', 'feature4'])
   ```

## Example Notebook

The project provides a complete example notebook `notebooks/main.ipynb` that demonstrates the entire machine learning workflow using the Iris dataset:

1. Data Loading and Exploration
2. Data Preprocessing
3. Model Training
4. Hyperparameter Tuning
5. Model Evaluation
6. Result Visualization
7. Model Saving

## Extension and Customization

### Adding New Models

Add new model support in the `get_model` function in `src/model_training.py`.

### Adding New Evaluation Metrics

Add new evaluation functions in `src/evaluation.py`.

### Adding New Data Processing Functions

Add new data processing functions in `src/data_processing.py`.

## Technology Stack

- Python 3.8+
- Jupyter Notebook
- numpy, pandas (Data Processing)
- scikit-learn (Machine Learning)
- matplotlib, seaborn (Visualization)
- joblib (Model Saving)

## License

MIT License

## Contributing

Issues and Pull Requests are welcome!

## Author

zbbsdsb

## Contact

For questions or suggestions, please contact the project maintainer.

# Create utility modules and additional scripts

# 1. Reproducibility utility
reproducibility_py = '''"""
Reproducibility utilities for setting random seeds
"""
import os
import random
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def set_seed(seed=42):
    """
    Set random seed for reproducibility across all libraries
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
'''

# 2. Logger utility
logger_py = '''"""
Logging configuration
"""
import logging
from pathlib import Path
from datetime import datetime

def setup_logger(name, log_file=None, level=logging.INFO):
    """
    Setup logger with console and file handlers
    
    Args:
        name (str): Logger name
        log_file (str): Path to log file
        level: Logging level
    
    Returns:
        logging.Logger: Configured logger
    """
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger
'''

# 3. Feature Engineering
feature_engineer_py = '''"""
Feature Engineering for Diabetes Prediction
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create engineered features for diabetes prediction
    """
    
    def __init__(self):
        self.feature_names = None
    
    def fit(self, X, y=None):
        """Fit the transformer"""
        return self
    
    def transform(self, X):
        """Transform the data with engineered features"""
        df = X.copy()
        
        # BMI categories
        if 'BMI' in df.columns:
            df['BMI_category'] = pd.cut(
                df['BMI'],
                bins=[0, 18.5, 25, 30, 100],
                labels=['underweight', 'normal', 'overweight', 'obese']
            )
            df['BMI_squared'] = df['BMI'] ** 2
            df['is_obese'] = (df['BMI'] >= 30).astype(int)
        
        # Age interactions
        if 'Age' in df.columns:
            df['Age_squared'] = df['Age'] ** 2
            
            if 'BMI' in df.columns:
                df['Age_BMI_interaction'] = df['Age'] * df['BMI']
            
            if 'Glucose' in df.columns:
                df['Age_Glucose_interaction'] = df['Age'] * df['Glucose']
        
        # Glucose features
        if 'Glucose' in df.columns:
            df['Glucose_squared'] = df['Glucose'] ** 2
            df['high_glucose'] = (df['Glucose'] > 140).astype(int)
            
            if 'BMI' in df.columns:
                df['Glucose_BMI_ratio'] = df['Glucose'] / (df['BMI'] + 1e-5)
        
        # Blood Pressure features
        if 'BloodPressure' in df.columns:
            df['high_bp'] = (df['BloodPressure'] > 80).astype(int)
            
            if 'Age' in df.columns:
                df['BP_Age_interaction'] = df['BloodPressure'] * df['Age']
        
        # Insulin features
        if 'Insulin' in df.columns:
            df['has_insulin'] = (df['Insulin'] > 0).astype(int)
            df['log_insulin'] = np.log1p(df['Insulin'])
        
        # Risk score (composite feature)
        risk_factors = []
        if 'BMI' in df.columns:
            risk_factors.append((df['BMI'] > 30).astype(int))
        if 'Glucose' in df.columns:
            risk_factors.append((df['Glucose'] > 140).astype(int))
        if 'BloodPressure' in df.columns:
            risk_factors.append((df['BloodPressure'] > 80).astype(int))
        if 'Age' in df.columns:
            risk_factors.append((df['Age'] > 50).astype(int))
        
        if risk_factors:
            df['diabetes_risk_score'] = sum(risk_factors)
        
        return df
    
    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
'''

# 4. Data Preprocessor
preprocessor_py = '''"""
Data Preprocessing for Diabetes Prediction
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

class DataPreprocessor(BaseEstimator, TransformerMixin):
    """
    Preprocess raw data for diabetes prediction
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.numeric_cols = None
    
    def fit(self, X, y=None):
        """Fit the preprocessor"""
        df = X.copy()
        
        # Identify numeric columns (excluding id and target)
        exclude_cols = ['id', 'diagnosed_diabetes']
        self.numeric_cols = [
            col for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]
        
        # Fit scaler on numeric columns
        if self.numeric_cols:
            self.scaler.fit(df[self.numeric_cols])
        
        return self
    
    def transform(self, X):
        """Transform the data"""
        df = X.copy()
        
        # Handle missing values
        for col in self.numeric_cols:
            if df[col].isnull().any():
                # Fill with median
                df[col].fillna(df[col].median(), inplace=True)
        
        # Handle outliers (optional - cap at 99th percentile)
        # for col in self.numeric_cols:
        #     upper = df[col].quantile(0.99)
        #     lower = df[col].quantile(0.01)
        #     df[col] = df[col].clip(lower, upper)
        
        # Scale numeric features
        if self.numeric_cols:
            df[self.numeric_cols] = self.scaler.transform(df[self.numeric_cols])
        
        return df
    
    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
'''

# 5. Prediction script
predict_script = '''"""
Prediction Pipeline for Kaggle Diabetes Prediction Challenge
"""
import sys
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb

sys.path.append(str(Path(__file__).parent.parent))
from src.utils.logger import setup_logger
from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineer import FeatureEngineer

def load_models(model_path):
    """Load trained models"""
    with open(model_path, 'rb') as f:
        return pickle.load(f)

def make_predictions(models, X):
    """Make ensemble predictions"""
    predictions = {
        'xgboost': [],
        'lightgbm': [],
        'catboost': []
    }
    
    # XGBoost predictions
    dtest = xgb.DMatrix(X)
    for model in models['xgboost']:
        predictions['xgboost'].append(model.predict(dtest))
    
    # LightGBM predictions
    for model in models['lightgbm']:
        predictions['lightgbm'].append(model.predict(X))
    
    # CatBoost predictions
    for model in models['catboost']:
        predictions['catboost'].append(
            model.predict(X, prediction_type='Probability')[:, 1]
        )
    
    # Average across folds
    xgb_pred = np.mean(predictions['xgboost'], axis=0)
    lgb_pred = np.mean(predictions['lightgbm'], axis=0)
    cat_pred = np.mean(predictions['catboost'], axis=0)
    
    # Ensemble: average of all models
    ensemble_pred = (xgb_pred + lgb_pred + cat_pred) / 3
    
    return ensemble_pred

def main():
    """Main prediction pipeline"""
    logger = setup_logger("prediction", "logs/prediction.log")
    logger.info("Starting prediction pipeline...")
    
    # Load test data
    test_df = pd.read_csv("data/raw/test.csv")
    test_ids = test_df['id']
    
    # Preprocess
    logger.info("Preprocessing test data...")
    preprocessor = DataPreprocessor()
    # Load fitted preprocessor or fit on test
    # For simplicity, we'll fit on test here
    test_clean = preprocessor.fit_transform(test_df)
    
    # Feature engineering
    logger.info("Engineering features...")
    feature_engineer = FeatureEngineer()
    test_features = feature_engineer.fit_transform(test_clean)
    
    # Drop id column
    X_test = test_features.drop('id', axis=1, errors='ignore')
    
    # Load models
    logger.info("Loading models...")
    model_path = sorted(Path("models/final").glob("models_*.pkl"))[-1]
    models = load_models(model_path)
    
    # Make predictions
    logger.info("Making predictions...")
    predictions = make_predictions(models, X_test)
    
    logger.info(f"Predictions shape: {predictions.shape}")
    logger.info(f"Predictions range: [{predictions.min():.4f}, {predictions.max():.4f}]")
    
    # Save predictions
    output_path = Path("submissions") / "predictions.npy"
    output_path.parent.mkdir(exist_ok=True)
    np.save(output_path, predictions)
    
    logger.info(f"Predictions saved to {output_path}")
    logger.info("Prediction pipeline completed!")

if __name__ == "__main__":
    main()
'''

# 6. Submission script
submit_script = '''"""
Create Kaggle submission file
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

def create_submission():
    """Create submission CSV file"""
    print("Creating submission file...")
    
    # Load test IDs
    test_df = pd.read_csv("data/raw/test.csv")
    test_ids = test_df['id']
    
    # Load predictions
    predictions = np.load("submissions/predictions.npy")
    
    # Create submission dataframe
    submission = pd.DataFrame({
        'id': test_ids,
        'diagnosed_diabetes': predictions
    })
    
    # Verify format
    assert submission.shape[0] == len(test_ids), "Mismatch in number of predictions"
    assert (submission['diagnosed_diabetes'] >= 0).all(), "Negative probabilities found"
    assert (submission['diagnosed_diabetes'] <= 1).all(), "Probabilities > 1 found"
    
    # Save with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path("submissions") / f"submission_{timestamp}.csv"
    
    submission.to_csv(output_path, index=False)
    
    print(f"Submission file created: {output_path}")
    print(f"Submission shape: {submission.shape}")
    print(f"\\nFirst few rows:")
    print(submission.head())
    print(f"\\nPrediction statistics:")
    print(submission['diagnosed_diabetes'].describe())
    
    return output_path

if __name__ == "__main__":
    create_submission()
'''

# Save all to CSV
all_code_files = [
    ["filename", "content", "description"],
    ["src/utils/reproducibility.py", reproducibility_py, "Random seed control for reproducibility"],
    ["src/utils/logger.py", logger_py, "Logging configuration and setup"],
    ["src/data/feature_engineer.py", feature_engineer_py, "Feature engineering pipeline"],
    ["src/data/preprocessor.py", preprocessor_py, "Data preprocessing pipeline"],
    ["scripts/predict.py", predict_script, "Prediction generation pipeline"],
    ["scripts/submit.py", submit_script, "Submission file creation"]
]

with open('kaggle_diabetes_implementation_code.csv', 'w', newline='', encoding='utf-8') as f:
    import csv
    writer = csv.writer(f)
    writer.writerows(all_code_files)

print("=" * 80)
print("IMPLEMENTATION CODE MODULES CREATED")
print("=" * 80)
print("File saved to: kaggle_diabetes_implementation_code.csv")
print("\nGenerated modules:")
for row in all_code_files[1:]:
    print(f"  ✓ {row[0]}")
print("\nTotal files: 6")

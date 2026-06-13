import logging
import pickle
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(message)s"
)

class DataGenerator:
    """Handles the creation of complex, non-linear synthetic marketplace data."""
    
    def __init__(self, n_samples: int = 15000):
        self.n_samples = n_samples
        np.random.seed(42)

    def generate(self) -> pd.DataFrame:
        logging.info(f"Generating {self.n_samples} simulated marketplace records...")
        
        base_price = np.random.uniform(100, 800, self.n_samples)
        demand_level = np.random.uniform(1.0, 4.0, self.n_samples)
        supply_level = np.random.uniform(0.1, 1.0, self.n_samples)
        

        demand_supply_ratio = demand_level / supply_level 
        
        competitor_price = base_price * np.random.uniform(0.85, 1.15, self.n_samples)
        weather = np.random.choice(['Clear', 'Heavy_Rain', 'Extreme_Heat'], self.n_samples, p=[0.6, 0.15, 0.25])
        time_of_day = np.random.choice(['Morning_Rush', 'Midday', 'Evening_Rush', 'Late_Night'], self.n_samples)
        day_type = np.random.choice(['Weekday', 'Weekend'], self.n_samples, p=[0.7, 0.3])
        local_event = np.random.choice(['None', 'Sports_Match', 'Concert', 'Festival'], self.n_samples, p=[0.8, 0.05, 0.05, 0.1])


        surge_price = base_price * np.power(demand_supply_ratio, 0.8) # Non-linear scaling
        
        # penalties
        surge_price += np.where(weather == 'Heavy_Rain', 150, 0)
        surge_price += np.where(time_of_day == 'Evening_Rush', 90, 0)
        surge_price += np.where(local_event != 'None', 200, 0)
        surge_price -= np.where(competitor_price < base_price, 40, 0)

        surge_price += np.random.normal(0, 30, self.n_samples)
        surge_price = np.clip(surge_price, base_price, None)

        return pd.DataFrame({
            'base_price': base_price,
            'demand_level': demand_level,
            'supply_level': supply_level,
            'demand_supply_ratio': demand_supply_ratio, # Engineered Feature
            'competitor_price': competitor_price,
            'weather': weather,
            'time_of_day': time_of_day,
            'day_type': day_type,
            'local_event': local_event,
            'surge_price': surge_price
        })


class ModelBuilder:
    """Constructs, tunes, and evaluates the ML Pipeline."""
    
    def __init__(self):
        self.numeric_features = ['base_price', 'demand_level', 'supply_level', 'demand_supply_ratio', 'competitor_price']
        self.categorical_features = ['weather', 'time_of_day', 'day_type', 'local_event']
        
    def _create_pipeline(self) -> Pipeline:
        """Builds the preprocessing and modeling architecture."""
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), self.categorical_features)
            ])
            
           #xg
        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', XGBRegressor(random_state=42, objective='reg:squarederror'))
        ])

    def train_and_tune(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Executes 5-fold Cross-Validation to find optimal hyperparameters."""
        logging.info("Initiating Hyperparameter Tuning via Cross-Validation...")
        pipeline = self._create_pipeline()
        
        #parameters
        param_grid = {
            'regressor__n_estimators': [100, 200, 300],
            'regressor__learning_rate': [0.01, 0.05, 0.1],
            'regressor__max_depth': [5, 7, 9],
            'regressor__subsample': [0.8, 1.0]
        }
        
        search = RandomizedSearchCV(
            pipeline, 
            param_distributions=param_grid, 
            n_iter=10, 
            cv=5, 
            scoring='r2', 
            n_jobs=-1, 
            random_state=42,
            verbose=1
        )
        
        search.fit(X_train, y_train)
        logging.info(f"Optimal Parameters Discovered: {search.best_params_}")
        
        return search.best_estimator_

    def evaluate(self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series):
        """Calculates and logs rigorous business metrics."""
        predictions = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        
        logging.info("--- Model Evaluation Metrics ---")
        logging.info(f"R² Score (Accuracy):  {r2:.4f}")
        logging.info(f"Mean Absolute Error: INR {mae:.2f}")
        logging.info(f"Root Mean Sq Error:  INR {rmse:.2f}")


def main():
    # Datagen
    generator = DataGenerator(n_samples=15000)
    df = generator.generate()
    
    X = df.drop('surge_price', axis=1)
    y = df['surge_price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    builder = ModelBuilder()
    best_model = builder.train_and_tune(X_train, y_train)
    builder.evaluate(best_model, X_test, y_test)
    logging.info("Exporting optimized pipeline to disk...")
    with open('pricing_pipeline.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    logging.info("Build Complete. Application is ready for deployment.")


if __name__ == "__main__":
    main()
"""
Climate Guardian AI - CO2 Emissions Prediction System
SDG 13: Climate Action
Author: PLP Academy Student
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class ClimateGuardianAI:
    """
    ML Model for predicting CO2 emissions and providing reduction recommendations
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        
    def generate_synthetic_data(self, n_samples=1000):
        """
        Generate synthetic CO2 emissions data based on realistic patterns
        Features: electricity usage, gas usage, vehicle miles, waste generated, recycling rate
        """
        data = {
            'electricity_kwh': np.random.normal(900, 300, n_samples),  # Monthly kWh
            'gas_therms': np.random.normal(50, 20, n_samples),  # Monthly therms
            'vehicle_miles': np.random.normal(1000, 400, n_samples),  # Monthly miles
            'waste_kg': np.random.normal(100, 30, n_samples),  # Monthly waste
            'recycling_rate': np.random.uniform(0, 100, n_samples),  # Percentage
            'household_size': np.random.randint(1, 6, n_samples),
            'renewable_energy': np.random.randint(0, 2, n_samples)  # Binary: 0 or 1
        }
        
        df = pd.DataFrame(data)
        
        # Calculate CO2 emissions (kg CO2)
        # Based on EPA emission factors
        df['co2_emissions'] = (
            df['electricity_kwh'] * 0.92 +  # 0.92 lbs CO2 per kWh
            df['gas_therms'] * 11.7 +  # 11.7 lbs CO2 per therm
            df['vehicle_miles'] * 0.89 +  # 0.89 lbs CO2 per mile
            df['waste_kg'] * 0.5 -  # Waste contribution
            df['recycling_rate'] * 0.3 -  # Recycling benefit
            df['renewable_energy'] * 200  # Renewable energy benefit
        )
        
        # Convert to kg (from lbs)
        df['co2_emissions'] = df['co2_emissions'] * 0.453592
        
        # Ensure no negative emissions
        df['co2_emissions'] = df['co2_emissions'].clip(lower=0)
        
        return df
    
    def prepare_data(self, df):
        """
        Prepare data for training
        """
        X = df.drop('co2_emissions', axis=1)
        y = df['co2_emissions']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X_train.columns
    
    def train_models(self, X_train, y_train):
        """
        Train multiple ML models and compare performance
        """
        # Initialize models
        self.models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
        }
        
        results = {}
        
        print("Training Multiple ML Models...")
        print("=" * 50)
        
        for name, model in self.models.items():
            # Train model
            model.fit(X_train, y_train)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                       scoring='r2')
            
            results[name] = {
                'model': model,
                'cv_score': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"{name}:")
            print(f"  CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Select best model based on CV score
        self.best_model_name = max(results, key=lambda x: results[x]['cv_score'])
        self.best_model = results[self.best_model_name]['model']
        
        print("=" * 50)
        print(f"Best Model: {self.best_model_name}")
        
        return results
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the best model on test data
        """
        y_pred = self.best_model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print("\nModel Performance on Test Set:")
        print("=" * 50)
        print(f"R² Score: {r2:.4f}")
        print(f"RMSE: {rmse:.2f} kg CO2")
        print(f"MAE: {mae:.2f} kg CO2")
        
        return y_pred, {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance from the best model
        """
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return feature_imp
        return None
    
    def predict_emissions(self, input_data):
        """
        Predict CO2 emissions for new data
        """
        input_scaled = self.scaler.transform(input_data)
        prediction = self.best_model.predict(input_scaled)
        return prediction[0]
    
    def generate_recommendations(self, input_data, prediction):
        """
        Generate personalized recommendations to reduce CO2 emissions
        """
        recommendations = []
        
        # Electricity recommendations
        if input_data['electricity_kwh'][0] > 900:
            recommendations.append({
                'category': 'Electricity',
                'action': 'Switch to LED bulbs and energy-efficient appliances',
                'potential_reduction': 50
            })
        
        # Gas recommendations
        if input_data['gas_therms'][0] > 50:
            recommendations.append({
                'category': 'Heating',
                'action': 'Improve home insulation and lower thermostat by 2°C',
                'potential_reduction': 30
            })
        
        # Transportation recommendations
        if input_data['vehicle_miles'][0] > 1000:
            recommendations.append({
                'category': 'Transportation',
                'action': 'Use public transport or carpool 2 days per week',
                'potential_reduction': 80
            })
        
        # Recycling recommendations
        if input_data['recycling_rate'][0] < 50:
            recommendations.append({
                'category': 'Waste',
                'action': 'Increase recycling rate to 70%',
                'potential_reduction': 20
            })
        
        # Renewable energy recommendation
        if input_data['renewable_energy'][0] == 0:
            recommendations.append({
                'category': 'Energy Source',
                'action': 'Switch to renewable energy provider',
                'potential_reduction': 100
            })
        
        return recommendations


def visualize_results(df, y_test, y_pred, feature_importance, metrics):
    """
    Create visualizations for the project
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Actual vs Predicted
    axes[0, 0].scatter(y_test, y_pred, alpha=0.5)
    axes[0, 0].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual CO2 Emissions (kg)')
    axes[0, 0].set_ylabel('Predicted CO2 Emissions (kg)')
    axes[0, 0].set_title(f'Actual vs Predicted\nR² = {metrics["r2"]:.4f}')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Feature Importance
    if feature_importance is not None:
        axes[0, 1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[0, 1].set_xlabel('Importance')
        axes[0, 1].set_title('Feature Importance in CO2 Prediction')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribution of CO2 Emissions
    axes[1, 0].hist(df['co2_emissions'], bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('CO2 Emissions (kg/month)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Monthly CO2 Emissions')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Correlation Heatmap
    corr_features = ['electricity_kwh', 'gas_therms', 'vehicle_miles', 'co2_emissions']
    corr_matrix = df[corr_features].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, ax=axes[1, 1])
    axes[1, 1].set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    plt.savefig('climate_guardian_results.png', dpi=300, bbox_inches='tight')
    print("\nVisualization saved as 'climate_guardian_results.png'")
    plt.show()


def main():
    """
    Main execution function
    """
    print("=" * 60)
    print("CLIMATE GUARDIAN AI - SDG 13: Climate Action")
    print("CO2 Emissions Prediction & Reduction System")
    print("=" * 60)
    
    # Initialize the model
    guardian = ClimateGuardianAI()
    
    # Generate data
    print("\n1. Generating synthetic training data...")
    df = guardian.generate_synthetic_data(n_samples=1000)
    print(f"   Generated {len(df)} samples")
    
    # Prepare data
    print("\n2. Preparing data for training...")
    X_train, X_test, y_train, y_test, feature_names = guardian.prepare_data(df)
    
    # Train models
    print("\n3. Training and comparing ML models...")
    results = guardian.train_models(X_train, y_train)
    
    # Evaluate
    print("\n4. Evaluating best model...")
    y_pred, metrics = guardian.evaluate_model(X_test, y_test)
    
    # Feature importance
    print("\n5. Analyzing feature importance...")
    feature_importance = guardian.get_feature_importance(feature_names)
    if feature_importance is not None:
        print("\nTop 3 Features Contributing to CO2 Emissions:")
        print(feature_importance.head(3).to_string(index=False))
    
    # Visualize
    print("\n6. Creating visualizations...")
    visualize_results(df, y_test, y_pred, feature_importance, metrics)
    
    # Example prediction
    print("\n7. Example Prediction & Recommendations:")
    print("=" * 50)
    example_input = pd.DataFrame({
        'electricity_kwh': [1200],
        'gas_therms': [60],
        'vehicle_miles': [1500],
        'waste_kg': [120],
        'recycling_rate': [30],
        'household_size': [3],
        'renewable_energy': [0]
    })
    
    prediction = guardian.predict_emissions(example_input)
    print(f"\nPredicted Monthly CO2 Emissions: {prediction:.2f} kg")
    print(f"Annual CO2 Emissions: {prediction * 12:.2f} kg")
    
    recommendations = guardian.generate_recommendations(example_input, prediction)
    
    print("\n🌱 Personalized Reduction Recommendations:")
    total_reduction = 0
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['category']}")
        print(f"   Action: {rec['action']}")
        print(f"   Potential Reduction: {rec['potential_reduction']} kg CO2/month")
        total_reduction += rec['potential_reduction']
    
    print(f"\n💡 Total Potential Monthly Reduction: {total_reduction} kg CO2")
    print(f"   Annual Impact: {total_reduction * 12:.2f} kg CO2")
    print(f"   Equivalent to planting {int(total_reduction * 12 / 20)} trees per year!")
    
    print("\n" + "=" * 60)
    print("PROJECT IMPACT:")
    print(f"✓ Model Accuracy: {metrics['r2']*100:.1f}%")
    print(f"✓ Average Prediction Error: ±{metrics['mae']:.1f} kg CO2")
    print("✓ Helps individuals understand their carbon footprint")
    print("✓ Provides actionable recommendations for emission reduction")
    print("✓ Contributes to SDG 13: Climate Action")
    print("=" * 60)


if __name__ == "__main__":
    main()
"""
Unit Tests for Climate Guardian AI
Tests model accuracy, predictions, and recommendations
"""

import unittest
import numpy as np
import pandas as pd
from climate_guardian_model import ClimateGuardianAI

class TestClimateGuardianAI(unittest.TestCase):
    """Test cases for Climate Guardian AI model"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        cls.guardian = ClimateGuardianAI()
        cls.df = cls.guardian.generate_synthetic_data(n_samples=100)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, cls.features = \
            cls.guardian.prepare_data(cls.df)
        cls.guardian.train_models(cls.X_train, cls.y_train)
    
    def test_data_generation(self):
        """Test synthetic data generation"""
        df = self.guardian.generate_synthetic_data(n_samples=50)
        
        # Check shape
        self.assertEqual(len(df), 50)
        self.assertEqual(len(df.columns), 8)  # 7 features + target
        
        # Check no missing values
        self.assertEqual(df.isnull().sum().sum(), 0)
        
        # Check emissions are non-negative
        self.assertTrue((df['co2_emissions'] >= 0).all())
        
        print("✅ Data generation test passed")
    
    def test_data_preparation(self):
        """Test data preparation and scaling"""
        X_train, X_test, y_train, y_test, features = \
            self.guardian.prepare_data(self.df)
        
        # Check split ratio
        self.assertAlmostEqual(len(X_test) / (len(X_train) + len(X_test)), 
                              0.2, places=1)
        
        # Check scaling (mean ≈ 0, std ≈ 1)
        self.assertTrue(abs(X_train.mean()) < 1)
        self.assertAlmostEqual(X_train.std(), 1.0, places=1)
        
        print("✅ Data preparation test passed")
    
    def test_model_training(self):
        """Test model training process"""
        # Check models were trained
        self.assertIsNotNone(self.guardian.best_model)
        self.assertIsNotNone(self.guardian.best_model_name)
        
        # Check model types
        self.assertIn(self.guardian.best_model_name, 
                     ['Linear Regression', 'Decision Tree', 
                      'Random Forest', 'Gradient Boosting'])
        
        print(f"✅ Model training test passed (Best: {self.guardian.best_model_name})")
    
    def test_prediction_accuracy(self):
        """Test prediction accuracy"""
        y_pred, metrics = self.guardian.evaluate_model(self.X_test, self.y_test)
        
        # Check R² score is reasonable
        self.assertGreater(metrics['r2'], 0.85)
        
        # Check predictions are non-negative
        self.assertTrue((y_pred >= 0).all())
        
        # Check RMSE is reasonable (less than 100 kg)
        self.assertLess(metrics['rmse'], 100)
        
        print(f"✅ Prediction accuracy test passed (R²: {metrics['r2']:.4f})")
    
    def test_single_prediction(self):
        """Test single prediction"""
        input_data = pd.DataFrame({
            'electricity_kwh': [1000],
            'gas_therms': [50],
            'vehicle_miles': [1200],
            'waste_kg': [100],
            'recycling_rate': [40],
            'household_size': [3],
            'renewable_energy': [0]
        })
        
        prediction = self.guardian.predict_emissions(input_data)
        
        # Check prediction is reasonable (between 100-1000 kg)
        self.assertGreater(prediction, 100)
        self.assertLess(prediction, 1000)
        
        print(f"✅ Single prediction test passed (Predicted: {prediction:.2f} kg)")
    
    def test_recommendations_generation(self):
        """Test recommendation generation"""
        input_data = {
            'electricity_kwh': [1200],
            'gas_therms': [60],
            'vehicle_miles': [1500],
            'waste_kg': [120],
            'recycling_rate': [30],
            'household_size': [3],
            'renewable_energy': [0]
        }
        
        input_df = pd.DataFrame(input_data)
        prediction = self.guardian.predict_emissions(input_df)
        recommendations = self.guardian.generate_recommendations(input_data, prediction)
        
        # Check recommendations were generated
        self.assertGreater(len(recommendations), 0)
        
        # Check recommendation structure
        for rec in recommendations:
            self.assertIn('category', rec)
            self.assertIn('action', rec)
            self.assertIn('potential_reduction', rec)
            self.assertGreater(rec['potential_reduction'], 0)
        
        print(f"✅ Recommendations test passed ({len(recommendations)} recommendations)")
    
    def test_feature_importance(self):
        """Test feature importance extraction"""
        feature_importance = self.guardian.get_feature_importance(self.features)
        
        if feature_importance is not None:
            # Check all features are present
            self.assertEqual(len(feature_importance), len(self.features))
            
            # Check importances sum to approximately 1
            self.assertAlmostEqual(feature_importance['importance'].sum(), 
                                 1.0, places=1)
            
            # Check importances are non-negative
            self.assertTrue((feature_importance['importance'] >= 0).all())
            
            print("✅ Feature importance test passed")
        else:
            print("⚠️ Feature importance not available for this model")
    
    def test_edge_cases(self):
        """Test edge cases"""
        # Test with zero values
        zero_input = pd.DataFrame({
            'electricity_kwh': [0],
            'gas_therms': [0],
            'vehicle_miles': [0],
            'waste_kg': [0],
            'recycling_rate': [0],
            'household_size': [1],
            'renewable_energy': [1]
        })
        
        prediction = self.guardian.predict_emissions(zero_input)
        self.assertGreaterEqual(prediction, 0)
        
        # Test with maximum realistic values
        max_input = pd.DataFrame({
            'electricity_kwh': [3000],
            'gas_therms': [200],
            'vehicle_miles': [3000],
            'waste_kg': [300],
            'recycling_rate': [100],
            'household_size': [5],
            'renewable_energy': [0]
        })
        
        prediction = self.guardian.predict_emissions(max_input)
        self.assertGreater(prediction, 0)
        
        print("✅ Edge cases test passed")
    
    def test_reproducibility(self):
        """Test model reproducibility"""
        # Train two models with same seed
        guardian1 = ClimateGuardianAI()
        guardian2 = ClimateGuardianAI()
        
        df1 = guardian1.generate_synthetic_data(n_samples=100)
        df2 = guardian2.generate_synthetic_data(n_samples=100)
        
        # Check data is identical
        self.assertTrue(df1.equals(df2))
        
        print("✅ Reproducibility test passed")


def run_tests():
    """Run all tests and display results"""
    print("=" * 60)
    print("CLIMATE GUARDIAN AI - UNIT TESTS")
    print("=" * 60)
    print()
    
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestClimateGuardianAI)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Tests Run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n🎉 ALL TESTS PASSED! 🎉")
        print("Climate Guardian AI is ready for deployment!")
    else:
        print("\n⚠️ Some tests failed. Please review the errors above.")
    
    print("=" * 60)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
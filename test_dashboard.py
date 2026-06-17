import unittest
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# Import modules under test
from generate_mock_data import create_mock_data
import utils
import ml_models
import insights

class TestDashboardBackend(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Generate mock files for testing
        print("Generating mock data for tests...")
        cls.txns_csv, cls.traffic_csv, cls.excel_path = create_mock_data(output_dir="./test_output")
        
    def test_data_generation_files(self):
        """Verify mock data generator actually produces files."""
        self.assertTrue(os.path.exists(self.txns_csv))
        self.assertTrue(os.path.exists(self.traffic_csv))
        self.assertTrue(os.path.exists(self.excel_path))
        
        # Check shapes
        df_t = pd.read_csv(self.txns_csv)
        df_tr = pd.read_csv(self.traffic_csv)
        self.assertGreater(len(df_t), 1000)
        self.assertGreater(len(df_tr), 500)
        print(f"Data generation: SUCCESS. Transactions: {len(df_t)} rows, Traffic: {len(df_tr)} rows.")
        
    def test_data_loading_and_cleaning(self):
        """Verify data cleaning & mapping features."""
        df_txns_raw = utils.load_data_file(self.txns_csv, "csv")
        df_cleaned = utils.validate_and_clean_transactions(df_txns_raw)
        
        # Verify standard columns exist
        expected_cols = ["Order Date", "Sales", "Profit", "Customer ID", "Region", "Product Category", "Quantity"]
        for col in expected_cols:
            self.assertIn(col, df_cleaned.columns)
            
        # Verify date conversion worked
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df_cleaned["Order Date"]))
        
        # Test mapping with alternative names
        raw_bad_cols = pd.DataFrame({
            "txn date": ["2026-01-01", "2026-01-02"],
            "sales amount": [100.0, 200.0],
            "cost": [60.0, 110.0]
        })
        mapped = utils.validate_and_clean_transactions(raw_bad_cols)
        self.assertIn("Order Date", mapped.columns)
        self.assertIn("Sales", mapped.columns)
        self.assertIn("Profit", mapped.columns)
        self.assertAlmostEqual(mapped["Profit"].iloc[0], 40.0) # 100 - (1*60)
        print("Data loading & cleaning: SUCCESS.")
        
    def test_kpi_calculations(self):
        """Verify KPI values and delta metrics."""
        df_txns_raw = utils.load_data_file(self.txns_csv, "csv")
        df_txns = utils.validate_and_clean_transactions(df_txns_raw)
        df_traffic_raw = utils.load_data_file(self.traffic_csv, "csv")
        df_traffic = utils.validate_and_clean_traffic(df_traffic_raw)
        
        # Run calculation on first 100 rows
        df_subset = df_txns.iloc[:100]
        kpis = utils.calculate_kpis(df_subset, df_traffic.iloc[:100])
        
        self.assertGreater(kpis["revenue"], 0)
        self.assertGreater(kpis["margin"], 0)
        self.assertLessEqual(kpis["margin"], 100)
        self.assertGreater(kpis["customers"], 0)
        self.assertGreater(kpis["conv_rate"], 0.0)
        print("KPI Calculations: SUCCESS.")
        
    def test_ml_forecasting(self):
        """Verify the ML forecasting model pipeline."""
        df_txns_raw = utils.load_data_file(self.txns_csv, "csv")
        df_txns = utils.validate_and_clean_transactions(df_txns_raw)
        
        # Train Ridge model
        df_hist, df_fc, metrics = ml_models.train_forecast_model(
            df_txns, forecast_horizon=14, model_type="Ridge"
        )
        
        self.assertEqual(len(df_fc), 14)
        self.assertIn("Forecast", df_fc.columns)
        self.assertIn("LowerBound", df_fc.columns)
        self.assertIn("UpperBound", df_fc.columns)
        self.assertIn("R2", metrics)
        self.assertIn("MAE", metrics)
        
        # Train Random Forest
        df_hist_rf, df_fc_rf, metrics_rf = ml_models.train_forecast_model(
            df_txns, forecast_horizon=14, model_type="Random Forest"
        )
        self.assertEqual(len(df_fc_rf), 14)
        self.assertEqual(metrics_rf["Model"], "Random Forest")
        print("ML Forecasting Models: SUCCESS.")
        
    def test_anomaly_detection(self):
        """Verify outlier detection methods."""
        df_txns_raw = utils.load_data_file(self.txns_csv, "csv")
        df_txns = utils.validate_and_clean_transactions(df_txns_raw)
        
        # IQR
        anom_iqr = ml_models.detect_anomalies(df_txns, sensitivity=1.5, method="IQR")
        self.assertIn("IsAnomaly", anom_iqr.columns)
        self.assertIn("Details", anom_iqr.columns)
        
        # Isolation Forest
        anom_if = ml_models.detect_anomalies(df_txns, sensitivity=1.5, method="Isolation Forest")
        self.assertIn("IsAnomaly", anom_if.columns)
        print("Anomaly Detection Models: SUCCESS.")
        
    def test_insights_generation(self):
        """Verify rules-based text summarizer."""
        df_txns_raw = utils.load_data_file(self.txns_csv, "csv")
        df_txns = utils.validate_and_clean_transactions(df_txns_raw)
        df_traffic_raw = utils.load_data_file(self.traffic_csv, "csv")
        df_traffic = utils.validate_and_clean_traffic(df_traffic_raw)
        
        kpis = utils.calculate_kpis(df_txns, df_traffic)
        df_hist, df_fc, _ = ml_models.train_forecast_model(df_txns, forecast_horizon=30)
        df_anom = ml_models.detect_anomalies(df_txns)
        
        summary, recs = insights.generate_executive_insights(kpis, df_txns, df_traffic, df_fc, df_anom)
        
        self.assertTrue(len(summary) > 0)
        self.assertGreater(len(recs), 0)
        self.assertIn("title", recs[0])
        self.assertIn("details", recs[0])
        self.assertIn("priority", recs[0])
        print("Insights Generation Engine: SUCCESS.")
        
    @classmethod
    def tearDownClass(cls):
        # Clean up test output directory
        import shutil
        if os.path.exists("./test_output"):
            shutil.rmtree("./test_output")
        print("Cleaned up test directories.")

if __name__ == "__main__":
    unittest.main()

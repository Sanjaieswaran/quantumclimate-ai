import argparse
import sys
import os

# Ensure the root directory is in PYTHONPATH so 'src' can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import skops.io as sio
from sklearn.model_selection import train_test_split
import torch

import pandas as pd
from src.utils.logger import get_logger
from src.pipeline.registry import ModelRegistry
from src.preprocessing.pipeline import DataPreprocessor
from src.classical_models.baselines import ClassicalModels
from src.quantum_models.hybrid_model import HybridQuantumModel, HybridTrainer

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="QuantumClimate AI Orchestration Pipeline")
    parser.add_argument('--download', action='store_true', help='Download and cache public datasets')
    parser.add_argument('--train', action='store_true', help='Train classical and hybrid models')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate models and generate metrics')
    parser.add_argument('--all', action='store_true', help='Run complete end-to-end pipeline')
    
    parser.add_argument('--source', type=str, default='nasa_power', help='Data source (nasa_power, era5)')
    parser.add_argument('--region', type=str, default='india', help='Region of interest')
    parser.add_argument('--start', type=str, default='2023-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2023-12-31', help='End date (YYYY-MM-DD)')
    
    args = parser.parse_args()
    
    if len(sys.argv) == 1:
        parser.print_help()
        return

    registry = ModelRegistry()
    
    # ---------------------------------------------------------
    # STEP 1: DATA ACQUISITION
    # ---------------------------------------------------------
    if args.download or args.all:
        logger.info("=== STEP 1: DATA ACQUISITION ===")
        from src.data_sources.historical.nasa_power import NASAPowerDataSource
        from src.data_sources.historical.era5 import ERA5DataSource
        
        fetcher_map = {
            'nasa_power': NASAPowerDataSource,
            'era5': ERA5DataSource
        }
        
        if args.source not in fetcher_map:
            logger.error(f"Unknown data source: {args.source}")
            return
            
        fetcher = fetcher_map[args.source]()
        if fetcher.authenticate():
            try:
                filepath = fetcher.download(args.region, args.start, args.end)
                if fetcher.validate(filepath):
                    df = fetcher.preprocess(filepath)
                    os.makedirs("datasets/feature_store", exist_ok=True)
                    store_path = f"datasets/feature_store/{args.region}_{args.source}.parquet"
                    df.to_parquet(store_path, index=False)
                    logger.info(f"Feature store updated: {store_path}")
                else:
                    logger.error("Data validation failed.")
            except Exception as e:
                logger.error(f"Pipeline failed during data acquisition: {e}")
        else:
            logger.error("Authentication failed.")

    # ---------------------------------------------------------
    # STEP 2: TRAINING
    # ---------------------------------------------------------
    if args.train or args.all:
        logger.info("=== STEP 2: TRAINING ===")
        # 2.1 Load Data from Feature Store
        store_path = f"datasets/feature_store/{args.region}_{args.source}.parquet"
        if not os.path.exists(store_path):
            logger.error(f"Feature store not found: {store_path}. Run --download first.")
            return
            
        logger.info(f"Loading data from {store_path}...")
        df = pd.read_parquet(store_path)
        
        # 2.2 Preprocessing
        logger.info("Initializing DataPreprocessor...")
        preprocessor = DataPreprocessor(
            numeric_features=['temperature', 'precipitation', 'humidity', 'wind_speed'],
            categorical_features=[]
        )
        preprocessor.build_classical_pipeline()
        
        X = df.drop(columns=['flood_risk', 'Date'], errors='ignore')
        y = df['flood_risk'].values
        
        X_processed = preprocessor.fit_transform(X)
        
        # Save Preprocessor explicitly
        os.makedirs("models", exist_ok=True)
        sio.dump(preprocessor, "models/preprocessor.skops")
        logger.info("Saved fitted preprocessor to models/preprocessor.skops")
        
        # 2.3 Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
        
        # 2.4 Classical Training
        logger.info("Training Classical Baselines...")
        c_models = ClassicalModels(random_state=42)
        c_models.train_all(X_train, y_train)
        
        for name, model in c_models.trained_models.items():
            metrics = c_models.evaluate_model(name, X_test, y_test)
            metadata = {
                "model_name": name,
                "dataset": "Public_Climate_Data_v1",
                "random_seed": 42,
                "feature_count": X_train.shape[1],
                "evaluation_metrics": metrics
            }
            registry.save_model(model, name, metadata)
            
        # 2.5 Hybrid Quantum Training
        logger.info("Training Hybrid Quantum Neural Network...")
        # Reduce dataset size for quantum simulation speed during training
        X_train_q = torch.tensor(X_train[:200], dtype=torch.float32)
        y_train_q = torch.tensor(y_train[:200], dtype=torch.float32)
        
        hybrid_net = HybridQuantumModel(input_dim=X_train.shape[1], num_qubits=4, num_layers=2)
        hybrid_trainer = HybridTrainer(model=hybrid_net, learning_rate=0.01)
        hybrid_trainer.train(X_train_q, y_train_q, epochs=5, batch_size=16)
        
        # Evaluate Quantum Model
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        hybrid_net.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test, dtype=torch.float32)
            y_pred_prob_q = hybrid_net(X_test_t).squeeze().numpy()
            y_pred_class_q = (y_pred_prob_q >= 0.5).astype(int)
            
        try:
            q_roc = roc_auc_score(y_test, y_pred_prob_q)
        except ValueError:
            q_roc = float('nan')
            
        q_metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred_class_q)),
            'precision': float(precision_score(y_test, y_pred_class_q, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred_class_q, zero_division=0)),
            'f1_score': float(f1_score(y_test, y_pred_class_q, zero_division=0)),
            'roc_auc': float(q_roc)
        }
        
        registry.save_model(hybrid_net, "Hybrid_Quantum_VQC", {
            "model_name": "Hybrid_Quantum_VQC",
            "dataset": "Public_Climate_Data_v1",
            "random_seed": 42,
            "feature_count": X_train.shape[1],
            "quantum": {"embedding": "Angle", "qubits": 4, "circuit_depth": 2},
            "evaluation_metrics": q_metrics
        })

    # ---------------------------------------------------------
    # STEP 3: EVALUATION
    # ---------------------------------------------------------
    if args.evaluate or args.all:
        logger.info("=== STEP 3: EVALUATION ===")
        logger.info("Evaluation metrics have been integrated into the metadata registry.")
        logger.info("Reports and SHAP analysis are available via the Streamlit Dashboard.")
        
    logger.info("=== PIPELINE EXECUTION COMPLETE ===")

if __name__ == "__main__":
    main()

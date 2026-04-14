import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

KAGGLE_BASE_DIR = 'kaggle'
KAGGLE_INPUT_DIR = os.path.join(KAGGLE_BASE_DIR, 'input')
KAGGLE_WORKING_DIR = os.path.join(KAGGLE_BASE_DIR, 'working')
KAGGLE_DATA_DIR = os.path.join(KAGGLE_INPUT_DIR, 'csiro-biomass')
KAGGLE_PROCESSED_DATA = os.path.join(KAGGLE_WORKING_DIR, 'processed_data.csv')
KAGGLE_STAGE1_MODEL = os.path.join(KAGGLE_WORKING_DIR, 'models_stage1.pkl')
KAGGLE_STAGE2_MODEL = os.path.join(KAGGLE_WORKING_DIR, 'models_stage2.pkl')

NUM_TRAINING_REPEATS = 1

from evaluate import weighted_r2_score, TARGET_WEIGHTS


class MetadataDataset(Dataset):
    def __init__(self, X_images, y_metadata):
        self.X_images = torch.FloatTensor(X_images)
        self.y_metadata = torch.FloatTensor(y_metadata)
    
    def __len__(self):
        return len(self.X_images)
    
    def __getitem__(self, idx):
        return self.X_images[idx], self.y_metadata[idx]


class BiomassDataset(Dataset):
    def __init__(self, X_combined, y_biomass):
        self.X_combined = torch.FloatTensor(X_combined)
        self.y_biomass = torch.FloatTensor(y_biomass)
    
    def __len__(self):
        return len(self.X_combined)
    
    def __getitem__(self, idx):
        return self.X_combined[idx], self.y_biomass[idx]


class MetadataPredictor(nn.Module):
    def __init__(self, input_dim=1536, hidden_dims=[768, 512, 256], output_dim=5, dropout=0.4):
        super(MetadataPredictor, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class BiomassPredictor(nn.Module):
    def __init__(self, input_dim=1541, hidden_dims=[768, 512, 256], output_dim=5, dropout=0.4):
        super(BiomassPredictor, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class Stage1Trainer:
    
    def __init__(self, 
                 processed_csv=None,
                 batch_size=32,
                 learning_rate=1e-4,
                 num_epochs=150,
                 hidden_dims=[768, 512, 256],
                 dropout=0.4,
                 device=None):
        if processed_csv is None:
            processed_csv = KAGGLE_PROCESSED_DATA
        self.processed_csv = processed_csv
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        print(f"Loading data from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        metadata_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State_encoded', 'Species_encoded', 'DayOfYear']
        
        X_images = processed_df[img_feat_cols].values
        y_metadata = processed_df[metadata_cols].values
        
        print(f"Data loaded: {X_images.shape}, {y_metadata.shape}")
        print(f"Image features: {X_images.shape[1]} (from {len(img_feat_cols)} columns)")
        print(f"Metadata targets: {y_metadata.shape[1]} (from {len(metadata_cols)} columns)")
        
        return X_images, y_metadata
    
    def train(self, X_images, y_metadata, test_size=0.2, random_state=42, model_path=None):
        if model_path is None:
            model_path = KAGGLE_STAGE1_MODEL
        print("\n" + "="*70)
        print("STAGE 1: Training Metadata Predictor")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Architecture: {X_images.shape[1]} -> {self.hidden_dims} -> {y_metadata.shape[1]}")
        
        train_indices, val_indices = train_test_split(
            np.arange(len(X_images)),
            test_size=test_size,
            random_state=random_state
        )
        
        X_train = X_images[train_indices]
        X_val = X_images[val_indices]
        y_train = y_metadata[train_indices]
        y_val = y_metadata[val_indices]
        
        print(f"\nTrain: {len(X_train)} samples")
        print(f"Validation: {len(X_val)} samples")
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        if Path(model_path).exists():
            print(f"\nFound existing model: {model_path}")
            print("Resuming training from saved checkpoint...")
            self.load_models(model_path)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            print("\nNo existing model found. Starting training from scratch...")
            self.model = MetadataPredictor(
                input_dim=input_dim,
                hidden_dims=self.hidden_dims,
                output_dim=output_dim,
                dropout=self.dropout
            ).to(self.device)
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        
        train_dataset = MetadataDataset(X_train_scaled, y_train)
        val_dataset = MetadataDataset(X_val_scaled, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
        
        best_val_loss = float('inf')
        patience = 25
        patience_counter = 0
        
        print("\nStarting training...")
        
        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            self.model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    val_predictions.append(outputs.cpu().numpy())
                    val_targets.append(batch_y.cpu().numpy())
            
            avg_val_loss = val_loss / len(val_loader)
            scheduler.step(avg_val_loss)
            
            val_predictions = np.concatenate(val_predictions, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)
            
            val_r2_per_feature = []
            metadata_names = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State_encoded', 'Species_encoded', 'DayOfYear']
            
            for idx in range(output_dim):
                r2 = r2_score(val_targets[:, idx], val_predictions[:, idx])
                val_r2_per_feature.append(r2)
            
            avg_val_r2 = np.mean(val_r2_per_feature)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"\nEpoch [{epoch+1}/{self.num_epochs}]")
                print(f"  Train Loss: {avg_train_loss:.6f}")
                print(f"  Val Loss: {avg_val_loss:.6f}")
                print(f"  Avg Val R²: {avg_val_r2:.4f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        print("\n" + "="*70)
        print("STAGE 1 TRAINING COMPLETE")
        print("="*70)
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Final average validation R²: {avg_val_r2:.4f}")
        
        final_val_r2 = {}
        for idx, name in enumerate(metadata_names):
            final_val_r2[name] = r2_score(val_targets[:, idx], val_predictions[:, idx])
            print(f"  {name}: R² = {final_val_r2[name]:.4f}")
        
        return final_val_r2
    
    def predict(self, X_images):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X_images)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        predictions[:, 2] = np.round(predictions[:, 2])
        predictions[:, 3] = np.round(predictions[:, 3])
        predictions[:, 4] = np.round(np.clip(predictions[:, 4], 1, 365))
        
        return predictions
    
    def save_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_STAGE1_MODEL
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_dim': self.model.network[0].in_features,
                'hidden_dims': self.hidden_dims,
                'output_dim': 5,
                'dropout': self.dropout
            },
            'scaler': self.scaler,
            'device': str(self.device)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nStage 1 models saved to {filepath}")
    
    def load_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_STAGE1_MODEL
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        config = model_data['model_config']
        self.model = MetadataPredictor(
            input_dim=config['input_dim'],
            hidden_dims=config['hidden_dims'],
            output_dim=config['output_dim'],
            dropout=config['dropout']
        )
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        self.model.train()
        
        self.scaler = model_data['scaler']
        
        print(f"Stage 1 models loaded from {filepath}")


class Stage2Trainer:
    
    def __init__(self, 
                 processed_csv=None,
                 stage1_trainer=None,
                 batch_size=32,
                 learning_rate=1e-4,
                 num_epochs=150,
                 hidden_dims=[768, 512, 256],
                 dropout=0.4,
                 device=None):
        if processed_csv is None:
            processed_csv = KAGGLE_PROCESSED_DATA
        self.processed_csv = processed_csv
        self.stage1_trainer = stage1_trainer
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        if self.stage1_trainer is None:
            raise ValueError("Stage1Trainer must be provided!")
        
        print(f"Loading data from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        target_cols = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
        
        X_images = processed_df[img_feat_cols].values
        y_biomass = processed_df[target_cols].values
        
        print("Predicting metadata using Stage 1 model...")
        predicted_metadata = self.stage1_trainer.predict(X_images)
        
        X_combined = np.concatenate([predicted_metadata, X_images], axis=1)
        
        print(f"Data loaded: {X_combined.shape}, {y_biomass.shape}")
        print(f"Using predicted metadata from Stage 1 (shape: {predicted_metadata.shape})")
        print(f"Combined features: {predicted_metadata.shape[1]} metadata + {X_images.shape[1]} image = {X_combined.shape[1]} total")
        
        return X_combined, y_biomass
    
    def train(self, X_combined, y_biomass, test_size=0.2, random_state=42, model_path=None):
        if model_path is None:
            model_path = KAGGLE_STAGE2_MODEL
        print("\n" + "="*70)
        print("STAGE 2: Training Biomass Predictor")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Architecture: {X_combined.shape[1]} -> {self.hidden_dims} -> {y_biomass.shape[1]}")
        print("Using predicted metadata + image features")
        
        train_indices, val_indices = train_test_split(
            np.arange(len(X_combined)),
            test_size=test_size,
            random_state=random_state
        )
        
        X_train = X_combined[train_indices]
        X_val = X_combined[val_indices]
        y_train = y_biomass[train_indices]
        y_val = y_biomass[val_indices]
        
        print(f"\nTrain: {len(X_train)} samples")
        print(f"Validation: {len(X_val)} samples")
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        if Path(model_path).exists():
            print(f"\nFound existing model: {model_path}")
            print("Resuming training from saved checkpoint...")
            self.load_models(model_path)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            print("\nNo existing model found. Starting training from scratch...")
            self.model = BiomassPredictor(
                input_dim=input_dim,
                hidden_dims=self.hidden_dims,
                output_dim=output_dim,
                dropout=self.dropout
            ).to(self.device)
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        
        train_dataset = BiomassDataset(X_train_scaled, y_train)
        val_dataset = BiomassDataset(X_val_scaled, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
        
        best_val_loss = float('inf')
        patience = 25
        patience_counter = 0
        
        print("\nStarting training...")
        
        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            self.model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    val_predictions.append(outputs.cpu().numpy())
                    val_targets.append(batch_y.cpu().numpy())
            
            avg_val_loss = val_loss / len(val_loader)
            scheduler.step(avg_val_loss)
            
            val_predictions = np.concatenate(val_predictions, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)
            
            val_predictions = np.clip(val_predictions, 0, None)
            
            val_r2_per_target = []
            target_names = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
            
            for idx in range(output_dim):
                r2 = r2_score(val_targets[:, idx], val_predictions[:, idx])
                val_r2_per_target.append(r2)
            
            val_weights_array = np.array([TARGET_WEIGHTS[t] for t in target_names])
            y_true_all = val_targets.flatten()
            y_pred_all = val_predictions.flatten()
            weights_all = np.repeat(val_weights_array, len(val_targets))
            
            weighted_r2 = weighted_r2_score(y_true_all, y_pred_all, weights_all)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"\nEpoch [{epoch+1}/{self.num_epochs}]")
                print(f"  Train Loss: {avg_train_loss:.6f}")
                print(f"  Val Loss: {avg_val_loss:.6f}")
                print(f"  Weighted Val R²: {weighted_r2:.4f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        print("\n" + "="*70)
        print("STAGE 2 TRAINING COMPLETE")
        print("="*70)
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Final weighted validation R²: {weighted_r2:.4f}")
        
        final_val_r2 = {}
        for idx, name in enumerate(target_names):
            final_val_r2[name] = r2_score(val_targets[:, idx], val_predictions[:, idx])
            print(f"  {name}: R² = {final_val_r2[name]:.4f} (weight: {TARGET_WEIGHTS[name]})")
        
        return weighted_r2
    
    def predict(self, X_combined):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X_combined)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        predictions = np.clip(predictions, 0, None)
        
        return predictions
    
    def save_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_STAGE2_MODEL
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_dim': self.model.network[0].in_features,
                'hidden_dims': self.hidden_dims,
                'output_dim': 5,
                'dropout': self.dropout
            },
            'scaler': self.scaler,
            'device': str(self.device)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nStage 2 models saved to {filepath}")
    
    def load_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_STAGE2_MODEL
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        config = model_data['model_config']
        self.model = BiomassPredictor(
            input_dim=config['input_dim'],
            hidden_dims=config['hidden_dims'],
            output_dim=config['output_dim'],
            dropout=config['dropout']
        )
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        self.model.train()
        
        self.scaler = model_data['scaler']
        
        print(f"Stage 2 models loaded from {filepath}")


def main():
    print("="*70)
    print("TWO-STAGE MODEL TRAINING")
    print("="*70)
    print(f"Number of training repetitions: {NUM_TRAINING_REPEATS}")
    print("="*70)
    print("\nStage 1: Predict metadata (5 features) from image features (1536)")
    print("Stage 2: Predict biomass targets (5) using predicted metadata + images")
    print("="*70)
    
    for repeat_num in range(NUM_TRAINING_REPEATS):
        print("\n" + "="*70)
        print(f"TRAINING REPETITION {repeat_num + 1}/{NUM_TRAINING_REPEATS}")
        print("="*70)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nUsing device: {device}")
        
        stage1_trainer = Stage1Trainer(
            processed_csv=None,
            batch_size=32,
            learning_rate=0.001,
            num_epochs=150,
            hidden_dims=[768, 512, 256],
            dropout=0.4,
            device=device
        )
        
        print("\n" + "="*70)
        print("TRAINING STAGE 1")
        print("="*70)
        
        X_images, y_metadata = stage1_trainer.load_data()
        stage1_results = stage1_trainer.train(X_images, y_metadata, model_path=None)
        stage1_trainer.save_models()
        
        print("\n" + "="*70)
        print("TRAINING STAGE 2")
        print("="*70)
        
        stage2_trainer = Stage2Trainer(
            processed_csv=None,
            stage1_trainer=stage1_trainer,
            batch_size=32,
            learning_rate=0.001,
            num_epochs=150,
            hidden_dims=[768, 512, 256],
            dropout=0.4,
            device=device
        )
        
        X_combined, y_biomass = stage2_trainer.load_data()
        stage2_weighted_r2 = stage2_trainer.train(X_combined, y_biomass, model_path=None)
        stage2_trainer.save_models()
        
        print("\n" + "="*70)
        print(f"TRAINING COMPLETE - REPETITION {repeat_num + 1}/{NUM_TRAINING_REPEATS}")
        print("="*70)
        print(f"\nStage 1 Results:")
        for name, r2 in stage1_results.items():
            print(f"  {name}: R² = {r2:.4f}")
        
        print(f"\nStage 2 Final Weighted R²: {stage2_weighted_r2:.4f}")
    
    print("\n" + "="*70)
    print("ALL TRAINING REPETITIONS COMPLETE")
    print("="*70)
    
    return stage1_trainer, stage2_trainer


if __name__ == '__main__':
    stage1_trainer, stage2_trainer = main()

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import timm
import torchvision.transforms as transforms
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

KAGGLE_BASE_DIR = 'kaggle'
KAGGLE_INPUT_DIR = os.path.join(KAGGLE_BASE_DIR, 'input')
KAGGLE_WORKING_DIR = os.path.join(KAGGLE_BASE_DIR, 'working')
KAGGLE_DATA_DIR = os.path.join(KAGGLE_INPUT_DIR, 'csiro-biomass')
KAGGLE_EFFICIENTNET_DIR = os.path.join(KAGGLE_INPUT_DIR, 'efficientnet-b3-ns', 'pytorch', 'default', '1')
KAGGLE_PROCESSED_DATA = os.path.join(KAGGLE_WORKING_DIR, 'processed_data.csv')
KAGGLE_STAGE1_MODEL = os.path.join(KAGGLE_WORKING_DIR, 'models_stage1.pkl')
KAGGLE_STAGE2_MODEL = os.path.join(KAGGLE_WORKING_DIR, 'models_stage2.pkl')
KAGGLE_IMAGE_ONLY_MODEL = os.path.join(KAGGLE_WORKING_DIR, 'models_image_only.pkl')
KAGGLE_SUBMISSION = os.path.join(KAGGLE_WORKING_DIR, 'submission.csv')
KAGGLE_SUBMISSION_NO_METADATA = os.path.join(KAGGLE_WORKING_DIR, 'submission-exclude.csv')
KAGGLE_TRAIN_CSV = os.path.join(KAGGLE_DATA_DIR, 'train.csv')
KAGGLE_TEST_CSV = os.path.join(KAGGLE_DATA_DIR, 'test.csv')
KAGGLE_EFFICIENTNET_PTH = os.path.join(KAGGLE_EFFICIENTNET_DIR, 'tf_efficientnet_b3_ns-9d44bf68.pth')

FORCE_REPROCESS_DATA = True
NUM_TRAINING_REPEATS = 3

# Improved training hyperparameters
IMPROVED_HYPERPARAMS = {
    'batch_size': 64,  # Increased from 32
    'learning_rate': 3e-4,  # Increased from 1e-4
    'num_epochs': 300,  # Increased from 150
    'hidden_dims': [1024, 768, 512, 256],  # Deeper and wider
    'dropout': 0.3,  # Reduced from 0.4
    'weight_decay': 1e-4,  # Increased from 1e-5
    'patience': 40,  # Increased from 25
    'use_swish': True,  # Use Swish activation
    'use_weighted_loss': True,  # Use weighted loss for Stage 2
    'use_cosine_schedule': True,  # Use cosine annealing instead of ReduceLROnPlateau
    'warmup_epochs': 10,  # Learning rate warmup
    'use_residual': True,  # Use residual connections in model
    'use_huber_loss': True,  # Use Huber loss instead of MSE (more robust)
    'huber_delta': 1.0,  # Delta parameter for Huber loss
    'ensemble_models': 3,  # Train multiple models and ensemble predictions
    'save_best_model': True,  # Save model checkpoint at best validation score
}

TARGET_WEIGHTS = {
    'Dry_Green_g': 0.1,
    'Dry_Dead_g': 0.1,
    'Dry_Clover_g': 0.1,
    'GDM_g': 0.2,
    'Dry_Total_g': 0.5
}

def weighted_r2_score(y_true, y_pred, sample_weights):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    sample_weights = np.array(sample_weights)
    
    y_mean = np.average(y_true, weights=sample_weights)
    
    residuals = y_true - y_pred
    rss = np.sum(sample_weights * residuals ** 2)
    
    total_variance = y_true - y_mean
    tss = np.sum(sample_weights * total_variance ** 2)
    
    if tss == 0:
        return 0.0 if rss == 0 else -np.inf
    
    r2 = 1 - (rss / tss)
    return r2

class ImageFeatureExtractor:
    
    def __init__(self):
        self.cnn_extractor = None
        self.image_transform = None
        self._expected_feat_dim = 1536
        self._init_cnn_extractor()
    
    def _init_cnn_extractor(self):
        print("Initializing EfficientNet B3 feature extractor...")
        
        # Create model with num_classes=0 to ensure pooled 1536-d features
        model = timm.create_model('tf_efficientnet_b3_ns', pretrained=False, num_classes=0)
        
        local_pth_path = Path(KAGGLE_EFFICIENTNET_PTH)
        
        if local_pth_path.exists():
            print(f"Loading EfficientNet B3 weights from local file: {local_pth_path}")
            try:
                checkpoint = torch.load(local_pth_path, map_location='cpu')
                
                # Extract state_dict
                state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint)))
                
                # Strip common prefixes
                clean_state_dict = {}
                for k, v in state_dict.items():
                    clean_k = k
                    if clean_k.startswith("module."):
                        clean_k = clean_k[len("module."):]
                    if clean_k.startswith("model."):
                        clean_k = clean_k[len("model."):]
                    clean_state_dict[clean_k] = v
                
                # Load state dict and check for issues
                model_state_dict = model.state_dict()
                checkpoint_keys = set(clean_state_dict.keys())
                model_keys = set(model_state_dict.keys())
                matching_keys = model_keys.intersection(checkpoint_keys)
                
                missing_keys, unexpected_keys = model.load_state_dict(clean_state_dict, strict=False)
                
                loaded_count = len(matching_keys)
                total_model_keys = len(model_state_dict)
                backbone_keys = [k for k in model_keys if 'classifier' not in k and 'head' not in k and 'fc' not in k]
                backbone_loaded = len([k for k in matching_keys if k in backbone_keys])
                
                print(f"Checkpoint keys: {len(checkpoint_keys)}")
                print(f"Model keys: {total_model_keys}")
                print(f"Matching keys: {loaded_count}/{total_model_keys} ({loaded_count/total_model_keys*100:.1f}%)")
                print(f"Backbone keys loaded: {backbone_loaded}/{len(backbone_keys)} ({backbone_loaded/len(backbone_keys)*100:.1f}%)")
                
                if len(missing_keys) >= 10 or len(unexpected_keys) >= 10:
                    print(f"WARNING: Too many mismatched keys! Missing: {len(missing_keys)}, Unexpected: {len(unexpected_keys)}")
                    if len(missing_keys) <= 20:
                        print(f"  Missing keys: {missing_keys}")
                    if len(unexpected_keys) <= 20:
                        print(f"  Unexpected keys: {unexpected_keys[:20]}")
                
                if backbone_loaded < len(backbone_keys) * 0.9:
                    print(f"WARNING: Less than 90% of backbone weights loaded! This may cause poor performance.")
                
                print(f"✓ Loaded weights: {loaded_count}/{total_model_keys} ({loaded_count/total_model_keys*100:.1f}%)")
                if missing_keys:
                    print(f"  Missing keys: {len(missing_keys)}")
                if unexpected_keys:
                    print(f"  Unexpected keys: {len(unexpected_keys)}")
            except Exception as e:
                import traceback
                print(f"ERROR: Could not load weights from {local_pth_path}: {e}")
                traceback.print_exc()
                raise
        else:
            raise FileNotFoundError(f"Model weights not found at {local_pth_path}")
        
        model.eval()
        
        # Use hardcoded transforms (reverting to old working version)
        input_size = 300
        self.image_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.cnn_extractor = model
        self._expected_feat_dim = 1536
    
    def extract_features(self, image_path):
        try:
            img = Image.open(image_path).convert('RGB')
            img_tensor = self.image_transform(img).unsqueeze(0)
            
            with torch.inference_mode():
                features = self.cnn_extractor(img_tensor)
                
                # Should be [1, 1536] when num_classes=0
                if isinstance(features, torch.Tensor):
                    if len(features.shape) == 2:
                        features = features.squeeze(0).cpu().numpy()
                    else:
                        features = features.cpu().numpy().flatten()
                else:
                    features = np.array(features).flatten()
            
            # Verify shape
            if len(features) != self._expected_feat_dim:
                raise ValueError(f"Expected {self._expected_feat_dim} features, got {len(features)}")
            
            return features
                
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            raise

class MetadataFeatureExtractor:
    
    def __init__(self):
        self.le_state = None
        self.le_species = None
        self._is_fitted = False
    
    def fit(self, df):
        self.le_state = LabelEncoder()
        self.le_species = LabelEncoder()
        
        if 'State' in df.columns:
            self.le_state.fit(df['State'])
        if 'Species' in df.columns:
            self.le_species.fit(df['Species'])
        
        self._is_fitted = True
    
    def transform(self, df):
        if not self._is_fitted:
            raise ValueError("Must fit encoders first. Call fit() on training data.")
        
        df = df.copy()
        
        if 'State' in df.columns and self.le_state is not None:
            df['State_encoded'] = df['State'].map(
                dict(zip(self.le_state.classes_, self.le_state.transform(self.le_state.classes_)))
            ).fillna(-1)
        else:
            df['State_encoded'] = 0
        
        if 'Species' in df.columns and self.le_species is not None:
            df['Species_encoded'] = df['Species'].map(
                dict(zip(self.le_species.classes_, self.le_species.transform(self.le_species.classes_)))
            ).fillna(-1)
        else:
            df['Species_encoded'] = 0
        
        if 'Sampling_Date' in df.columns:
            df['Sampling_Date'] = pd.to_datetime(df['Sampling_Date'], errors='coerce')
            df['DayOfYear'] = df['Sampling_Date'].dt.dayofyear.fillna(180)
        else:
            df['DayOfYear'] = 180
        
        feature_cols = [
            'Pre_GSHH_NDVI',
            'Height_Ave_cm',
            'State_encoded',
            'Species_encoded',
            'DayOfYear'
        ]
        
        missing_cols = [col for col in feature_cols if col not in df.columns]
        
        for col in missing_cols:
            if col == 'Pre_GSHH_NDVI':
                df[col] = 0.657
            elif col == 'Height_Ave_cm':
                df[col] = 7.6
            elif col in ['State_encoded', 'Species_encoded']:
                df[col] = 0
            else:
                df[col] = 0
        
        return df[feature_cols]
    
    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

class FeaturePreprocessor:
    
    def __init__(self):
        self.image_extractor = ImageFeatureExtractor()
        self.metadata_extractor = MetadataFeatureExtractor()
    
    def fit(self, train_df):
        self.metadata_extractor.fit(train_df)
    
    def extract_metadata_features(self, df, is_training=False):
        if is_training and not self.metadata_extractor._is_fitted:
            return self.metadata_extractor.fit_transform(df)
        else:
            return self.metadata_extractor.transform(df)
    
    def extract_image_features(self, image_path):
        return self.image_extractor.extract_features(image_path)
    
    def extract_all_features(self, df, image_paths, cache_path=None, is_training=False):
        X_meta = self.extract_metadata_features(df, is_training=is_training)
        print(f"Metadata features: {X_meta.shape[1]} features")
        
        print("Extracting image features (this may take a while)...")
        
        image_features = None
        if cache_path and Path(cache_path).exists():
            print(f"Loading cached features from {cache_path}")
            cached_data = np.load(cache_path, allow_pickle=True)
            image_features = cached_data['image_features']
        else:
            image_features = []
            print(f"Processing {len(image_paths)} images...")
            
            for idx, img_path in enumerate(image_paths):
                if (idx + 1) % 50 == 0:
                    print(f"  Processed {idx + 1}/{len(image_paths)} images...")
                feat = self.extract_image_features(img_path)
                image_features.append(feat)
            
            image_features = np.array(image_features)
            
            if cache_path:
                print(f"Saving cached features to {cache_path}")
                np.savez(cache_path, image_features=image_features)
        
        feat_dim = len(image_features[0])
        X_images = pd.DataFrame(image_features, 
                               columns=[f'img_feat_{i}' for i in range(feat_dim)])
        
        X = pd.concat([X_meta, X_images], axis=1)
        print(f"Combined features: {X_meta.shape[1]} metadata + {feat_dim} image = {X.shape[1]} total")
        return X

def generate_processed_data(train_csv=None, output_file=None, data_dir=None):
    if output_file is None:
        output_file = KAGGLE_PROCESSED_DATA
    if data_dir is None:
        data_dir = KAGGLE_DATA_DIR
    
    print("="*70)
    print("GENERATING PROCESSED_DATA.CSV")
    print("="*70)
    
    if Path(output_file).exists() and not FORCE_REPROCESS_DATA:
        print(f"{output_file} already exists. Skipping generation.")
        return
    
    if FORCE_REPROCESS_DATA and Path(output_file).exists():
        print(f"FORCE_REPROCESS_DATA is True. Regenerating {output_file}...")
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}. Please ensure {KAGGLE_DATA_DIR} exists.")
    
    if train_csv is None:
        train_csv_path = os.path.join(data_dir, 'train.csv')
    elif os.path.isabs(train_csv):
        train_csv_path = train_csv
    else:
        if train_csv.startswith(data_dir):
            train_csv_path = train_csv
        else:
            train_csv_path = os.path.join(data_dir, train_csv)
    
    if not Path(train_csv_path).exists():
        raise FileNotFoundError(f"train.csv not found at {train_csv_path}. Please check the path.")
    
    print(f"\nLoading training data from {train_csv_path}...")
    train_df = pd.read_csv(train_csv_path)
    print(f"Loaded {len(train_df)} rows")
    
    train_df['image_path'] = train_df['image_path'].apply(
        lambda x: os.path.join(data_dir, x) if not os.path.isabs(x) else x
    )
    
    print("\nInitializing feature preprocessor...")
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train_df)
    print("✓ Preprocessor initialized and fitted")
    
    unique_images = train_df['image_path'].unique()
    print(f"\nProcessing {len(unique_images)} unique images...")
    
    image_features_dict = {}
    for idx, img_path in enumerate(unique_images):
        if (idx + 1) % 50 == 0:
            print(f"  Extracted features from {idx + 1}/{len(unique_images)} images...")
        feat = preprocessor.extract_image_features(img_path)
        image_features_dict[img_path] = feat
    
    print("\nCombining features...")
    processed_rows = []
    
    for idx, img_path in enumerate(unique_images):
        img_rows = train_df[train_df['image_path'] == img_path]
        
        if len(img_rows) == 0:
            continue
        
        sample_row = img_rows.iloc[0]
        sample_df = pd.DataFrame([sample_row])
        
        X_meta = preprocessor.extract_metadata_features(sample_df, is_training=False)
        
        if img_path in image_features_dict:
            img_features = image_features_dict[img_path]
        else:
            img_features = preprocessor.extract_image_features(img_path)
            image_features_dict[img_path] = img_features
        
        img_feat_dict = {f'img_feat_{i}': img_features[i] for i in range(len(img_features))}
        
        combined_features = {}
        for col in X_meta.columns:
            combined_features[col] = X_meta.iloc[0][col]
        combined_features.update(img_feat_dict)
        
        combined_features['image_path'] = img_path
        
        combined_features['Dry_Clover_g'] = img_rows[img_rows['target_name'] == 'Dry_Clover_g']['target'].values[0] if len(img_rows[img_rows['target_name'] == 'Dry_Clover_g']) > 0 else np.nan
        combined_features['Dry_Dead_g'] = img_rows[img_rows['target_name'] == 'Dry_Dead_g']['target'].values[0] if len(img_rows[img_rows['target_name'] == 'Dry_Dead_g']) > 0 else np.nan
        combined_features['Dry_Green_g'] = img_rows[img_rows['target_name'] == 'Dry_Green_g']['target'].values[0] if len(img_rows[img_rows['target_name'] == 'Dry_Green_g']) > 0 else np.nan
        combined_features['Dry_Total_g'] = img_rows[img_rows['target_name'] == 'Dry_Total_g']['target'].values[0] if len(img_rows[img_rows['target_name'] == 'Dry_Total_g']) > 0 else np.nan
        combined_features['GDM_g'] = img_rows[img_rows['target_name'] == 'GDM_g']['target'].values[0] if len(img_rows[img_rows['target_name'] == 'GDM_g']) > 0 else np.nan
        
        processed_rows.append(combined_features)
    
    processed_df = pd.DataFrame(processed_rows)
    
    img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')], 
                           key=lambda x: int(x.split('_')[-1]))
    
    column_order = ['image_path'] + \
                   [c for c in processed_df.columns if c.startswith('Pre_GSHH') or c.startswith('Height')] + \
                   [c for c in processed_df.columns if c in ['State_encoded', 'Species_encoded', 'DayOfYear']] + \
                   img_feat_cols + \
                   ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
    
    processed_df = processed_df[column_order]
    
    print(f"\nSaving to {output_file}...")
    processed_df.to_csv(output_file, index=False)
    print(f"✓ Saved {len(processed_df)} samples to {output_file}")
    print(f"  Columns: {len(processed_df.columns)}")
    print(f"  Image features: {len(img_feat_cols)} (should be 1536)")
    print("\n" + "="*70)
    print("PROCESSED_DATA.CSV GENERATION COMPLETE")
    print("="*70)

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
    def __init__(self, input_dim=1536, hidden_dims=[768, 512, 256], output_dim=5, dropout=0.4, use_swish=False):
        super(MetadataPredictor, self).__init__()
        
        layers = []
        prev_dim = input_dim
        activation = Swish() if use_swish else nn.ReLU()
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(activation)
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class WeightedMSELoss(nn.Module):
    """Weighted MSE loss for multi-target regression"""
    def __init__(self, target_weights):
        super(WeightedMSELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(list(target_weights.values()), dtype=torch.float32))
    
    def forward(self, predictions, targets):
        # predictions and targets: (batch_size, num_targets)
        mse_per_target = (predictions - targets) ** 2  # (batch_size, num_targets)
        weighted_mse = mse_per_target * self.weights.unsqueeze(0)  # Broadcast weights
        return weighted_mse.mean()

class WeightedHuberLoss(nn.Module):
    """Weighted Huber loss for multi-target regression (more robust to outliers)"""
    def __init__(self, target_weights, delta=1.0):
        super(WeightedHuberLoss, self).__init__()
        self.register_buffer('weights', torch.tensor(list(target_weights.values()), dtype=torch.float32))
        self.delta = delta
    
    def forward(self, predictions, targets):
        # predictions and targets: (batch_size, num_targets)
        errors = predictions - targets
        abs_errors = torch.abs(errors)
        
        # Huber loss: L2 for small errors, L1 for large errors
        quadratic = torch.clamp(abs_errors, max=self.delta)
        linear = abs_errors - quadratic
        huber_loss = 0.5 * quadratic ** 2 + self.delta * linear
        
        weighted_huber = huber_loss * self.weights.unsqueeze(0)  # Broadcast weights
        return weighted_huber.mean()

class BiomassPredictor(nn.Module):
    def __init__(self, input_dim=1541, hidden_dims=[768, 512, 256], output_dim=5, dropout=0.4, use_swish=False, use_residual=False):
        super(BiomassPredictor, self).__init__()
        self.use_residual = use_residual
        activation = Swish() if use_swish else nn.ReLU()
        
        # Build layers with optional residual connections
        self.layers = nn.ModuleList()
        self.residual_projs = nn.ModuleList() if use_residual else None
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            block = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                activation,
                nn.Dropout(dropout)
            )
            self.layers.append(block)
            
            # For residual connections, create projection if dimensions don't match
            if use_residual:
                if prev_dim == hidden_dim:
                    self.residual_projs.append(nn.Identity())
                else:
                    # Skip residual for dimension mismatches (too complex to implement here)
                    self.residual_projs.append(None)
            prev_dim = hidden_dim
        
        self.final_layer = nn.Linear(prev_dim, output_dim)
    
    def forward(self, x):
        out = x
        for i, layer in enumerate(self.layers):
            if self.use_residual and self.residual_projs[i] is not None and out.shape[1] == layer[0].out_features:
                residual = self.residual_projs[i](out)
                out = residual + layer(out)  # Residual connection
            else:
                out = layer(out)
        return self.final_layer(out)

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
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_images, y_metadata, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain set: {X_train.shape[0]} samples")
        print(f"Val set: {X_val.shape[0]} samples")
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        if Path(model_path).exists():
            print(f"\nFound existing model: {model_path}")
            print("Loading existing model and continuing training...")
            self.load_models(model_path)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            use_swish = IMPROVED_HYPERPARAMS.get('use_swish', False)
            self.model = MetadataPredictor(
                input_dim=input_dim, hidden_dims=self.hidden_dims, output_dim=output_dim, 
                dropout=self.dropout, use_swish=use_swish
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
    
    def fit_from_arrays(self, X_train, y_train):
        """Train Stage 1 model from arrays without file IO (for OOF training)"""
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        use_swish = IMPROVED_HYPERPARAMS.get('use_swish', False)
        self.model = MetadataPredictor(
            input_dim=input_dim, hidden_dims=self.hidden_dims, output_dim=output_dim, 
            dropout=self.dropout, use_swish=use_swish
        ).to(self.device)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        train_dataset = MetadataDataset(X_train_scaled, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
        
        best_loss = float('inf')
        patience_counter = 0
        patience = 25
        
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
            scheduler.step(avg_train_loss)
            
            if avg_train_loss < best_loss:
                best_loss = avg_train_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
    
    def predict_from_arrays(self, X):
        """Predict from arrays using fitted scaler and model"""
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        # Only clip DayOfYear, no rounding for categorical features
        predictions[:, 4] = np.clip(predictions[:, 4], 1, 365)
        
        return predictions
    
    def predict(self, X_images):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X_images)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        # Only clip DayOfYear, no rounding for categorical features
        predictions[:, 4] = np.clip(predictions[:, 4], 1, 365)
        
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
        
    def load_data(self, use_oof=True):
        """
        Load data with out-of-fold (OOF) Stage 1 predictions for training.
        For test-time, use use_oof=False to predict with full training set.
        """
        print(f"Loading data from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        target_cols = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
        metadata_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State_encoded', 'Species_encoded', 'DayOfYear']
        
        X_images = processed_df[img_feat_cols].values
        y_biomass = processed_df[target_cols].values
        y_metadata = processed_df[metadata_cols].values
        
        if use_oof:
            print("\n" + "="*70)
            print("GENERATING OUT-OF-FOLD (OOF) METADATA PREDICTIONS")
            print("="*70)
            print("Splitting by unique images for KFold...")
            
            N = len(processed_df)
            meta_oof = np.zeros((N, 5), dtype=np.float32)
            
            # KFold split by unique images (already one row per image in processed_data.csv)
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            
            for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_images)):
                print(f"\nFold {fold_idx + 1}/5: Train {len(train_idx)}, Val {len(val_idx)}")
                
                # Create a fresh Stage1Trainer for this fold
                fold_trainer = Stage1Trainer(
                    processed_csv=None,  # Not using file IO
                    batch_size=self.stage1_trainer.batch_size if self.stage1_trainer else 32,
                    learning_rate=self.stage1_trainer.learning_rate if self.stage1_trainer else 1e-4,
                    num_epochs=self.stage1_trainer.num_epochs if self.stage1_trainer else 150,
                    hidden_dims=self.stage1_trainer.hidden_dims if self.stage1_trainer else [768, 512, 256],
                    dropout=self.stage1_trainer.dropout if self.stage1_trainer else 0.4,
                    device=self.device
                )
                
                # Train on fold's training images
                print(f"  Training Stage 1 model on fold {fold_idx + 1}...")
                fold_trainer.fit_from_arrays(X_images[train_idx], y_metadata[train_idx])
                
                # Predict for fold's validation images
                print(f"  Predicting metadata for fold {fold_idx + 1} validation set...")
                meta_oof[val_idx] = fold_trainer.predict_from_arrays(X_images[val_idx])
                
                # Clean up
                del fold_trainer
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            predicted_metadata = meta_oof
            print("\n✓ OOF metadata predictions completed")
        else:
            # For test-time: use provided stage1_trainer (trained on all data)
            if self.stage1_trainer is None:
                raise ValueError("Stage1Trainer must be provided for test-time predictions!")
            print("Predicting metadata using Stage 1 model (full training set)...")
            predicted_metadata = self.stage1_trainer.predict(X_images)
        
        X_combined = np.concatenate([predicted_metadata, X_images], axis=1)
        
        print(f"\nData loaded: {X_combined.shape}, {y_biomass.shape}")
        print(f"Using {'OOF' if use_oof else 'full-train'} predicted metadata (shape: {predicted_metadata.shape})")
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
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_combined, y_biomass, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain set: {X_train.shape[0]} samples")
        print(f"Val set: {X_val.shape[0]} samples")
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        if Path(model_path).exists():
            print(f"\nFound existing model: {model_path}")
            print("Loading existing model and continuing training...")
            self.load_models(model_path)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            use_swish = IMPROVED_HYPERPARAMS.get('use_swish', False)
            use_residual = IMPROVED_HYPERPARAMS.get('use_residual', False)
            self.model = BiomassPredictor(
                input_dim=input_dim, hidden_dims=self.hidden_dims, output_dim=output_dim, 
                dropout=self.dropout, use_swish=use_swish, use_residual=use_residual
            ).to(self.device)
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        
        train_dataset = BiomassDataset(X_train_scaled, y_train)
        val_dataset = BiomassDataset(X_val_scaled, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Use weighted loss for Stage 2 if enabled
        if IMPROVED_HYPERPARAMS.get('use_weighted_loss', False):
            if IMPROVED_HYPERPARAMS.get('use_huber_loss', False):
                criterion = WeightedHuberLoss(TARGET_WEIGHTS, delta=IMPROVED_HYPERPARAMS.get('huber_delta', 1.0)).to(self.device)
            else:
                criterion = WeightedMSELoss(TARGET_WEIGHTS).to(self.device)
        else:
            if IMPROVED_HYPERPARAMS.get('use_huber_loss', False):
                criterion = nn.HuberLoss(delta=IMPROVED_HYPERPARAMS.get('huber_delta', 1.0))
            else:
                criterion = nn.MSELoss()
        
        weight_decay = IMPROVED_HYPERPARAMS.get('weight_decay', 1e-4)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=weight_decay)
        
        # Use cosine annealing with warmup if enabled
        if IMPROVED_HYPERPARAMS.get('use_cosine_schedule', False):
            warmup_epochs = IMPROVED_HYPERPARAMS.get('warmup_epochs', 10)
            total_epochs = self.num_epochs
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_epochs - warmup_epochs, eta_min=self.learning_rate * 0.01
            )
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
        
        best_val_loss = float('inf')
        best_model_state = None
        patience = IMPROVED_HYPERPARAMS.get('patience', 25)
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
            
            # Update scheduler based on type
            if IMPROVED_HYPERPARAMS.get('use_cosine_schedule', False):
                if epoch < IMPROVED_HYPERPARAMS.get('warmup_epochs', 10):
                    # Warmup phase: linearly increase learning rate
                    warmup_lr = self.learning_rate * (epoch + 1) / IMPROVED_HYPERPARAMS.get('warmup_epochs', 10)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = warmup_lr
                else:
                    scheduler.step()
            else:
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
            weights_all = np.tile(val_weights_array, len(val_targets))
            
            weighted_r2 = weighted_r2_score(y_true_all, y_pred_all, weights_all)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nEpoch [{epoch+1}/{self.num_epochs}]")
                print(f"  LR: {current_lr:.6f}")
                print(f"  Train Loss: {avg_train_loss:.6f}")
                print(f"  Val Loss: {avg_val_loss:.6f}")
                print(f"  Weighted Val R²: {weighted_r2:.4f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model state
                if IMPROVED_HYPERPARAMS.get('save_best_model', False):
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        # Load best model state if saved
        if IMPROVED_HYPERPARAMS.get('save_best_model', False) and best_model_state is not None:
            print("\nLoading best model state from training...")
            self.model.load_state_dict(best_model_state)
        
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
            filepath = KAGGLE_IMAGE_ONLY_MODEL
        # Get input dim from model structure
        if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
            input_dim = self.model.layers[0][0].in_features
        elif hasattr(self.model, 'network'):
            input_dim = self.model.network[0].in_features
        else:
            input_dim = self.model.final_layer.in_features  # Fallback
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_dim': input_dim,
                'hidden_dims': self.hidden_dims,
                'output_dim': 5,
                'dropout': self.dropout,
                'use_swish': IMPROVED_HYPERPARAMS.get('use_swish', False),
                'use_residual': IMPROVED_HYPERPARAMS.get('use_residual', False)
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

class ImageOnlyBiomassTrainer:
    """
    Trainer for biomass prediction using only image features (no metadata).
    Used when USE_METADATA = False.
    """
    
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
        """Load only image features and biomass targets (no metadata)"""
        print(f"Loading data from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        target_cols = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
        
        X_images = processed_df[img_feat_cols].values
        y_biomass = processed_df[target_cols].values
        
        print(f"Data loaded: {X_images.shape}, {y_biomass.shape}")
        print(f"Using only image features (shape: {X_images.shape[1]}) - NO METADATA")
        
        return X_images, y_biomass
    
    def train(self, X_images, y_biomass, test_size=0.2, random_state=42, model_path=None):
        if model_path is None:
            model_path = KAGGLE_IMAGE_ONLY_MODEL
        print("\n" + "="*70)
        print("IMAGE-ONLY BIOMASS PREDICTOR: Training")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Epochs: {self.num_epochs}")
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_images, y_biomass, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain set: {X_train.shape[0]} samples")
        print(f"Val set: {X_val.shape[0]} samples")
        print(f"Architecture: {X_train.shape[1]} -> {self.hidden_dims} -> {y_train.shape[1]}")
        print("Using ONLY image features (NO metadata)")
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        
        if Path(model_path).exists():
            print(f"\nFound existing model: {model_path}")
            # Check if model dimensions match
            try:
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)
                saved_input_dim = model_data['model_config']['input_dim']
                saved_scaler = model_data.get('scaler')
                
                # Check both model and scaler dimensions
                scaler_dim_matches = True
                if saved_scaler is not None and hasattr(saved_scaler, 'n_features_in_'):
                    scaler_dim_matches = (saved_scaler.n_features_in_ == input_dim)
                
                if saved_input_dim == input_dim and scaler_dim_matches:
                    print("Loading existing model and continuing training...")
                    self.load_models(model_path)
                    X_train_scaled = self.scaler.transform(X_train)
                    X_val_scaled = self.scaler.transform(X_val)
                else:
                    print(f"Warning: Dimension mismatch!")
                    print(f"  Model input_dim: {saved_input_dim} vs current: {input_dim}")
                    if saved_scaler is not None and hasattr(saved_scaler, 'n_features_in_'):
                        print(f"  Scaler n_features_in_: {saved_scaler.n_features_in_} vs current: {input_dim}")
                    print("Creating new model instead...")
                    # Force new model creation
                    self.model = None
                    self.scaler = StandardScaler()
            except Exception as e:
                print(f"Could not load existing model: {e}")
                import traceback
                traceback.print_exc()
                print("Creating new model...")
                # Force new model creation
                self.model = None
                self.scaler = StandardScaler()
        
        if self.model is None:
            use_swish = IMPROVED_HYPERPARAMS.get('use_swish', False)
            use_residual = IMPROVED_HYPERPARAMS.get('use_residual', False)
            self.model = BiomassPredictor(
                input_dim=input_dim, hidden_dims=self.hidden_dims, output_dim=output_dim, 
                dropout=self.dropout, use_swish=use_swish, use_residual=use_residual
            ).to(self.device)
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        
        train_dataset = BiomassDataset(X_train_scaled, y_train)
        val_dataset = BiomassDataset(X_val_scaled, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Use weighted loss if enabled
        if IMPROVED_HYPERPARAMS.get('use_weighted_loss', False):
            if IMPROVED_HYPERPARAMS.get('use_huber_loss', False):
                criterion = WeightedHuberLoss(TARGET_WEIGHTS, delta=IMPROVED_HYPERPARAMS.get('huber_delta', 1.0)).to(self.device)
            else:
                criterion = WeightedMSELoss(TARGET_WEIGHTS).to(self.device)
        else:
            if IMPROVED_HYPERPARAMS.get('use_huber_loss', False):
                criterion = nn.HuberLoss(delta=IMPROVED_HYPERPARAMS.get('huber_delta', 1.0))
            else:
                criterion = nn.MSELoss()
        
        weight_decay = IMPROVED_HYPERPARAMS.get('weight_decay', 1e-4)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=weight_decay)
        
        # Use cosine annealing with warmup if enabled
        if IMPROVED_HYPERPARAMS.get('use_cosine_schedule', False):
            warmup_epochs = IMPROVED_HYPERPARAMS.get('warmup_epochs', 10)
            total_epochs = self.num_epochs
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_epochs - warmup_epochs, eta_min=self.learning_rate * 0.01
            )
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
        
        best_val_loss = float('inf')
        best_model_state = None
        patience = IMPROVED_HYPERPARAMS.get('patience', 25)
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
            
            # Update scheduler based on type
            if IMPROVED_HYPERPARAMS.get('use_cosine_schedule', False):
                if epoch < IMPROVED_HYPERPARAMS.get('warmup_epochs', 10):
                    # Warmup phase: linearly increase learning rate
                    warmup_lr = self.learning_rate * (epoch + 1) / IMPROVED_HYPERPARAMS.get('warmup_epochs', 10)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = warmup_lr
                else:
                    scheduler.step()
            else:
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
            weights_all = np.tile(val_weights_array, len(val_targets))
            
            weighted_r2 = weighted_r2_score(y_true_all, y_pred_all, weights_all)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nEpoch [{epoch+1}/{self.num_epochs}]")
                print(f"  LR: {current_lr:.6f}")
                print(f"  Train Loss: {avg_train_loss:.6f}")
                print(f"  Val Loss: {avg_val_loss:.6f}")
                print(f"  Weighted Val R²: {weighted_r2:.4f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model state
                if IMPROVED_HYPERPARAMS.get('save_best_model', False):
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        # Load best model state if saved
        if IMPROVED_HYPERPARAMS.get('save_best_model', False) and best_model_state is not None:
            print("\nLoading best model state from training...")
            self.model.load_state_dict(best_model_state)
        
        print("\n" + "="*70)
        print("IMAGE-ONLY TRAINING COMPLETE")
        print("="*70)
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Final weighted validation R²: {weighted_r2:.4f}")
        
        final_val_r2 = {}
        for idx, name in enumerate(target_names):
            final_val_r2[name] = r2_score(val_targets[:, idx], val_predictions[:, idx])
            print(f"  {name}: R² = {final_val_r2[name]:.4f} (weight: {TARGET_WEIGHTS[name]})")
        
        return weighted_r2
    
    def predict(self, X_images):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X_images)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        predictions = np.clip(predictions, 0, None)
        
        return predictions
    
    def save_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_IMAGE_ONLY_MODEL
        # Get input dim from model structure
        if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
            input_dim = self.model.layers[0][0].in_features
        elif hasattr(self.model, 'network'):
            input_dim = self.model.network[0].in_features
        else:
            input_dim = self.model.final_layer.in_features  # Fallback
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_dim': input_dim,
                'hidden_dims': self.hidden_dims,
                'output_dim': 5,
                'dropout': self.dropout,
                'use_swish': IMPROVED_HYPERPARAMS.get('use_swish', False),
                'use_residual': IMPROVED_HYPERPARAMS.get('use_residual', False)
            },
            'scaler': self.scaler,
            'device': str(self.device)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nImage-only biomass model saved to {filepath}")
    
    def load_models(self, filepath=None):
        if filepath is None:
            filepath = KAGGLE_IMAGE_ONLY_MODEL
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        config = model_data['model_config']
        use_swish = config.get('use_swish', IMPROVED_HYPERPARAMS.get('use_swish', False))
        use_residual = config.get('use_residual', IMPROVED_HYPERPARAMS.get('use_residual', False))
        self.model = BiomassPredictor(
            input_dim=config['input_dim'],
            hidden_dims=config['hidden_dims'],
            output_dim=config['output_dim'],
            dropout=config['dropout'],
            use_swish=use_swish,
            use_residual=use_residual
        )
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        self.model.train()
        
        self.scaler = model_data['scaler']
        
        print(f"Image-only biomass model loaded from {filepath}")

def extract_test_features(test_df, preprocessor):
    print("\nExtracting features from test images...")
    
    unique_images = test_df['image_path'].unique()
    print(f"Processing {len(unique_images)} unique test images...")
    
    image_features_list = []
    image_paths_list = []
    
    for idx, img_path in enumerate(unique_images):
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(unique_images)} images...")
        
        if not Path(img_path).exists():
            print(f"  Warning: Image not found: {img_path}")
            feat_dim = 1536
            features = np.zeros(feat_dim)
        else:
            features = preprocessor.extract_image_features(img_path)
            if features is None:
                feat_dim = 1536
                features = np.zeros(feat_dim)
        
        image_features_list.append(features)
        image_paths_list.append(img_path)
    
    X_images = np.array(image_features_list)
    print(f"✓ Extracted image features: {X_images.shape}")
    
    return X_images, image_paths_list

def load_models(stage1_path=None, stage2_path=None):
    if stage2_path is None:
        stage2_path = KAGGLE_STAGE2_MODEL
    print("Loading trained models...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if USE_METADATA:
        if stage1_path is None:
            stage1_path = KAGGLE_STAGE1_MODEL
        stage1_trainer = Stage1Trainer(device=device)
        if not Path(stage1_path).exists():
            raise FileNotFoundError(f"Stage 1 model not found: {stage1_path}. Train models first!")
        stage1_trainer.load_models(stage1_path)
        stage1_trainer.model.eval()
        print(f"✓ Stage 1 model loaded from {stage1_path}")
        
        stage2_trainer = Stage2Trainer(stage1_trainer=stage1_trainer, device=device)
        if not Path(stage2_path).exists():
            raise FileNotFoundError(f"Stage 2 model not found: {stage2_path}. Train models first!")
        stage2_trainer.load_models(stage2_path)
        stage2_trainer.model.eval()
        print(f"✓ Stage 2 model loaded from {stage2_path}")
        
        return stage1_trainer, stage2_trainer
    else:
        trainer = ImageOnlyBiomassTrainer(device=device)
        image_only_path = KAGGLE_IMAGE_ONLY_MODEL
        if not Path(image_only_path).exists():
            raise FileNotFoundError(f"Model not found: {image_only_path}. Train models first!")
        trainer.load_models(image_only_path)
        trainer.model.eval()
        print(f"✓ Image-only biomass model loaded from {stage2_path}")
        
        return None, trainer

def predict_test_set(test_csv=None, 
                     train_csv=None,
                     stage1_model=None,
                     stage2_model=None,
                     output_csv=None):
    if stage1_model is None:
        stage1_model = KAGGLE_STAGE1_MODEL
    if stage2_model is None:
        # Use appropriate model based on USE_METADATA flag
        stage2_model = KAGGLE_STAGE2_MODEL if USE_METADATA else KAGGLE_IMAGE_ONLY_MODEL
    if output_csv is None:
        output_csv = KAGGLE_SUBMISSION
    
    print("="*70)
    print("GENERATING PREDICTIONS FOR TEST SET")
    print("="*70)
    
    data_dir = KAGGLE_DATA_DIR
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}. Please ensure {KAGGLE_DATA_DIR} exists.")
    
    if test_csv is None:
        test_csv = KAGGLE_TEST_CSV
        if not Path(test_csv).exists():
            raise FileNotFoundError(f"test.csv not found at {test_csv}")
    
    if train_csv is None:
        train_csv = KAGGLE_TRAIN_CSV
        if not Path(train_csv).exists():
            raise FileNotFoundError(f"train.csv not found at {train_csv}")
    
    test_df = pd.read_csv(test_csv)
    print(f"\nTest data loaded: {len(test_df)} samples")
    print(f"Unique images: {test_df['image_path'].nunique()}")
    
    train_df = pd.read_csv(train_csv)
    print(f"Training data loaded (for preprocessing fit): {len(train_df)} samples")
    
    test_df['image_path'] = test_df['image_path'].apply(
        lambda x: os.path.join(data_dir, x) if not os.path.isabs(x) else x
    )
    
    print("\nInitializing feature preprocessor...")
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train_df)
    print("✓ Preprocessor initialized and fitted")
    
    X_images, image_paths_list = extract_test_features(test_df, preprocessor)
    
    print("\nLoading trained models...")
    stage1_trainer, stage2_trainer = load_models(stage1_model, stage2_model)
    
    if USE_METADATA:
        print("\nPredicting metadata using Stage 1 model...")
        predicted_metadata = stage1_trainer.predict(X_images)
        print(f"✓ Predicted metadata shape: {predicted_metadata.shape}")
        
        print("\nPreparing combined features (metadata + image)...")
        X_combined = np.concatenate([predicted_metadata, X_images], axis=1)
        print(f"✓ Combined features shape: {X_combined.shape} (5 metadata + 1536 image = 1541)")
        
        print("\nPredicting biomass targets using Stage 2 model...")
        biomass_predictions = stage2_trainer.predict(X_combined)
    else:
        print("\nUsing only image features (NO metadata)...")
        print(f"✓ Image features shape: {X_images.shape} (1536 features)")
        
        print("\nPredicting biomass targets using image-only model...")
        biomass_predictions = stage2_trainer.predict(X_images)
    print(f"✓ Biomass predictions shape: {biomass_predictions.shape}")
    
    print("\nFormatting predictions for submission...")
    target_names = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
    
    image_to_predictions = {}
    for idx, img_path in enumerate(image_paths_list):
        image_to_predictions[img_path] = biomass_predictions[idx]
    
    submission_rows = []
    for _, row in test_df.iterrows():
        img_path = row['image_path']
        target_name = row['target_name']
        sample_id = row['sample_id']
        
        if img_path in image_to_predictions:
            predictions = image_to_predictions[img_path]
            target_idx = target_names.index(target_name)
            target_value = predictions[target_idx]
        else:
            target_value = 0.0
        
        submission_rows.append({
            'sample_id': sample_id,
            'target': target_value
        })
    
    submission_df = pd.DataFrame(submission_rows)
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    print(f"\nSaving predictions to {output_csv}...")
    submission_df.to_csv(output_csv, index=False)
    print(f"✓ Saved {len(submission_df)} predictions to {output_csv}")
    
    print("\n" + "="*70)
    print("PREDICTION COMPLETE")
    print("="*70)
    print(f"\nSubmission file: {output_csv}")
    print(f"Total predictions: {len(submission_df)}")
    print(f"Unique images: {test_df['image_path'].nunique()}")
    print(f"Targets per image: 5")
    
    print("\nPrediction statistics:")
    for target_name in target_names:
        target_values = submission_df[submission_df['sample_id'].str.contains(target_name)]['target'].values
        print(f"  {target_name}: mean={target_values.mean():.4f}, min={target_values.min():.4f}, max={target_values.max():.4f}")
    
    return submission_df

if __name__ == '__main__':
    print("="*70)
    print("COMPLETE WORKFLOW: PREPROCESSING -> TRAINING -> PREDICTION")
    print("="*70)
    print(f"Number of training repetitions: {NUM_TRAINING_REPEATS}")
    print("Running BOTH modes: with metadata and without metadata")
    print("="*70)
    
    generate_processed_data()
    
    # ========== TRAINING WITH METADATA ==========
    print("\n" + "="*80)
    print("="*80)
    print("PART 1: TRAINING WITH METADATA")
    print("="*80)
    print("="*80)
    
    USE_METADATA = True
    # Two-stage training: Stage 1 (metadata) + Stage 2 (biomass with metadata)
    for repeat_num in range(NUM_TRAINING_REPEATS):
            print("\n" + "="*70)
            print(f"TWO-STAGE MODEL TRAINING - REPETITION {repeat_num + 1}/{NUM_TRAINING_REPEATS}")
            print("="*70)
            print("\nStage 1: Predict metadata (5 features) from image features (1536)")
            print("Stage 2: Predict biomass targets (5) using predicted metadata + images")
            print("="*70)
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"\nUsing device: {device}")
            
            stage1_trainer = Stage1Trainer(
                processed_csv=None,
                batch_size=IMPROVED_HYPERPARAMS.get('batch_size', 64),
                learning_rate=IMPROVED_HYPERPARAMS.get('learning_rate', 3e-4),
                num_epochs=IMPROVED_HYPERPARAMS.get('num_epochs', 300),
                hidden_dims=IMPROVED_HYPERPARAMS.get('hidden_dims', [1024, 768, 512, 256]),
                dropout=IMPROVED_HYPERPARAMS.get('dropout', 0.3),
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
                batch_size=IMPROVED_HYPERPARAMS.get('batch_size', 64),
                learning_rate=IMPROVED_HYPERPARAMS.get('learning_rate', 3e-4),
                num_epochs=IMPROVED_HYPERPARAMS.get('num_epochs', 300),
                hidden_dims=IMPROVED_HYPERPARAMS.get('hidden_dims', [1024, 768, 512, 256]),
                dropout=IMPROVED_HYPERPARAMS.get('dropout', 0.3),
                device=device
            )
            
            X_combined, y_biomass = stage2_trainer.load_data(use_oof=True)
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
    print("TRAINING WITH METADATA COMPLETE")
    print("="*70)
    
    # Generate predictions with metadata
    print("\n" + "="*80)
    print("GENERATING PREDICTIONS WITH METADATA")
    print("="*80)
    predict_test_set(output_csv=KAGGLE_SUBMISSION)
    
    # ========== TRAINING WITHOUT METADATA ==========
    print("\n" + "="*80)
    print("="*80)
    print("PART 2: TRAINING WITHOUT METADATA")
    print("="*80)
    print("="*80)
    
    USE_METADATA = False
    
    # Single-stage training: Direct biomass prediction from images only
    for repeat_num in range(NUM_TRAINING_REPEATS):
        print("\n" + "="*70)
        print(f"IMAGE-ONLY MODEL TRAINING - REPETITION {repeat_num + 1}/{NUM_TRAINING_REPEATS}")
        print("="*70)
        print("\nTraining biomass predictor using ONLY image features (NO metadata)")
        print("="*70)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nUsing device: {device}")
        
        trainer = ImageOnlyBiomassTrainer(
            processed_csv=None,
            batch_size=IMPROVED_HYPERPARAMS.get('batch_size', 64),
            learning_rate=IMPROVED_HYPERPARAMS.get('learning_rate', 3e-4),
            num_epochs=IMPROVED_HYPERPARAMS.get('num_epochs', 300),
            hidden_dims=IMPROVED_HYPERPARAMS.get('hidden_dims', [1024, 768, 512, 256]),
            dropout=IMPROVED_HYPERPARAMS.get('dropout', 0.3),
            device=device
        )
        
        X_images, y_biomass = trainer.load_data()
        weighted_r2 = trainer.train(X_images, y_biomass, model_path=None)
        trainer.save_models()
        
        print("\n" + "="*70)
        print(f"TRAINING COMPLETE - REPETITION {repeat_num + 1}/{NUM_TRAINING_REPEATS}")
        print("="*70)
        print(f"\nFinal Weighted R²: {weighted_r2:.4f}")
    
    print("\n" + "="*70)
    print("TRAINING WITHOUT METADATA COMPLETE")
    print("="*70)
    
    # Generate predictions without metadata
    print("\n" + "="*80)
    print("GENERATING PREDICTIONS WITHOUT METADATA")
    print("="*80)
    predict_test_set(output_csv=KAGGLE_SUBMISSION_NO_METADATA)
    
    print("\n" + "="*80)
    print("="*80)
    print("ALL WORKFLOWS COMPLETE")
    print("="*80)
    print(f"✓ Submission with metadata: {KAGGLE_SUBMISSION}")
    print(f"✓ Submission without metadata: {KAGGLE_SUBMISSION_NO_METADATA}")
    print("="*80)

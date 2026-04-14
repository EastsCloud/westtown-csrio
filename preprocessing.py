import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import warnings
import os
import torch
import torch.nn as nn
from PIL import Image
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
warnings.filterwarnings('ignore')

KAGGLE_BASE_DIR = 'kaggle'
KAGGLE_INPUT_DIR = os.path.join(KAGGLE_BASE_DIR, 'input')
KAGGLE_WORKING_DIR = os.path.join(KAGGLE_BASE_DIR, 'working')
KAGGLE_DATA_DIR = os.path.join(KAGGLE_INPUT_DIR, 'csiro-biomass')
KAGGLE_EFFICIENTNET_DIR = os.path.join(KAGGLE_INPUT_DIR, 'efficientnet-b3', 'pytorch', 'default', '1')
KAGGLE_PROCESSED_DATA = os.path.join(KAGGLE_WORKING_DIR, 'processed_data.csv')
KAGGLE_TRAIN_CSV = os.path.join(KAGGLE_DATA_DIR, 'train.csv')
KAGGLE_TEST_CSV = os.path.join(KAGGLE_DATA_DIR, 'test.csv')
KAGGLE_EFFICIENTNET_PTH = os.path.join(KAGGLE_EFFICIENTNET_DIR, 'tf_efficientnet_b3_ns-9d44bf68.pth')

FORCE_REPROCESS_DATA = False
USE_INTERNET_PRETRAINED = False


class ImageFeatureExtractor:
    
    def __init__(self):
        self.cnn_extractor = None
        self.image_transform = None
        self._expected_feat_dim = 1536
        self._init_cnn_extractor()
    
    def _init_cnn_extractor(self):
        print("Initializing EfficientNet B3 feature extractor...")
        
        if USE_INTERNET_PRETRAINED:
            print("Using timm's pretrained=True (internet download)")
            model = timm.create_model('tf_efficientnet_b3_ns', pretrained=True, num_classes=0)
        else:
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
                    missing_keys, unexpected_keys = model.load_state_dict(clean_state_dict, strict=False)
                    
                    if len(missing_keys) >= 10 or len(unexpected_keys) >= 10:
                        raise AssertionError(f"Too many mismatched keys! Missing: {len(missing_keys)}, Unexpected: {len(unexpected_keys)}")
                    
                    print(f"✓ Successfully loaded weights")
                    if missing_keys:
                        print(f"  Missing keys: {len(missing_keys)} (expected < 10)")
                    if unexpected_keys:
                        print(f"  Unexpected keys: {len(unexpected_keys)} (expected < 10)")
                except Exception as e:
                    import traceback
                    print(f"ERROR: Could not load weights from {local_pth_path}: {e}")
                    traceback.print_exc()
                    raise
            else:
                raise FileNotFoundError(f"Model weights not found at {local_pth_path}")
        
        model.eval()
        
        # Use timm's data config for correct preprocessing
        cfg = resolve_data_config({}, model=model)
        self.image_transform = create_transform(**cfg)
        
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


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate processed_data.csv from training data')
    parser.add_argument('--train_csv', type=str, default=None, help='Path to train.csv (auto-detects if not provided)')
    parser.add_argument('--output', type=str, default=None, help='Output file path')
    parser.add_argument('--data_dir', type=str, default=None, help='Data directory')
    args = parser.parse_args()
    
    generate_processed_data(train_csv=args.train_csv, output_file=args.output, data_dir=args.data_dir)

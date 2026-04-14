import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from evaluate import TARGET_WEIGHTS
import os

KAGGLE_BASE_DIR = 'kaggle'
KAGGLE_WORKING_DIR = os.path.join(KAGGLE_BASE_DIR, 'working')
KAGGLE_PROCESSED_DATA = os.path.join(KAGGLE_WORKING_DIR, 'processed_data.csv')

class MetadataFromImageDataLoader:
    
    def __init__(self, processed_csv=None):
        if processed_csv is None:
            processed_csv = KAGGLE_PROCESSED_DATA
        self.processed_csv = processed_csv
        
        if not Path(processed_csv).exists():
            raise FileNotFoundError(f"processed_data.csv not found at {processed_csv}. Please run preprocessing.py to generate it first.")
    
    def prepare_train_data(self):
        print(f"Loading from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        metadata_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State_encoded', 'Species_encoded', 'DayOfYear']
        
        X_images = processed_df[img_feat_cols].values
        y_metadata = processed_df[metadata_cols].values
        
        print(f"Loaded {len(processed_df)} samples from {self.processed_csv}")
        print(f"Image features shape: {X_images.shape} (n_samples, 1536)")
        print(f"Metadata targets shape: {y_metadata.shape} (n_samples, 5)")
        
        return X_images, y_metadata
    
    def get_train_val_split(self, test_size=0.2, random_state=42):
        processed_df = pd.read_csv(self.processed_csv)
        
        unique_images = processed_df['image_path'].unique()
        train_images, val_images = train_test_split(
            unique_images, 
            test_size=test_size, 
            random_state=random_state
        )
        
        train_mask = processed_df['image_path'].isin(train_images)
        val_mask = processed_df['image_path'].isin(val_images)
        
        train_unique = processed_df[train_mask]['image_path'].unique()
        val_unique = processed_df[val_mask]['image_path'].unique()
        
        return train_unique, val_unique


class BiomassFromFeaturesDataLoader:
    
    def __init__(self, processed_csv=None):
        if processed_csv is None:
            processed_csv = KAGGLE_PROCESSED_DATA
        self.processed_csv = processed_csv
        
        if not Path(processed_csv).exists():
            raise FileNotFoundError(f"processed_data.csv not found at {processed_csv}. Please run preprocessing.py to generate it first.")
    
    def prepare_train_data(self, stage1_trainer=None):
        print(f"Loading from {self.processed_csv}...")
        processed_df = pd.read_csv(self.processed_csv)
        
        img_feat_cols = sorted([c for c in processed_df.columns if c.startswith('img_feat_')],
                              key=lambda x: int(x.split('_')[-1]))
        metadata_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State_encoded', 'Species_encoded', 'DayOfYear']
        target_cols = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
        
        metadata_features = processed_df[metadata_cols].values
        image_features = processed_df[img_feat_cols].values
        
        if stage1_trainer is not None:
            print("Predicting metadata using Stage 1 model...")
            predicted_metadata = stage1_trainer.predict(image_features)
            X_combined = np.concatenate([predicted_metadata, image_features], axis=1)
            print(f"Using predicted metadata from Stage 1 (shape: {predicted_metadata.shape})")
        else:
            X_combined = np.concatenate([metadata_features, image_features], axis=1)
        
        y_biomass = processed_df[target_cols].values
        
        print(f"Loaded {len(processed_df)} samples from {self.processed_csv}")
        print(f"Combined features shape: {X_combined.shape} (n_samples, 1541 = 5 metadata + 1536 image)")
        print(f"Biomass targets shape: {y_biomass.shape} (n_samples, 5)")
        
        weights = np.array([TARGET_WEIGHTS['Dry_Clover_g'],
                           TARGET_WEIGHTS['Dry_Dead_g'],
                           TARGET_WEIGHTS['Dry_Green_g'],
                           TARGET_WEIGHTS['Dry_Total_g'],
                           TARGET_WEIGHTS['GDM_g']])
        
        return X_combined, y_biomass, weights
    
    def get_train_val_split(self, test_size=0.2, random_state=42):
        processed_df = pd.read_csv(self.processed_csv)
        
        unique_images = processed_df['image_path'].unique()
        train_images, val_images = train_test_split(
            unique_images, 
            test_size=test_size, 
            random_state=random_state
        )
        
        train_mask = processed_df['image_path'].isin(train_images)
        val_mask = processed_df['image_path'].isin(val_images)
        
        train_unique = processed_df[train_mask]['image_path'].unique()
        val_unique = processed_df[val_mask]['image_path'].unique()
        
        return train_unique, val_unique

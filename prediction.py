import pandas as pd
import numpy as np
import torch
from pathlib import Path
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
KAGGLE_SUBMISSION = os.path.join(KAGGLE_WORKING_DIR, 'submission.csv')
KAGGLE_TRAIN_CSV = os.path.join(KAGGLE_DATA_DIR, 'train.csv')
KAGGLE_TEST_CSV = os.path.join(KAGGLE_DATA_DIR, 'test.csv')

from training import Stage1Trainer, Stage2Trainer
from preprocessing import FeaturePreprocessor


def load_models(stage1_path=None, stage2_path=None):
    if stage1_path is None:
        stage1_path = KAGGLE_STAGE1_MODEL
    if stage2_path is None:
        stage2_path = KAGGLE_STAGE2_MODEL
    print("Loading trained models...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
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


def predict_test_set(test_csv=None, 
                     train_csv=None,
                     stage1_model=None,
                     stage2_model=None,
                     output_csv=None):
    if stage1_model is None:
        stage1_model = KAGGLE_STAGE1_MODEL
    if stage2_model is None:
        stage2_model = KAGGLE_STAGE2_MODEL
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
    
    print("\nPredicting metadata using Stage 1 model...")
    predicted_metadata = stage1_trainer.predict(X_images)
    print(f"✓ Predicted metadata shape: {predicted_metadata.shape}")
    
    print("\nPreparing combined features (metadata + image)...")
    X_combined = np.concatenate([predicted_metadata, X_images], axis=1)
    print(f"✓ Combined features shape: {X_combined.shape} (5 metadata + 1536 image = 1541)")
    
    print("\nPredicting biomass targets using Stage 2 model...")
    biomass_predictions = stage2_trainer.predict(X_combined)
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
    submission_df = predict_test_set(
        test_csv=None,
        train_csv=None,
        stage1_model=None,
        stage2_model=None,
        output_csv=None
    )
    
    print("\nFirst few rows of submission:")
    print(submission_df.head(10))


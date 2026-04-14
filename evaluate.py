import pandas as pd
import numpy as np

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

def evaluate_predictions(predictions_df, ground_truth_df):
    merged = predictions_df.merge(
        ground_truth_df[['sample_id', 'target_name', 'target']],
        on='sample_id',
        suffixes=('_pred', '_true')
    )
    
    merged['weight'] = merged['target_name'].map(TARGET_WEIGHTS)
    
    overall_r2 = weighted_r2_score(
        merged['target_true'],
        merged['target_pred'],
        merged['weight']
    )
    
    per_target_r2 = {}
    for target in TARGET_WEIGHTS.keys():
        target_data = merged[merged['target_name'] == target]
        if len(target_data) > 0:
            per_target_r2[target] = weighted_r2_score(
                target_data['target_true'],
                target_data['target_pred'],
                np.ones(len(target_data))
            )
    
    return overall_r2, per_target_r2

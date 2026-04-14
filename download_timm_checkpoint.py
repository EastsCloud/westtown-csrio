"""
Script to download timm EfficientNet B3 weights and save them in a format
that can be loaded offline. Run this ONCE locally with internet, then upload
the saved .pth file to Kaggle.
"""
import torch
import timm
from pathlib import Path

print("="*70)
print("DOWNLOADING TIMM EFFICIENTNET B3 WEIGHTS FOR OFFLINE USE")
print("="*70)

# Create model with pretrained weights
print("\n1. Creating model with pretrained=True...")
model = timm.create_model('tf_efficientnet_b3_ns', pretrained=True)
print(f"   ✓ Model created")

# Get the state dict
state_dict = model.state_dict()
print(f"   Total parameters: {len(state_dict)}")

# Check some sample keys to verify it's timm format
sample_keys = list(state_dict.keys())[:5]
print(f"   Sample keys: {sample_keys}")

# Save the checkpoint
output_path = Path('efficientnet_b3_timm_compatible.pth')
print(f"\n2. Saving checkpoint to {output_path}...")
torch.save(state_dict, output_path)
print(f"   ✓ Saved to {output_path}")

# Verify it can be loaded
print(f"\n3. Verifying checkpoint can be loaded...")
checkpoint = torch.load(output_path, map_location='cpu')
loaded_keys = set(checkpoint.keys())
original_keys = set(state_dict.keys())

if loaded_keys == original_keys:
    print(f"   ✓ Verification successful!")
    print(f"   All {len(loaded_keys)} keys match")
    
    # Test loading into a fresh model
    model2 = timm.create_model('tf_efficientnet_b3_ns', pretrained=False)
    missing, unexpected = model2.load_state_dict(checkpoint, strict=False)
    
    if len(missing) == 0 and len(unexpected) == 0:
        print(f"   ✓ Can load into new model with 100% match!")
    else:
        print(f"   ⚠ Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")
else:
    print(f"   ✗ Verification failed!")

print(f"\n" + "="*70)
print("CHECKPOINT READY FOR UPLOAD TO KAGGLE")
print("="*70)
print(f"\nUpload this file to Kaggle:")
print(f"  {output_path.absolute()}")
print(f"\nThen update the path in your code to:")
print(f"  KAGGLE_EFFICIENTNET_PTH = 'kaggle/input/YOUR_DATASET_NAME/efficientnet_b3_timm_compatible.pth'")

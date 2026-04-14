import torch
import torch.nn as nn
from PIL import Image
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

IMAGE_PATH = r'E:\CSRIO\kaggle\input\csiro-biomass\test\ID1001187975.jpg'
EFFICIENTNET_PTH = r'E:\CSRIO\kaggle\input\efficientnet-b3\pytorch\default\1\tf_efficientnet_b3_ns-9d44bf68.pth'

# Create model with num_classes=0 to ensure pooled 1536-d features
model = timm.create_model('tf_efficientnet_b3_ns', pretrained=False, num_classes=0)

# Load checkpoint
checkpoint = torch.load(EFFICIENTNET_PTH, map_location='cpu')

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

# Load state dict and check
missing_keys, unexpected_keys = model.load_state_dict(clean_state_dict, strict=False)

assert len(missing_keys) < 10 and len(unexpected_keys) < 10, (missing_keys[:5], unexpected_keys[:5])

print(f"✓ Loaded weights successfully")
if missing_keys:
    print(f"  Missing keys: {len(missing_keys)}")
if unexpected_keys:
    print(f"  Unexpected keys: {len(unexpected_keys)}")

model.eval()

# Use timm's data config for correct preprocessing
cfg = resolve_data_config({}, model=model)
transform = create_transform(**cfg)

print(f"Loading image: {IMAGE_PATH}")
img = Image.open(IMAGE_PATH).convert('RGB')
img_tensor = transform(img).unsqueeze(0)

with torch.inference_mode():
    features = model(img_tensor)

print(f"Feature shape: {features.shape}")
assert features.shape == (1, 1536), f"Expected (1, 1536), got {features.shape}"

features = features.squeeze(0).cpu().numpy()
print(f"Feature vector shape: {features.shape}")
print(f"First 10 values: {features[:10]}")

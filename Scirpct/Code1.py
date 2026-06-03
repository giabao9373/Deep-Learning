import ultralytics
import torch
print(f"YOLO version: {ultralytics.__version__}")
print(f"MPS (GPU Mac) available: {torch.backends.mps.is_available()}")
exit()
import torch, torchvision

print(f"PyTorch: {torch.__version__}")
print(f"TorchVision: {torchvision.__version__}")
print(f"CUDA: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Test TorchVision CUDA ops (alternative check)
from torchvision.ops import nms
print(f"NMS CUDA test: {nms(torch.rand(3,4).cuda(), torch.rand(3).cuda(), 0.5)}")
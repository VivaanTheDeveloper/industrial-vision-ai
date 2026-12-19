"""Show whether PyTorch can use the GPU, by running a real convolution on it."""

import torch

print(f"PyTorch {torch.__version__}, GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    images = torch.rand(8, 3, 224, 224)
    layer = torch.nn.Conv2d(3, 16, 3)
    with torch.inference_mode():
        on_cpu = layer(images)
        on_gpu = layer.cuda()(images.cuda()).cpu()
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"{torch.cuda.get_device_name(0)}, {memory_gb:.1f} GB")
    print(f"Largest CPU/GPU difference in a test convolution: {(on_cpu - on_gpu).abs().max():.1e}")

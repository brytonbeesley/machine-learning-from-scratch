import numpy as np
import torch

array = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
])

tensor = torch.from_numpy(array)

print(tensor)
print("Shape:", tensor.shape)
print("Dimensions:", tensor.ndim)
print("Data type:", tensor.dtype)
print("Device:", tensor.device)
print("Stride:", tensor.stride())
print("Requires gradient:", tensor.requires_grad)

transposed = tensor.T

print(transposed)
print(transposed.shape)
print(transposed.stride())
print(transposed.is_contiguous())

tensor64 = torch.from_numpy(array)
tensor32 = tensor64.to(torch.float32)

print(tensor64.dtype)
print(tensor32.dtype)

print(tensor64.element_size())
print(tensor32.element_size())

array = np.array([1.0, 2.0, 3.0])

a = torch.from_numpy(array)
b = torch.tensor(array)

array[0] = 100.0

print(a)
print(b)
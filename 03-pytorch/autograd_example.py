import torch

x = torch.tensor(4.0, requires_grad=True)

f = x ** 2 + 3 * x + 2

print("Function value:", f.item())

print("x.grad_fn:", x.grad_fn)
print("f.grad_fn:", f.grad_fn)
print("x.is_leaf:", x.is_leaf)
print("f.is_leaf:", f.is_leaf)

f.backward()

print("Derivative:", x.grad.item())

print(x.grad)

x.grad.zero_()
# or
x.grad = None

f = x ** 2 + 3 * x + 2
f.backward()

print(x.grad)
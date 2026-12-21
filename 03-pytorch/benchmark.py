import statistics
import time

import torch

from torch import nn


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def benchmark(
    device_name,
    batch_size,
    hidden_size,
    steps=30,
    repeats=3
):

    device = torch.device(device_name)

    # Construct identical random data and initial weights
    # on the CPU for every benchmark.
    torch.manual_seed(42)

    x = torch.randn(
        batch_size, 1,
        dtype=torch.float32
    )

    y = x ** 2

    model = nn.Sequential(
        nn.Linear(1, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, 1)
    )

    x = x.to(device)
    y = y.to(device)
    model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.MSELoss()

    def training_step():

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x)
        loss = loss_function(predictions, y)

        loss.backward()
        optimizer.step()

    # Warm up the device and computational kernels.
    for _ in range(10):
        training_step()

    synchronize(device)

    measurements = []

    for _ in range(repeats):

        synchronize(device)

        start = time.perf_counter()

        for _ in range(steps):
            training_step()

        synchronize(device)

        elapsed = time.perf_counter() - start

        milliseconds_per_step = (
            elapsed / steps
        ) * 1000

        measurements.append(milliseconds_per_step)

    return statistics.median(measurements)


if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is unavailable.")


configurations = [
    (640, 8),
    (4096, 8),
    (640, 128),
    (4096, 128),
    (16384, 128),
    (16384, 512),
    (32768, 1024)
]

print(
    f"{'Batch':>8} "
    f"{'Hidden':>8} "
    f"{'CPU ms':>12} "
    f"{'GPU ms':>12} "
    f"{'Speedup':>10}"
)

for batch_size, hidden_size in configurations:

    cpu_time = benchmark(
        "cpu",
        batch_size,
        hidden_size
    )

    gpu_time = benchmark(
        "mps",
        batch_size,
        hidden_size
    )

    speedup = cpu_time / gpu_time

    print(
        f"{batch_size:8d} "
        f"{hidden_size:8d} "
        f"{cpu_time:12.3f} "
        f"{gpu_time:12.3f} "
        f"{speedup:9.2f}x"
    )


def benchmark_matmul(device_name, size, repeats=10):

    device = torch.device(device_name)

    a = torch.randn(
        size, size,
        device=device,
        dtype=torch.float32
    )

    b = torch.randn(
        size, size,
        device=device,
        dtype=torch.float32
    )

    for _ in range(3):
        c = a @ b

    synchronize(device)

    start = time.perf_counter()

    for _ in range(repeats):
        c = a @ b

    synchronize(device)

    elapsed = time.perf_counter() - start

    return elapsed * 1000 / repeats


print("\nDense matrix multiplication:")

for size in [64, 256, 1024, 2048, 4096]:

    cpu_ms = benchmark_matmul("cpu", size)
    gpu_ms = benchmark_matmul("mps", size)

    print(
        f"{size:5d} x {size:<5d} "
        f"CPU={cpu_ms:9.3f} ms "
        f"GPU={gpu_ms:9.3f} ms "
        f"speedup={cpu_ms/gpu_ms:.2f}x"
    )
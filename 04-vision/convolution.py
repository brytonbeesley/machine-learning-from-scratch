import numpy as np


def conv2d_manual(x, kernel, stride=1, padding=0, bias=0.0):
    x = np.pad(
        x,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    h, w = x.shape
    kh, kw = kernel.shape

    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            row = i * stride
            col = j * stride

            patch = x[row:row + kh, col:col + kw]

            # TODO:
            # Multiply corresponding elements of patch and kernel.
            feature_map = patch * kernel

            # Sum their products and add the bias.
            convolution = feature_map.sum() + bias

            # Assign the resulting scalar to output[i, j].
            output[i, j] = convolution

    return output
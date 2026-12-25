"""Convolutions of one image on the CPU that several processes can run at once without slowing each other down (D-148).

PyTorch gathers every patch of the image in one table and multiplies it by the filters. For the largest layer that
table takes 15 MB, so nine rollout workers wait for memory. Here the same product is done by strips of rows whose
table fits in the cache. The result must have PyTorch's own bits; where it does not, PyTorch's convolution is used.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

STRIP_VALUES = 184_320  # numbers in the table of a strip: 0.7 MB
STRIP_COLUMNS = 2_560
EDGE = 16  # columns at each end of the whole product that the matrix library rounds another way


def _by_strips(x: Any, weight: Any, bias: Any, stride: int, padding: int, dilation: int, edges: bool) -> Any:
    image = F.pad(x, (padding,) * 4) if padding else x
    kernel = weight.shape[2]
    channels, height, width = image.shape[1:]
    reach = dilation * (kernel - 1)
    rows, cols = (height - reach - 1) // stride + 1, (width - reach - 1) // stride + 1
    filters, constant = weight.flatten(1), bias[:, None]
    values = channels * kernel * kernel
    step = max(1, min(STRIP_VALUES // values, STRIP_COLUMNS) // cols)
    strides = (height * width, dilation * width, dilation, stride * width, stride)
    parts = []
    for first in range(0, rows, step):
        count = min(step, rows - first)
        patches = image.as_strided((channels, kernel, kernel, count, cols), strides,
                                   image.storage_offset() + first * stride * width).reshape(values, count * cols)
        part = torch.addmm(constant, filters, patches)
        if edges and first == 0:
            part[:, :EDGE] = torch.addmm(constant, filters, patches[:, :EDGE].contiguous())
        if edges and first + count == rows:
            part[:, -EDGE:] = torch.addmm(constant, filters, patches[:, -EDGE:].contiguous())
        parts.append(part.view(-1, count, cols))
    return torch.cat(parts, 1)[None]


@lru_cache(maxsize=64)
def _exact_way(filters: tuple, image: tuple, stride: int, padding: int, dilation: int) -> bool | None:
    """Whether the strips need their edges redone to give PyTorch's bits here; None when they never do."""
    generator = torch.Generator().manual_seed(0)
    samples = [(torch.randn(image, generator=generator), torch.randn(filters, generator=generator),
                torch.randn(filters[0], generator=generator)) for _ in range(3)]
    with torch.no_grad():
        for edges in (False, True):
            try:
                if all(torch.equal(_by_strips(x, w, b, stride, padding, dilation, edges),
                                   F.conv2d(x, w, b, stride, padding, dilation)) for x, w, b in samples):
                    return edges
            except RuntimeError:  # an image smaller than the edges
                continue
    return None


def convolve(x: Any, weight: Any, bias: Any, stride: int = 1, padding: int = 0, dilation: int = 1) -> Any:
    """``F.conv2d`` of one float32 image on the CPU, without gradients, with the same bits."""
    # An image stored in another order, such as channels last, is convolved by torch another way.
    edges = _exact_way(tuple(weight.shape), tuple(x.shape), stride, padding, dilation) if x.is_contiguous() else None
    if edges is None:
        return F.conv2d(x, weight, bias, stride, padding, dilation)
    return _by_strips(x, weight, bias, stride, padding, dilation, edges)

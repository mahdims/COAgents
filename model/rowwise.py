import torch as th

# Rows of a per-node feature matrix processed together by apply_rowwise.
# About a thousand rows keeps the hidden layers of the wide MLPs small while the
# matrix products stay large enough to be efficient.
ROWWISE_TARGET_ROWS = 1024
# On a GPU each slice is a separate set of kernel launches, so slices are larger there.
ROWWISE_TARGET_ROWS_GPU = 16384


def rowwise_rows(l : int, device : th.device) -> int :
    """Rows per slice: a whole number of solutions of l rows, independent of the number of solutions."""
    target = ROWWISE_TARGET_ROWS if device.type == 'cpu' else ROWWISE_TARGET_ROWS_GPU
    return max(1, target // max(int(l), 1)) * int(l)


def apply_rowwise(module : th.nn.Module, x : th.Tensor, l : int) -> th.Tensor :
    """Apply a row-wise module to x in slices of whole solutions.

    x holds l rows per solution. In evaluation mode the result equals module(x),
    but the module's hidden activations only exist for one slice at a time.
    The slice size depends on l only, never on the number of solutions. In
    training mode (batch norm statistics, autograd) the module runs on all rows.
    """
    rows = rowwise_rows(l, x.device)
    if module.training or x.shape[0] <= rows :
        return module(x)
    out = None
    for start in range(0, x.shape[0], rows) :
        y = module(x[start : start + rows])
        if out is None :
            out = th.empty((x.shape[0],) + tuple(y.shape[1:]), dtype=y.dtype, device=y.device)
        out[start : start + rows] = y
    return out


def pooled_rowwise(fn, u : th.Tensor, v : th.Tensor, l : int, index : th.Tensor,
                   out : th.Tensor, alpha : float = 1.) -> th.Tensor :
    """out.index_add_(0, index, fn(cat(u repeated l times, v)), alpha) in slices of whole solutions.

    Equal to the one-shot form at inference: the rows are added to out in the same
    order, but the concatenated input and fn's activations exist for one slice at a time.
    u has one row per solution, v has l rows per solution.
    """
    l = int(l)
    rows = rowwise_rows(l, v.device)
    for start in range(0, v.shape[0], rows) :
        stop = min(v.shape[0], start + rows)
        x = th.cat((u[start // l : stop // l].repeat_interleave(l, 0), v[start : stop]), dim=1)
        out.index_add_(0, index[start : stop], fn(x), alpha=alpha)
    return out

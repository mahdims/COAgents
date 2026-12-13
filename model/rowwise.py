import torch as th

# Rows of a per-node feature matrix processed together by apply_rowwise.
# About a thousand rows keeps the hidden layers of the wide MLPs small while the
# matrix products stay large enough to be efficient.
ROWWISE_TARGET_ROWS = 1024


def apply_rowwise(module : th.nn.Module, x : th.Tensor, l : int) -> th.Tensor :
    """Apply a row-wise module to x in slices of whole solutions.

    x holds l rows per solution. In evaluation mode the result equals module(x),
    but the module's hidden activations only exist for one slice at a time.
    The slice size depends on l only, never on the number of solutions. In
    training mode (batch norm statistics, autograd) the module runs on all rows.
    """
    rows = max(1, ROWWISE_TARGET_ROWS // max(int(l), 1)) * int(l)
    if module.training or x.shape[0] <= rows :
        return module(x)
    out = None
    for start in range(0, x.shape[0], rows) :
        y = module(x[start : start + rows])
        if out is None :
            out = th.empty((x.shape[0],) + tuple(y.shape[1:]), dtype=y.dtype, device=y.device)
        out[start : start + rows] = y
    return out

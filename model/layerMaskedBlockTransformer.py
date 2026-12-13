
# This module is fast but limited to the same size vrp instances

import typing
import torch as th
import math
from collections import OrderedDict
from rowwise import apply_rowwise, pooled_rowwise


def simple_normalized_aggregation(n : th.LongTensor, l : int, z_nheads : int, z : th.FloatTensor) -> th.FloatTensor :
    assert (len(z.shape) == 2) and (not z.size(1) % z_nheads) , "Inconsistent shapes and heads number"
    z = th.nn.functional.normalize(z.view(z.size(0), z_nheads, -1), p=2, dim=-1, eps=1e-12).view(z.size(0), -1)
    z_new = th.zeros(n.sum(), z.shape[-1], dtype=z.dtype, device=z.device, requires_grad=True)
    z_new = z_new.index_add(0, th.arange(n.sum(), dtype=th.long, device=z.device).repeat(l), z, alpha=1./float(l))
    return z_new

class MaskedBlockTransformer(th.nn.Module) :
    def __init__(self, u_dim : int, v_dim : int, z_dim : int, nheads : int, z_nheads : int, dropout : float = 0.1) -> None :
        super(MaskedBlockTransformer, self).__init__()
        self.u_dim  = u_dim
        self.v_dim  = v_dim
        self.z_dim  = z_dim
        self.nheads = nheads
        self.z_nheads = z_nheads
        assert not v_dim % self.nheads , "The dimension of v tensor should be divisible by the number of heads."
        assert not z_dim % self.z_nheads , "The dimension of z tensor should be divisible by the number of z-heads."
        self.inv_sqrt_z_dim = 1. / math.sqrt(float(z_dim))

        self.Z = th.nn.Sequential(OrderedDict([
            ('linear1',  th.nn.Linear((self.u_dim + self.v_dim), 2 * (self.u_dim + self.v_dim), bias=True, dtype=th.float32)),
            ('relu1',    th.nn.ReLU(inplace=True)),
            ('linear2',  th.nn.Linear(2 * (self.u_dim + self.v_dim),  self.z_dim,               bias=True, dtype=th.float32))
        ]))

        self.Q = th.nn.Parameter(th.empty(self.nheads, self.z_dim, self.z_dim, dtype=th.float32))
        self.K = th.nn.Parameter(th.empty(self.nheads, self.z_dim, self.z_dim, dtype=th.float32))
        self.V = th.nn.Parameter(th.empty(self.nheads, self.v_dim // self.nheads, self.v_dim // self.nheads, dtype=th.float32))

        self.F = th.nn.Sequential(OrderedDict([
            ('linear1',  th.nn.Linear(v_dim, 2 * (v_dim + v_dim), bias=True, dtype=th.float32)),
            ('relu1',    th.nn.ReLU(inplace=True)),
            ('linear2',  th.nn.Linear(2 * (v_dim + v_dim), v_dim, bias=True, dtype=th.float32))
        ]))
        th.nn.init.xavier_uniform_(self.Z[0].weight.data) ; th.nn.init.zeros_(self.Z[0].bias)
        th.nn.init.xavier_uniform_(self.Z[2].weight.data) ; th.nn.init.zeros_(self.Z[2].bias)
        th.nn.init.xavier_uniform_(self.V)
        th.nn.init.xavier_uniform_(self.Q)
        th.nn.init.xavier_uniform_(self.K)

        th.nn.init.xavier_uniform_(self.F[0].weight.data) ; th.nn.init.zeros_(self.F[0].bias)
        th.nn.init.xavier_uniform_(self.F[2].weight.data) ; th.nn.init.zeros_(self.F[2].bias)

        self.bn_node_vo = th.nn.BatchNorm1d(v_dim)
        self.bn_node_v  = th.nn.BatchNorm1d(v_dim)

        self.dropout = dropout
        self.basin_mean_shortcut = False

        self.grad_tensors = [] # For debugging



    # True when the query and key weights are zero to float precision, so that every
    # attention score is zero. Checked once per set of weights.
    def attention_is_uniform(self) -> bool :
        key = (self.Q.data_ptr(), self.K.data_ptr(), self.Q._version, self.K._version)
        if getattr(self, '_uniform_key', None) != key :
            self._uniform_key = key
            self._uniform = bool(max(self.Q.abs().max().item(), self.K.abs().max().item()) < 1e-30)
        return self._uniform

    def forward(self,
                n : th.LongTensor,
                l : int,
                u : th.FloatTensor,
                v : th.FloatTensor,
                debug_layers : typing.Optional[typing.List[typing.Tuple[str, th.Tensor ]]] = None,
                attn_mask : typing.Optional[th.BoolTensor] = None, # [1, N, N] block mask, built here if not given
                ) -> th.FloatTensor:
        assert not v.size(-1) % self.nheads , "The dimension of v tensor should be divisible by the number of heads."
        # Debug
        #debug_layers.append(("u", u)) ; u.retain_grad()
        #debug_layers.append(("v", v)) ; v.retain_grad()

        # Optional shortcut. With query and key weights at zero (both released jump
        # checkpoints have them at about 1e-40) every score is zero, so the softmax is
        # uniform inside each basin and the attention is the mean over the basin's
        # solutions. Computing that mean directly skips the Z projection and the S x S
        # matrices. It agrees with the full computation only up to float rounding, which
        # is enough to change later search decisions, so it is off unless
        # basin_mean_shortcut is set.
        if self.basin_mean_shortcut and not self.training and self.attention_is_uniform() :
            vi = th.bmm(v.view(-1, self.nheads, v.size(-1) // self.nheads).transpose(0, 1), self.V)  # H x (S*l) x F
            vi = vi.view(self.nheads, -1, l, vi.size(-1)).permute(1, 2, 0, 3)                          # S x l x H x F
            # n may be a host tensor while v is on a GPU: the index and divisor go to v's device
            block_indices = th.repeat_interleave(th.arange(len(n), dtype=th.long, device=n.device), n).to(vi.device)
            sums = th.zeros((len(n),) + tuple(vi.shape[1:]), dtype=vi.dtype, device=vi.device).index_add_(0, block_indices, vi)
            vo = (sums / n.to(device=vi.device, dtype=vi.dtype).view(-1, 1, 1, 1))[block_indices].reshape(-1, v.size(-1))
            return self.bn_node_v(apply_rowwise(self.F, vo, l))

        # Construct global embedding z using simple multi-heads attention
        if self.training :
            z = self.Z.forward(th.concatenate((th.repeat_interleave(u, l, dim=0), v), dim=1))
            z = simple_normalized_aggregation(n, l, self.z_nheads, z)
        else :
            # simple_normalized_aggregation applied in slices of whole solutions, with the same
            # pooling index and the same order of additions
            S = int(n.sum()) ; Z = self.Z ; zh = self.z_nheads
            def projection(x) :
                y = Z.forward(x)
                return th.nn.functional.normalize(y.view(y.size(0), zh, -1), p=2, dim=-1, eps=1e-12).view(y.size(0), -1)
            z = pooled_rowwise(projection, u, v, l, th.arange(S, dtype=th.long, device=v.device).repeat(l),
                               th.zeros(S, self.z_dim, dtype=v.dtype, device=v.device), alpha=1./float(l))
        #Debug
        #debug_layers.append(("z", z)) ; z.retain_grad()

        # Construct query and key matrices
        q = th.bmm(z.unsqueeze(0).expand(self.nheads, -1, -1), self.Q) ; k = th.bmm(z.unsqueeze(0).expand(self.nheads, -1, -1), self.K)
        #Debug
        #debug_layers.append(("q", q)) ; q.retain_grad()
        #debug_layers.append(("k", k)) ; k.retain_grad()

        # Compute attention mask
        if attn_mask is None :
            block_indices  = th.repeat_interleave(th.arange(len(n), dtype=th.long, device=n.device), n)
            attn_mask = (block_indices.unsqueeze(1) != block_indices.unsqueeze(0))
            attn_mask = attn_mask.unsqueeze(0).to(q.device)  # adds head dimensions
        # Compute masked attention matrix
        attn_matrix = th.bmm(q, k.transpose(1, 2))
        if self.training :
            attn_matrix = attn_matrix.masked_fill(attn_mask, float('-inf')) # H x N x N
            # Compute softmax normalization
            attn_matrix = th.nn.functional.softmax(attn_matrix * self.inv_sqrt_z_dim, dim=2)
        else :
            # Same values, computed in place, with the query and key tensors freed first
            del q, k, z
            attn_matrix.masked_fill_(attn_mask, float('-inf')).mul_(self.inv_sqrt_z_dim)
            attn_matrix = th.nn.functional.softmax(attn_matrix, dim=2)
        # Debug
        #debug_layers.append(("attn_matrix", attn_matrix)) ; attn_matrix.retain_grad()

        # Multiply vi matrix with attention matrix
        # Construct values matrix
        vi = th.bmm(v.view(-1, self.nheads, v.size(-1) // self.nheads).transpose(0, 1), self.V) # (B*l) x F -> H x (B*l) x F
        # Debug
        #debug_layers.append(("vi", vi)) ; vi.retain_grad()

        # Multiply attentions
        #vo = th.einsum('h n m, h m l f -> h n l f', attn_matrix,  vi.view(nheads, nbatch, -1, nfeats)) # requires permtation
        #vo = th.bmm(th.repeat_interleave(attn_matrix, l, dim=0), vi.view(nheads, nbatch, -1, nfeats).transpose(1,2).reshape(-1, nbatch, nfeats)).view(nheads, l, nbatch, nfeats).transpose(1,2) # slow 2x
        vo = th.einsum('h n m, h m l f -> n l h f', attn_matrix, vi.view(self.nheads, -1, l, vi.size(-1))) # B x L x H x F
        vo = vo.reshape(-1, v.size(-1))
        if not self.training :
            del attn_matrix, vi
        # Debug
        #debug_layers.append(("vo", vo)) ; vo.retain_grad()

        # Dropout
        vo = th.nn.functional.dropout(vo, p=self.dropout, training=self.training)
        # Normalization postprocessing of residual connection
        #vo = self.bn_node_vo(v + vo)

        # Project batch the output
        v_new = apply_rowwise(self.F, vo, l)
        del vo
        # Debug
        #debug_layers.append(("v_new", v_new)) ; v_new.retain_grad()

        # Normalization final postprocessing
        v_new = self.bn_node_v(v_new)

        return v_new


if __name__ == "__main__" :
    u_dim  = 11
    z_dim  = 14
    v_dim  = 6
    nheads = 3
    z_nheads = 2
    assert not v_dim % nheads , "Incorrect v_dim or nheads"
    th.manual_seed(2004)

    # Create the layer
    mbt = MaskedBlockTransformer(u_dim, v_dim, z_dim, nheads, z_nheads)

    # Create data for the unittest
    n = th.tensor([3, 6, 2], dtype=th.long)
    l = 4
    u = th.rand(n.sum(),     u_dim, requires_grad=True)
    v = th.rand(n.sum() * l, v_dim, requires_grad=True)

    # Forward pass
    (u_new, v_new) = mbt.forward(n, l, u, v)

    print("Successfully completed!")



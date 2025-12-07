from typing import Optional
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

from ..backend_selection import array_api, BACKEND


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        tmp = LogSumExp(axes=(len(Z.shape) - 1,)).compute(Z).reshape((Z.shape[0], 1))
        return Z - tmp

    # TODO: not correct yet
    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        # out_grad: m x n; node: m x n; return: m x n
        z = node.inputs[0]
        axes = (-1,)
        max_z = z.realize_cached_data().max(axes, keepdims=True)  # m x 1
        exp_z = exp(z - max_z)  # m x n
        sum_exp_z = summation(exp_z, axes).reshape((z.shape[0], 1))  # m x 1
        return out_grad - out_grad * (exp_z / sum_exp_z.broadcast_to(z.shape))


def logsoftmax(a):
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        max_z_original = Z.max(self.axes, keepdims=True)
        max_z_reduce = Z.max(self.axes, keepdims=False)
        return (
            array_api.log(array_api.sum(array_api.exp(Z - max_z_original), self.axes))
            + max_z_reduce
        )

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        # out_grad: m x 1, node.inputs[0]: m x n, return: m x n
        z = node.inputs[0]  # m x n
        max_z = z.realize_cached_data().max(self.axes, keepdims=True)  # m x 1
        exp_z = exp(z - max_z)  # m x n
        sum_exp_z = summation(exp_z, self.axes)  # m x 1
        grad_sum_exp_z = out_grad / sum_exp_z  # m x 1
        expand_shape = list(z.shape)
        axes = range(len(expand_shape)) if self.axes is None else self.axes
        for axis in axes:
            expand_shape[axis] = 1
        grad_exp_z = grad_sum_exp_z.reshape(expand_shape).broadcast_to(z.shape)  # m x n
        return grad_exp_z * exp_z  # m x n


def logsumexp(a, axes=None):
    return LogSumExp(axes=axes)(a)

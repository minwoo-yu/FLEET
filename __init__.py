import torch
from torch.autograd import Function

try:
    import fleet_backend as backend
except ImportError:
    backend = None


class _ProjectFunction(Function):
    @staticmethod
    def forward(ctx, volume, phis, target, do_weight):
        ctx.save_for_backward(phis)
        ctx.target = target
        ctx.do_weight = do_weight
        if isinstance(target, tuple):
            return backend.project(volume, phis, *target, do_weight)
        return target.project(volume, phis, do_weight)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _BackprojFunction.apply(grad_output.contiguous(), phis, ctx.target, ctx.do_weight)
        return grad_in, None, None, None


class _BackprojFunction(Function):
    @staticmethod
    def forward(ctx, projection, phis, target, do_weight):
        ctx.save_for_backward(phis)
        ctx.target = target
        ctx.do_weight = do_weight
        if isinstance(target, tuple):
            return backend.backproj(projection, phis, *target, do_weight)
        return target.backproj(projection, phis, False, do_weight)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _ProjectFunction.apply(grad_output.contiguous(), phis, ctx.target, ctx.do_weight)
        return grad_in, None, None, None


class _FilteringFunction(Function):
    @staticmethod
    def forward(ctx, projection, phis, target):
        ctx.save_for_backward(phis)
        ctx.target = target
        out = projection.clone(memory_format=torch.contiguous_format)
        if isinstance(target, tuple):
            return backend.filtering(out, phis, *target, False)
        return target.filtering(out, phis, False)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = grad_output.clone(memory_format=torch.contiguous_format)
        if isinstance(ctx.target, tuple):
            return backend.filtering(grad_in, phis, *ctx.target, True), None, None
        return ctx.target.filtering(grad_in, phis, True), None, None


class _FBPFunction(Function):
    @staticmethod
    def forward(ctx, projection, phis, target):
        ctx.save_for_backward(phis)
        ctx.target = target
        proj_buf = projection.clone(memory_format=torch.contiguous_format)
        if isinstance(target, tuple):
            return backend.fbp(proj_buf, phis, *target)
        return target.fbp(proj_buf, phis, False)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        if isinstance(ctx.target, tuple):
            grad_in = backend.fbp_adjoint(grad_output.contiguous(), phis, *ctx.target)
        else:
            grad_in = ctx.target.fbp_adjoint(grad_output.contiguous(), phis)
        return grad_in, None, None


class Projector:
    def __init__(self):
        if backend is None:
            raise ImportError(
                "fleet_backend not found. Please run 'pip install . --no-build-isolation' in FLEET directory."
            )
        self._backend = backend.Projector()
        self._phis = None

    def set_angles(self, phis):
        self._phis = phis
        self._backend.set_angles(phis)

    def _resolve_phis(self, phis):
        if phis is not None:
            return phis
        if self._phis is None:
            raise RuntimeError("phis must be set before or during projection/backprojection call")
        return self._phis

    def project(self, volume, phis=None, do_weight=False):
        phis_t = self._resolve_phis(phis)
        out = (
            _ProjectFunction.apply(volume, phis_t, self._backend, do_weight)
            if torch.is_grad_enabled() and volume.requires_grad
            else self._backend.project(volume, phis_t, do_weight)
        )
        if phis is not None:
            self._phis = phis
        return out

    def backproj(self, projection, phis=None, do_weight=True, reuse_buffer=False):
        phis_t = self._resolve_phis(phis)
        out = (
            _BackprojFunction.apply(projection, phis_t, self._backend, do_weight)
            if torch.is_grad_enabled() and projection.requires_grad
            else self._backend.backproj(projection, phis_t, reuse_buffer, do_weight)
        )
        if phis is not None:
            self._phis = phis
        return out

    def fbp(self, projection, phis=None, reuse_buffer=False):
        phis_t = self._resolve_phis(phis)
        out = (
            _FBPFunction.apply(projection, phis_t, self._backend)
            if torch.is_grad_enabled() and projection.requires_grad
            else self._backend.fbp(projection, phis_t, reuse_buffer)
        )
        if phis is not None:
            self._phis = phis
        return out

    def filtering(self, projection, phis=None):
        phis_t = self._resolve_phis(phis)
        out = (
            _FilteringFunction.apply(projection, phis_t, self._backend)
            if torch.is_grad_enabled() and projection.requires_grad
            else self._backend.filtering(projection, phis_t, False)
        )
        if phis is not None:
            self._phis = phis
        return out

    def __getattr__(self, name):
        return getattr(self._backend, name)


def project(volume, phis, *geom_args, do_weight=False):
    if torch.is_grad_enabled() and volume.requires_grad:
        return _ProjectFunction.apply(volume, phis, geom_args, do_weight)
    return backend.project(volume, phis, *geom_args, do_weight)


def backproj(projection, phis, *geom_args, do_weight=True):
    if torch.is_grad_enabled() and projection.requires_grad:
        return _BackprojFunction.apply(projection, phis, geom_args, do_weight)
    return backend.backproj(projection, phis, *geom_args, do_weight)


def fbp(projection, phis, *geom_args):
    if torch.is_grad_enabled() and projection.requires_grad:
        return _FBPFunction.apply(projection, phis, geom_args)
    return backend.fbp(projection, phis, *geom_args)


def filtering(projection, phis, *geom_args):
    if torch.is_grad_enabled() and projection.requires_grad:
        return _FilteringFunction.apply(projection, phis, geom_args)
    return backend.filtering(projection, phis, *geom_args)

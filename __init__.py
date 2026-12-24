import torch
from torch.autograd import Function

try:
    import fleet_backend as backend
except ImportError:
    backend = None


class _ProjectFunction(Function):
    @staticmethod
    def forward(ctx, volume, phis, backend_proj):
        ctx.save_for_backward(phis)
        ctx.backend_proj = backend_proj
        return backend_proj.project(volume, phis)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _BackprojFunction.apply(grad_output.contiguous(), phis, ctx.backend_proj)
        return grad_in, None, None


class _BackprojFunction(Function):
    @staticmethod
    def forward(ctx, projection, phis, backend_proj):
        ctx.save_for_backward(phis)
        ctx.backend_proj = backend_proj
        return backend_proj.backproj(projection, phis, False)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _ProjectFunction.apply(grad_output.contiguous(), phis, ctx.backend_proj)
        return grad_in, None, None


class _StandaloneProjectFunction(Function):
    @staticmethod
    def forward(ctx, volume, phis, geom_args):
        ctx.save_for_backward(phis)
        ctx.geom_args = geom_args
        return backend.project(volume, phis, *geom_args)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _StandaloneBackprojFunction.apply(grad_output.contiguous(), phis, ctx.geom_args)
        return grad_in, None, None


class _StandaloneBackprojFunction(Function):
    @staticmethod
    def forward(ctx, projection, phis, geom_args):
        ctx.save_for_backward(phis)
        ctx.geom_args = geom_args
        return backend.backproj(projection, phis, *geom_args)

    @staticmethod
    def backward(ctx, grad_output):
        (phis,) = ctx.saved_tensors
        grad_in = _StandaloneProjectFunction.apply(grad_output.contiguous(), phis, ctx.geom_args)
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
            self._phis = phis
            return phis
        if self._phis is None:
            raise RuntimeError("phis must be set before or during projection/backprojection call")
        return self._phis

    def project(self, volume, phis=None):
        phis_t = self._resolve_phis(phis)
        if torch.is_grad_enabled() and volume.requires_grad:
            return _ProjectFunction.apply(volume, phis_t, self._backend)
        return self._backend.project(volume, phis_t)

    def backproj(self, projection, phis=None):
        phis_t = self._resolve_phis(phis)
        if torch.is_grad_enabled() and projection.requires_grad:
            return _BackprojFunction.apply(projection, phis_t, self._backend)
        return self._backend.backproj(projection, phis_t, True)

    def __getattr__(self, name):
        return getattr(self._backend, name)


def project(volume, phis, *geom_args):
    if torch.is_grad_enabled() and volume.requires_grad:
        return _StandaloneProjectFunction.apply(volume, phis, geom_args)
    return backend.project(volume, phis, *geom_args)


def backproj(projection, phis, *geom_args):
    if torch.is_grad_enabled() and projection.requires_grad:
        return _StandaloneBackprojFunction.apply(projection, phis, geom_args)
    return backend.backproj(projection, phis, *geom_args)


def fbp(*args, **kwargs):
    return backend.fbp(*args, **kwargs)


def filtering(*args, **kwargs):
    return backend.filtering(*args, **kwargs)

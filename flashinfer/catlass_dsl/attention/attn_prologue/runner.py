"""Submit the prepared attention prologue on the calling TorchNPU stream."""

from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version
from weakref import WeakValueDictionary

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


class _PreparedAttnLaunch(PreparedLaunch):
    def bind(self, arguments, tensors, *, block_num):
        return partial(
            self._launch, self._name, self._executor.function_handle, block_num, self._pack(arguments), tensors,
        )


@lru_cache(maxsize=128)
def _launcher(compiled):
    return _PreparedAttnLaunch(compiled)


def _submit(compiled, arguments, *, block_num):
    owners = tuple(argument._dlpack_source for argument in arguments)
    _launcher(compiled)(arguments, owners, block_num=block_num)


def _bind_launch(compiled, arguments, *, block_num):
    owners = tuple(argument._dlpack_source for argument in arguments)
    return _launcher(compiled).bind(arguments, owners, block_num=block_num)


@lru_cache(maxsize=1)
def _prepare_function():
    hint = "Attention prologue requires CATLASS Python 2.3.0."
    try:
        installed = version("ascend-catlass-dsl")
    except PackageNotFoundError:
        try:
            installed = version("ascend-catlass")
        except PackageNotFoundError as error:
            raise RuntimeError(hint) from error
    if installed != "2.3.0":
        raise RuntimeError(f"{hint} Found {installed}.")
    from .attn_prologue import prepare_attn_prologue

    return prepare_attn_prologue


class CatlassPythonAttnPrologueRunner:
    def __init__(self, _descriptor):
        self._prepared = WeakValueDictionary()

    @staticmethod
    def _key(stream, inputs, norm_eps):
        return stream.device, stream.stream_id, norm_eps, tuple(map(id, inputs))

    def prepare(
        self, x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6,
    ):
        """Prepare a caller-owned plan on the stream that will capture it."""
        if config.jit_disabled():
            raise RuntimeError("CATLASS Python requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")

        import torch
        import torch_npu

        if not isinstance(x, torch.Tensor) or x.device.type != "npu":
            raise ValueError("Attention prologue requires NPU inputs")
        inputs = (
            x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
            norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
        )
        with torch.npu.device(x.device):
            if torch_npu.npu.is_current_stream_capturing():
                raise RuntimeError("prepare attention prologue outside graph capture")
            plan = _prepare_function()(*inputs, norm_eps=norm_eps)
            # Keep Python tensor identities valid for as long as the caller owns the plan.
            plan._graph_inputs = inputs
            self._prepared[self._key(plan._stream, inputs, norm_eps)] = plan
        return plan

    def __call__(
        self, x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6,
    ):
        if config.jit_disabled():
            raise RuntimeError("CATLASS Python requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        import torch
        import torch_npu

        if not isinstance(x, torch.Tensor) or x.device.type != "npu":
            raise ValueError("Attention prologue requires NPU inputs")
        inputs = (
            x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
            norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
        )
        with torch.npu.device(x.device):
            if torch_npu.npu.is_current_stream_capturing():
                key = self._key(torch.npu.current_stream(x.device), inputs, norm_eps)
                plan = self._prepared.get(key)
                if plan is None:
                    raise RuntimeError("prepare attention prologue on the capture stream before capture")
                return plan.run()
            return _prepare_function()(*inputs, norm_eps=norm_eps).run()

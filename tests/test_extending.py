# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import re

import pytest

from numba_cuda_mlir.extending import make_attribute_wrapper
from numba_cuda_mlir.lowering.builtins import registry as cuda_impl_registry
from numba_cuda_mlir.models import mlir_data_manager
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.typing.builtin import registry as cuda_registry


class _SomeType(types.Type):
    def __init__(self):
        super().__init__(name="SomeType")


class _DummyModel:
    pass


def test_make_attribute_wrapper_error_uses_current_name():
    """The StructModel TypeError must name make_attribute_wrapper, not the
    stale vendored name make_struct_attribute_wrapper."""
    captured_template = None
    orig_register_attr = cuda_registry.register_attr
    orig_lower_getattr = cuda_impl_registry.lower_getattr

    def capture_register_attr(cls):
        nonlocal captured_template
        captured_template = cls
        return cls

    def noop_lower_getattr(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

    cuda_registry.register_attr = capture_register_attr
    cuda_impl_registry.lower_getattr = noop_lower_getattr
    try:
        make_attribute_wrapper(_SomeType, "field", "pyfield")
    finally:
        cuda_registry.register_attr = orig_register_attr
        cuda_impl_registry.lower_getattr = orig_lower_getattr

    assert captured_template is not None

    expected = re.escape(make_attribute_wrapper.__name__) + r"\(\) needs a type with a StructModel"
    orig_lookup = mlir_data_manager.lookup
    try:
        mlir_data_manager.lookup = lambda typ: _DummyModel()
        with pytest.raises(TypeError, match=expected):
            captured_template().generic_resolve(_SomeType(), "pyfield")
    finally:
        mlir_data_manager.lookup = orig_lookup

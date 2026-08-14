'''Regression test for make_attribute_wrapper registry refresh.'''

from numba_cuda_mlir import extending as ext
from numba_cuda_mlir.numba_cuda import types


class _WrappedType(types.Type):
    name = 'wrappedtype_for_test'

    def __init__(self):
        super().__init__(name='wrappedtype_for_test')


def test_make_attribute_wrapper_refreshes_registries():
    calls = []

    def fake_refresh(*, typing=True, target=True, include_uninitialized_cuda=True):
        calls.append((typing, target, include_uninitialized_cuda))

    original = ext.refresh_registries
    ext.refresh_registries = fake_refresh
    try:
        ext.make_attribute_wrapper(_WrappedType, 'field', 'attr')
    finally:
        ext.refresh_registries = original

    assert calls == [(True, True, False)]

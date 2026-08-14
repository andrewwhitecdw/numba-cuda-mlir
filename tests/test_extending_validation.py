"""Tests for extending decorator validation."""

import unittest

from numba_cuda_mlir.extending import overload_attribute, overload_method
from numba_cuda_mlir.lowering_registry import LoweringRegistry
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.typing.templates import Registry


class TestOverloadAttrValidation(unittest.TestCase):
    def test_overload_attribute_requires_string_attr(self):
        with self.assertRaisesRegex(
            TypeError,
            "numba_cuda_mlir.extending.overload_attribute requires attr to be a string, got int",
        ):
            overload_attribute(
                types.int64,
                123,
                typing_registry=Registry(),
                lowering_registry=LoweringRegistry(),
            )(lambda self: self)

    def test_overload_method_requires_string_attr(self):
        with self.assertRaisesRegex(
            TypeError,
            "numba_cuda_mlir.extending.overload_method requires attr to be a string, got tuple",
        ):
            overload_method(
                types.int64,
                (1, 2),
                typing_registry=Registry(),
            )(lambda self: self)


if __name__ == "__main__":
    unittest.main()

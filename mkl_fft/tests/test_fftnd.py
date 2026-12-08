# Copyright (c) 2017, Intel Corporation
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#     * Neither the name of Intel Corporation nor the names of its contributors
#       may be used to endorse or promote products derived from this software
#       without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import pytest
from numpy import random as rnd
from numpy.testing import TestCase, assert_allclose

import mkl_fft

from .helper import requires_numpy_2

reps_64 = (2**11) * np.finfo(np.float64).eps
reps_32 = (2**11) * np.finfo(np.float32).eps
atol_64 = (2**9) * np.finfo(np.float64).eps
atol_32 = (2**9) * np.finfo(np.float32).eps


def _get_rtol_atol(x):
    dt = x.dtype
    if dt == np.float64 or dt == np.complex128:
        return reps_64, atol_64
    elif dt == np.float32 or dt == np.complex64:
        return reps_32, atol_32
    else:
        assert (
            dt == np.float64
            or dt == np.complex128
            or dt == np.float32
            or dt == np.complex64
        ), f"Unexpected dtype {dt}"
        return reps_64, atol_64


class Test_mklfft_matrix(TestCase):
    def setUp(self):
        rnd.seed(123456)
        self.md = rnd.randn(256, 256)
        self.mf = self.md.astype(np.float32)
        self.mz = rnd.randn(256, 256 * 2).view(np.complex128)
        self.mc = self.mz.astype(np.complex64)

    def test_matrix1(self):
        """fftn equals repeated fft"""
        for ar in [self.md, self.mz, self.mf, self.mc]:
            r_tol, a_tol = _get_rtol_atol(ar)
            d = ar.copy()
            t1 = mkl_fft.fftn(d)
            t2 = mkl_fft.fft(mkl_fft.fft(d, axis=0), axis=1)
            t3 = mkl_fft.fft(mkl_fft.fft(d, axis=1), axis=0)
            assert_allclose(
                t1,
                t2,
                rtol=r_tol,
                atol=a_tol,
                err_msg=f"failed test for dtype {d.dtype}, max abs diff: {np.max(np.abs(t1 - t2))}",
            )
            assert_allclose(
                t1,
                t3,
                rtol=r_tol,
                atol=a_tol,
                err_msg=f"failed test for dtype {d.dtype}, max abs diff: {np.max(np.abs(t1 - t3))}",
            )

    def test_matrix2(self):
        """ifftn(fftn(x)) is x"""
        for ar in [self.md, self.mz, self.mf, self.mc]:
            d = ar.copy()
            r_tol, a_tol = _get_rtol_atol(d)
            t = mkl_fft.ifftn(mkl_fft.fftn(d))
            assert_allclose(
                d,
                t,
                rtol=r_tol,
                atol=a_tol,
                err_msg=f"failed test for dtype {d.dtype}, max abs diff: {np.max(np.abs(d - t))}",
            )

    def test_matrix3(self):
        """fftn(ifftn(x)) is x"""
        for ar in [self.md, self.mz, self.mf, self.mc]:
            d = ar.copy()
            r_tol, a_tol = _get_rtol_atol(d)
            t = mkl_fft.fftn(mkl_fft.ifftn(d))
            assert_allclose(
                d,
                t,
                rtol=r_tol,
                atol=a_tol,
                err_msg=f"failed test for dtype {d.dtype}, max abs diff: {np.max(np.abs(d - t))}",
            )

    def test_matrix4(self):
        """fftn of strided array is same as fftn of a contiguous copy"""
        for ar in [self.md, self.mz, self.mf, self.mc]:
            r_tol, a_tol = _get_rtol_atol(ar)
            d_strided = ar[::2, ::2]
            d_contig = d_strided.copy()
            t_strided = mkl_fft.fftn(d_strided)
            t_contig = mkl_fft.fftn(d_contig)
            assert_allclose(t_strided, t_contig, rtol=r_tol, atol=a_tol)

    def test_matrix5(self):
        """fftn of strided array is same as fftn of a contiguous copy"""
        np.random.seed(1234)
        x = np.random.randn(6, 11, 12, 13)
        y = x[::-2, :, :, ::3]
        r_tol, a_tol = _get_rtol_atol(y)
        f = mkl_fft.fftn(y, axes=(1, 2))
        for i0 in range(y.shape[0]):
            for i3 in range(y.shape[3]):
                assert_allclose(
                    f[i0, :, :, i3],
                    mkl_fft.fftn(y[i0, :, :, i3]),
                    rtol=r_tol,
                    atol=a_tol,
                )

    def test_matrix6(self):
        """fftn with tuple, list and ndarray axes and s"""
        for ar in [self.md, self.mz, self.mf, self.mc]:
            d = ar.copy()
            for norm in [None, "forward", "backward", "ortho"]:
                for container in [tuple, list, np.array]:
                    axes = container(range(d.ndim))
                    s = container(d.shape)
                    kwargs = dict(s=s, axes=axes, norm=norm)
                    r_tol, a_tol = _get_rtol_atol(d)
                    t = mkl_fft.fftn(mkl_fft.ifftn(d, **kwargs), **kwargs)
                    assert_allclose(
                        d,
                        t,
                        rtol=r_tol,
                        atol=a_tol,
                        err_msg=f"failed test for dtype {d.dtype}, max abs diff: {np.max(np.abs(d - t))}",
                    )


class Test_Regressions(TestCase):

    def setUp(self):
        rnd.seed(123456)
        self.ad = rnd.randn(32, 17, 23)
        self.af = self.ad.astype(np.float32)
        self.az = rnd.randn(32, 17, 23 * 2).view(np.complex128)
        self.ac = self.az.astype(np.complex64)

    def test_cf_contig(self):
        """fft of F-contiguous array is the same as of C-contiguous with same data"""
        for ar in [self.ad, self.af, self.az, self.ac]:
            r_tol, a_tol = _get_rtol_atol(ar)
            d_ccont = ar.copy()
            d_fcont = np.asfortranarray(d_ccont)
            for a in range(ar.ndim):
                f1 = mkl_fft.fft(d_ccont, axis=a)
                f2 = mkl_fft.fft(d_fcont, axis=a)
                assert_allclose(f1, f2, rtol=r_tol, atol=a_tol)

    def test_rfftn(self):
        axes = [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ]
        for x in [self.ad, self.af]:
            for a in axes:
                r_tol, a_tol = _get_rtol_atol(x)
                rfft_tr = mkl_fft.rfftn(np.transpose(x, a))
                tr_rfft = np.transpose(mkl_fft.rfftn(x, axes=a), a)
                assert_allclose(rfft_tr, tr_rfft, rtol=r_tol, atol=a_tol)

    def test_gh64(self):
        a = np.arange(12).reshape((3, 4))
        x = a.astype(np.cdouble)
        r1 = mkl_fft.fftn(a, s=None, axes=(-2, -1))
        r2 = mkl_fft.fftn(x)
        r_tol, a_tol = _get_rtol_atol(x)
        assert_allclose(r1, r2, rtol=r_tol, atol=a_tol)


def test_gh109():
    b_int = np.array([[5, 7, 6, 5], [4, 6, 4, 8], [9, 3, 7, 5]], dtype=np.int64)
    b = np.asarray(b_int, dtype=np.float32)

    r1 = mkl_fft.fftn(b, s=None, axes=(0,), norm="ortho")
    r2 = mkl_fft.fftn(b_int, s=None, axes=(0,), norm="ortho")

    rtol, atol = _get_rtol_atol(b)
    assert_allclose(r1, r2, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [complex, float])
@pytest.mark.parametrize("s", [(15, 24, 10), [35, 25, 15], [25, 15, 5]])
@pytest.mark.parametrize("axes", [(0, 1, 2), (-1, -2, -3), [1, 0, 2]])
@pytest.mark.parametrize("func", ["fftn", "ifftn", "rfftn", "irfftn"])
def test_s_axes(dtype, s, axes, func):
    shape = (30, 20, 10)
    if dtype is complex and func != "rfftn":
        x = np.random.random(shape) + 1j * np.random.random(shape)
    else:
        x = np.random.random(shape)

    r1 = getattr(np.fft, func)(x, s=s, axes=axes)
    r2 = getattr(mkl_fft, func)(x, s=s, axes=axes)

    rtol, atol = _get_rtol_atol(x)
    assert_allclose(r1, r2, rtol=rtol, atol=atol)


@requires_numpy_2
@pytest.mark.parametrize("dtype", [complex, float])
@pytest.mark.parametrize("s", [(15, 24, 10), [35, 25, 15], [25, 15, 5]])
@pytest.mark.parametrize("axes", [(0, 1, 2), (-1, -2, -3), [1, 0, 2]])
@pytest.mark.parametrize("func", ["fftn", "ifftn", "rfftn", "irfftn"])
def test_s_axes_out(dtype, s, axes, func):
    shape = (30, 20, 10)
    if dtype is complex and func != "rfftn":
        x = np.random.random(shape) + 1j * np.random.random(shape)
    else:
        x = np.random.random(shape)

    r1 = getattr(np.fft, func)(x, s=s, axes=axes)
    out = np.empty_like(r1)
    r2 = getattr(mkl_fft, func)(x, s=s, axes=axes, out=out)
    assert r2 is out

    rtol, atol = _get_rtol_atol(x)
    assert_allclose(r1, r2, rtol=rtol, atol=atol)


@requires_numpy_2
@pytest.mark.parametrize("dtype", [complex, float])
@pytest.mark.parametrize("axes", [(1, 2, 3), (-1, -2, -3), [2, 1, 3]])
@pytest.mark.parametrize("func", ["fftn", "ifftn"])
def test_s_none_vs_s_full(dtype, axes, func):
    shape = (2, 30, 20, 10)
    if dtype is complex:
        x = np.random.random(shape) + 1j * np.random.random(shape)
    else:
        x = np.random.random(shape)

    implied_s = [shape[ax] for ax in axes]

    r1 = getattr(np.fft, func)(x, axes=axes)
    r2 = getattr(mkl_fft, func)(x, axes=axes)
    r3 = getattr(mkl_fft, func)(x, s=implied_s, axes=axes)

    rtol, atol = _get_rtol_atol(x)
    assert_allclose(r1, r2, rtol=rtol, atol=atol)
    assert_allclose(r1, r3, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [complex, float])
@pytest.mark.parametrize("axes", [(2, 0, 2, 0), (0, 1, 1), (2, 0, 1, 3, 2, 1)])
@pytest.mark.parametrize("func", ["rfftn", "irfftn"])
def test_repeated_axes(dtype, axes, func):
    shape = (2, 3, 4, 5)
    if dtype is complex and func != "rfftn":
        x = np.random.random(shape) + 1j * np.random.random(shape)
    else:
        x = np.random.random(shape)

    r1 = getattr(np.fft, func)(x, axes=axes)
    r2 = getattr(mkl_fft, func)(x, axes=axes)

    rtol, atol = _get_rtol_atol(x)
    assert_allclose(r1, r2, rtol=rtol, atol=atol)


@requires_numpy_2
@pytest.mark.parametrize("axes", [None, (0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("func", ["fftn", "ifftn"])
def test_out_strided(axes, func):
    shape = (20, 30, 40)
    x = rnd.random(shape) + 1j * rnd.random(shape)
    base = np.full(shape, -1 - 1j)

    x = x[::2, ::3, ::4]
    out = base[::2, ::3, ::4]
    result = getattr(mkl_fft, func)(x, axes=axes, out=out)
    expected = getattr(np.fft, func)(x, axes=axes)

    assert result is out
    assert_allclose(result, expected, strict=True)
    # nothing outside of out was written to
    out[...] = -1 - 1j
    assert np.all(base == -1 - 1j)


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("axes", [None, (0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("func", ["fftn", "ifftn"])
def test_out_int_input(func, axes, strided):
    # integer input is cast to complex128 before being transformed into out
    shape = (20, 30, 40)
    x = rnd.randint(-50, 50, size=shape)
    base = np.full(shape, -1 - 1j)
    out = base
    if strided:
        x = x[::2, ::3, ::4]
        out = base[::2, ::3, ::4]
    result = getattr(mkl_fft, func)(x, axes=axes, out=out)
    expected = getattr(np.fft, func)(x.astype(np.float64), axes=axes)

    assert result is out
    assert_allclose(result, expected, rtol=reps_64, atol=1e-9)
    # nothing outside of out was written to
    out[...] = -1 - 1j
    assert np.all(base == -1 - 1j)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("shape", [(3, 4), (5,), (2, 3, 4), (10, 20)])
@pytest.mark.parametrize("norm", [None, "ortho", "forward", "backward"])
@pytest.mark.parametrize("func", ["fftn", "ifftn", "fft2", "ifft2"])
def test_empty_axes(dtype, shape, norm, func):
    if np.issubdtype(dtype, np.complexfloating):
        x = rnd.random(shape).astype(dtype) + 1j * rnd.random(shape).astype(
            dtype
        )
    else:
        x = rnd.random(shape).astype(dtype)

    # Test fftn with axes=()
    result = getattr(mkl_fft, func)(x, axes=(), norm=norm)
    expected = getattr(np.fft, func)(x, axes=(), norm=norm)

    rtol, atol = _get_rtol_atol(result)
    assert_allclose(result, expected, rtol=rtol, atol=atol, strict=True)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("func", ["fftn", "ifftn", "fft2", "ifft2"])
def test_empty_axes_with_out(dtype, func):
    if np.issubdtype(dtype, np.complexfloating):
        x = rnd.random((3, 4)).astype(dtype) + 1j * rnd.random((3, 4)).astype(
            dtype
        )
    else:
        x = rnd.random((3, 4)).astype(dtype)

    # NumPy ignores out parameter when axes=() and returns input
    out = np.empty_like(x, dtype=dtype)
    result = getattr(mkl_fft, func)(x, axes=(), out=out)
    expected = getattr(np.fft, func)(x, axes=(), out=out)

    # Result should be the input array (out parameter ignored)
    assert result is x, f"{func} with axes=() should return input (ignore out)"
    assert expected is x, "NumPy should also return input"
    assert result is expected


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("func", ["fftn", "ifftn", "fft2", "ifft2"])
def test_empty_axes_returns_same_object(dtype, func):
    if np.issubdtype(dtype, np.complexfloating):
        x = rnd.random((3, 4)).astype(dtype) + 1j * rnd.random((3, 4)).astype(
            dtype
        )
    else:
        x = rnd.random((3, 4)).astype(dtype)

    # Without out parameter, should return the same object
    result = getattr(mkl_fft, func)(x, axes=())

    # Verify it's the exact same object (identity check)
    assert (
        result is x
    ), f"{func} with axes=() should return the same object, not a copy"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("norm", [None, "backward", "forward", "ortho"])
@pytest.mark.parametrize("func", ["rfftn", "rfft2"])
def test_empty_axes_r2c_returns_same_object(dtype, norm, func):
    # As for c2c above, and as NumPy does since 2.6.0rc1 (numpy-gh-32973):
    # the input itself is returned, and out is left untouched
    x = rnd.random((3, 4)).astype(dtype)
    out = np.zeros((3, 3), dtype=np.result_type(dtype, np.complex64))

    assert getattr(mkl_fft, func)(x, axes=(), norm=norm) is x
    assert getattr(mkl_fft, func)(x, axes=(), norm=norm, out=out) is x
    assert not out.any()


@pytest.mark.parametrize("sl", [np.s_[::2, ::3, ::4], np.s_[::-2, ::-3, ::-4]])
@pytest.mark.parametrize("axes", [None, (0, 1), (1, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("func", ["fftn", "ifftn"])
def test_out_strided_real_input(func, dtype, axes, sl):
    # ifftn of real input conjugates the result in place in out,
    # which must honor the strides of out
    shape = (20, 30, 40)
    x = rnd.random(shape).astype(dtype)[sl]
    base = np.full(shape, -1 - 1j, dtype=np.result_type(dtype, np.complex64))
    out = base[sl]
    result = getattr(mkl_fft, func)(x, axes=axes, out=out)
    expected = getattr(np.fft, func)(x.astype(np.float64), axes=axes)

    assert result is out
    rtol, atol = _get_rtol_atol(result)
    assert_allclose(result, expected, rtol=rtol, atol=atol)
    # nothing outside of out was written to
    out[...] = -1 - 1j
    assert np.all(base == -1 - 1j)


@pytest.mark.parametrize("dt", ["i8", "f8"])
@pytest.mark.parametrize("func", ["rfftn", "rfft2"])
def test_rfftn_out_fortran(func, dt):
    x = np.asfortranarray(rnd.randint(-50, 50, size=(6, 7, 8)).astype(dt))
    expected = getattr(np.fft, func)(x.astype(np.float64))
    out = np.full(expected.shape, -1 - 1j, order="F")
    result = getattr(mkl_fft, func)(x, out=out)

    assert result is out
    assert_allclose(result, expected, atol=1e-9)

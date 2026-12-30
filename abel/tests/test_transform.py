from contextlib import redirect_stdout
import io
import os
import tempfile
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises

import abel
from abel.tools.analytical import SampleImage
from abel.transform import (
    Transform,
    basis_dir_cleanup,
    get_basis_dir,
    set_basis_dir,
)


def _with_no_disk_basis(func):
    """Run func with disk basis caching disabled, then restore basis_dir."""
    prev = get_basis_dir(make=False)
    try:
        set_basis_dir(None)
        return func()
    finally:
        set_basis_dir(prev, make=False)


def test_transform_methods():
    """Test all Transform methods for inverse and forward directions."""
    ref = SampleImage(n=51, name='Gaussian', sigma=10)
    all_methods = [
        'basex', 'daun', 'direct', 'hansenlaw', 'linbasex',
        'nestorolsen', 'onion_bordas', 'onion_peeling',
        'rbasex', 'three_point', 'two_point',
    ]
    inverse_only = {'linbasex', 'onion_bordas'}

    def run():
        for method in all_methods:
            inv = Transform(ref.abel, direction='inverse', method=method)
            assert inv.method == method
            assert inv.direction == 'inverse'
            assert inv.transform.shape == ref.func.shape
            if method == 'linbasex':
                # linbasex has a known origin singularity at r = 0
                mask = np.ones_like(ref.func, dtype=bool)
                c = ref.func.shape[0] // 2
                mask[c, c] = False
                assert_allclose(inv.transform[mask], ref.func[mask], atol=0.1,
                                err_msg=f'inverse {method}')
            else:
                assert_allclose(inv.transform, ref.func, atol=0.1,
                                err_msg=f'inverse {method}')

            if method in inverse_only:
                assert_raises(ValueError, Transform, ref.func,
                              direction='forward', method=method)
            else:
                fwd = Transform(ref.func, direction='forward', method=method)
                assert fwd.method == method
                assert fwd.direction == 'forward'
                assert fwd.transform.shape == ref.abel.shape
                assert_allclose(fwd.transform, ref.abel,
                                atol=0.1 * np.max(ref.abel),
                                err_msg=f'forward {method}')

    _with_no_disk_basis(run)


def test_transform_attributes_and_dtype():
    """Test method-specific attributes and recast_as_float64 handling."""
    ref = SampleImage(n=21, name='Gaussian', sigma=5)

    def run():
        im_f32 = ref.abel.astype(np.float32)
        t_cast = Transform(im_f32, method='three_point',
                           recast_as_float64=True)
        assert t_cast.IM.dtype == np.float64

        t_nocast = Transform(im_f32, method='three_point',
                             recast_as_float64=False)
        assert t_nocast.IM.dtype == np.float32

        t_lb = Transform(ref.abel, method='linbasex')
        assert t_lb.radial.ndim == 1
        assert t_lb.Beta.shape[1] == len(t_lb.radial)
        assert t_lb.projection.shape[1] == ref.abel.shape[1]

        t_rb = Transform(ref.abel, method='rbasex')
        assert hasattr(t_rb, 'distr')
        rb_direct, _ = abel.rbasex.rbasex_transform(ref.abel)
        assert_allclose(t_rb.transform, rb_direct)

    _with_no_disk_basis(run)


def test_transform_validation():
    """Test input validation errors in Transform."""
    im = np.ones((11, 11))

    # 1D or too-few-rows arrays
    assert_raises(ValueError, Transform, np.ones(11))
    assert_raises(ValueError, Transform, np.ones((2, 11)))

    # No quadrants selected
    assert_raises(ValueError, Transform, im,
                  use_quadrants=(False, False, False, False))

    # Invalid method or direction
    assert_raises(ValueError, Transform, im, method='invalid_method')
    assert_raises(ValueError, Transform, im, direction='sideways')

    # Conflicting rbasex origin / weights with Transform centering
    assert_raises(ValueError, Transform, im, method='rbasex',
                  origin='image_center',
                  transform_options={'origin': (5, 5)})
    assert_raises(ValueError, Transform, im, method='rbasex',
                  origin=(5, 5),
                  transform_options={'weights': np.ones_like(im)})


def test_transform_centering():
    """Test explicit and automatic centering with center_options."""
    n = 51
    sigma = 8.0
    row0, col0 = 28.0, 22.0
    y, x = np.mgrid[:n, :n]
    r2 = (y - row0)**2 + (x - col0)**2
    shifted_abel = np.sqrt(np.pi) * sigma * np.exp(-r2 / sigma**2)

    ref = SampleImage(n=n, name='Gaussian', sigma=sigma)

    def run():
        # Explicit tuple origin
        t_tuple = Transform(shifted_abel, method='three_point',
                            origin=(row0, col0))
        assert t_tuple.transform.shape == (n, n)
        assert_allclose(t_tuple.transform[5:-5, 5:-5],
                        ref.func[5:-5, 5:-5], atol=0.05)

        # Automatic COM centering on an even-width image with odd_size=True
        even_abel = shifted_abel[:-1, :-1]
        t_com = Transform(even_abel, method='three_point', origin='com',
                          center_options={'odd_size': True})
        assert t_com.IM.shape[1] % 2 == 1
        assert t_com.transform.shape == t_com.IM.shape
        cy, cx = np.unravel_index(np.argmax(t_com.transform),
                                  t_com.transform.shape)
        assert abs(cy - t_com.IM.shape[0] // 2) <= 1
        assert abs(cx - t_com.IM.shape[1] // 2) <= 1

    _with_no_disk_basis(run)


def test_transform_symmetry_and_quadrants():
    """Test symmetry_axis, use_quadrants, and symmetrize_method options."""
    ref = SampleImage(n=31, name='Gaussian', sigma=6)
    base = ref.abel
    r_c = base.shape[0] // 2
    c_c = base.shape[1] // 2

    # Build asymmetric image with known positive scales per quadrant:
    # Q0 (top-right)=1, Q1 (top-left)=2, Q2 (bottom-left)=3, Q3 (bot-right)=4
    asym = base.copy()
    asym[:r_c, c_c:] *= 1.0
    asym[:r_c, :c_c] *= 2.0
    asym[r_c:, :c_c] *= 3.0
    asym[r_c:, c_c:] *= 4.0

    def run():
        t_none = Transform(asym, method='three_point', symmetry_axis=None)
        t_empty_list = Transform(asym, method='three_point', symmetry_axis=[])
        t_empty_tuple = Transform(asym, method='three_point', symmetry_axis=())
        assert_allclose(t_empty_list.transform, t_none.transform)
        assert_allclose(t_empty_tuple.transform, t_none.transform)

        # Vertical symmetry (left-right mirror)
        t_v = Transform(asym, method='three_point', symmetry_axis=0)
        assert_allclose(t_v.transform, np.fliplr(t_v.transform))
        t_v_tuple = Transform(asym, method='three_point', symmetry_axis=(0,))
        assert_allclose(t_v_tuple.transform, t_v.transform)

        # Horizontal symmetry (top-bottom mirror)
        t_h = Transform(asym, method='three_point', symmetry_axis=1)
        assert_allclose(t_h.transform, np.flipud(t_h.transform))
        t_h_tuple = Transform(asym, method='three_point', symmetry_axis=(1,))
        assert_allclose(t_h_tuple.transform, t_h.transform)

        # Both axes: (0, 1), [0, 1], and (1, 0) must agree for any quadrant
        # subset (including 1-quadrant and 3-quadrant selections).
        for quads in [(True, False, False, False),
                      (True, True, False, True)]:
            t_ref = Transform(asym, method='three_point',
                              symmetry_axis=(0, 1), use_quadrants=quads)
            assert np.all(np.isfinite(t_ref.transform))
            assert_allclose(t_ref.transform, np.fliplr(t_ref.transform))
            assert_allclose(t_ref.transform, np.flipud(t_ref.transform))
            for sym in ([0, 1], (1, 0), [1, 0]):
                t_alt = Transform(asym, method='three_point',
                                  symmetry_axis=sym, use_quadrants=quads)
                assert_allclose(t_alt.transform, t_ref.transform,
                                err_msg=f'sym={sym!r}, quads={quads!r}')

        # Verify equal 3-quadrant weighting for list symmetry_axis=[0, 1]
        # matches transforming the averaged quadrant directly.
        q_img = abel.tools.symmetry.put_image_quadrants(
            (1.0 * base[:r_c + 1, c_c:],
             2.0 * np.fliplr(base[:r_c + 1, :c_c + 1]),
             3.0 * np.fliplr(np.flipud(base[r_c:, :c_c + 1])),
             4.0 * np.flipud(base[r_c:, c_c:])),
            original_image_shape=base.shape)
        t_lin = Transform(q_img, method='three_point', symmetry_axis=[0, 1],
                          use_quadrants=(True, True, False, True)).transform
        q_avg = abel.tools.symmetry.get_image_quadrants(
            q_img, symmetry_axis=(0, 1),
            use_quadrants=(True, True, False, True))[0]
        aq = abel.dasch.three_point_transform(q_avg, direction='inverse',
                                              basis_dir=None)
        expected = abel.tools.symmetry.put_image_quadrants(
            (aq, aq, aq, aq), original_image_shape=base.shape,
            symmetry_axis=(0, 1))
        assert_allclose(t_lin, expected)

        # Fourier symmetrization and warning for < 4 quadrants
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            t_f = Transform(asym, method='three_point', symmetry_axis=0,
                            symmetrize_method='fourier',
                            use_quadrants=(True, True, False, True))
        assert t_f.transform.shape == asym.shape
        assert any('Fourier' in str(w.message) for w in caught)

        # Invalid symmetrize_method
        assert_raises(ValueError, Transform, asym, method='three_point',
                      symmetrize_method='invalid')

    _with_no_disk_basis(run)


def test_transform_angular_integration():
    """Test angular_integration and dr forwarding in Transform."""
    ref = SampleImage(n=31, name='Gaussian', sigma=6)

    def run():
        t1 = Transform(ref.abel, method='three_point',
                       angular_integration=True)
        r_ref, s_ref = abel.tools.vmi.angular_integration_3D(t1.transform)
        assert_allclose(t1.angular_integration[0], r_ref)
        assert_allclose(t1.angular_integration[1], s_ref)

        # dr from transform_options is forwarded to angular_integration_3D
        t2 = Transform(ref.abel, method='three_point',
                       transform_options={'dr': 0.5},
                       angular_integration=True)
        r_dr, s_dr = abel.tools.vmi.angular_integration_3D(t2.transform,
                                                           dr=0.5)
        assert_allclose(t2.angular_integration[0], r_dr)
        assert_allclose(t2.angular_integration[1], s_dr)

        # Explicit angular_integration_options['dr'] overrides transform dr
        t3 = Transform(ref.abel, method='three_point',
                       transform_options={'dr': 0.5},
                       angular_integration=True,
                       angular_integration_options={'dr': 0.25})
        r_ov, s_ov = abel.tools.vmi.angular_integration_3D(t3.transform,
                                                           dr=0.25)
        assert_allclose(t3.angular_integration[0], r_ov)
        assert_allclose(t3.angular_integration[1], s_ov)

    _with_no_disk_basis(run)


def test_transform_verbose():
    """Test verbose flag outputs header and timing once per transform."""
    ref = SampleImage(n=15, name='Gaussian', sigma=3)

    def run():
        buf = io.StringIO()
        with redirect_stdout(buf):
            Transform(ref.abel, method='three_point', verbose=False)
        assert buf.getvalue() == ''

        for method in ('three_point', 'rbasex', 'linbasex'):
            buf = io.StringIO()
            with redirect_stdout(buf):
                Transform(ref.abel, method=method, verbose=True)
            out = buf.getvalue()
            assert out.count('Calculating inverse Abel transform') == 1, (
                f'method={method}: {out!r}'
            )
            assert out.count('seconds') == 1, f'method={method}: {out!r}'

    _with_no_disk_basis(run)


def test_basis_dir():
    """
    Test basic functionality of basis_dir tools.
    """
    # check that default directory is not '' or None and can be created
    basis_dir = get_basis_dir(make=True)
    assert basis_dir, f'basis_dir = {basis_dir!r}'

    # check saving to default directory
    path = os.path.join(basis_dir, 'test.npy')
    saved = np.random.randn(10, 10)
    np.save(path, saved)
    try:
        # check that default directory can be set to None
        set_basis_dir(None)
        tmp = get_basis_dir()
        assert tmp is None, f'basis_dir = {tmp!r} after set_basis_dir(None)'

        # check that default directory can be reset to system default
        set_basis_dir('', make=False)
        tmp = get_basis_dir()
        assert tmp == basis_dir, f'basis_dir = {tmp!r} after set_basis_dir("")'

        # check loading from default directory
        loaded = np.load(path)
        assert_array_equal(loaded, saved, err_msg='Loaded != saved')
    finally:
        # remove temporary file
        if os.path.exists(path):
            os.remove(path)


def test_basis_dir_deferred_make():
    """Test get_basis_dir(make=True) creates a dir set with make=False."""
    prev = get_basis_dir(make=False)
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, 'missing_parent', 'basis_cache')
            set_basis_dir(nested, make=False)
            assert get_basis_dir(make=False) == nested
            assert not os.path.exists(nested)

            assert get_basis_dir(make=True) == nested
            assert os.path.isdir(nested)

            # None remains a safe no-op even with make=True
            set_basis_dir(None)
            assert get_basis_dir(make=True) is None
    finally:
        set_basis_dir(prev, make=False)


def test_basis_dir_cleanup():
    """Test basis_dir_cleanup for single, list, all, and warning cases."""
    im = SampleImage(n=15, name='Gaussian', sigma=3).abel

    # Clear in-memory caches so each method writes its basis set to tmpdir
    for mod in (abel.basex, abel.daun, abel.nestorolsen, abel.dasch):
        mod.cache_cleanup()

    with tempfile.TemporaryDirectory() as tmpdir:
        for method in ('basex', 'daun', 'nestorolsen', 'three_point'):
            Transform(im, method=method,
                      transform_options={'basis_dir': tmpdir})

        initial_files = sorted(os.listdir(tmpdir))
        assert len(initial_files) >= 4

        # None basis_dir or None method does nothing
        basis_dir_cleanup(None, method='all')
        basis_dir_cleanup(tmpdir, method=None)
        assert sorted(os.listdir(tmpdir)) == initial_files

        # Single method cleanup
        basis_dir_cleanup(tmpdir, method='three_point')
        remaining = os.listdir(tmpdir)
        assert not any('three_point' in f for f in remaining)
        assert len(remaining) < len(initial_files)

        # List of methods cleanup
        basis_dir_cleanup(tmpdir, method=['basex', 'daun'])
        remaining = os.listdir(tmpdir)
        assert not any('basex' in f or 'daun' in f for f in remaining)
        assert len(remaining) >= 1  # nestorolsen still present

        # Cleanup all remaining methods
        basis_dir_cleanup(tmpdir, method='all')
        assert os.listdir(tmpdir) == []

        # Warnings for non-basis method and unknown method
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            basis_dir_cleanup(tmpdir, method='direct')
            basis_dir_cleanup(tmpdir, method='nonexistent_method')
        messages = [str(w.message) for w in caught]
        assert any('does not save basis sets' in m for m in messages)
        assert any('Unknown method' in m for m in messages)


if __name__ == "__main__":
    test_transform_methods()
    test_transform_attributes_and_dtype()
    test_transform_validation()
    test_transform_centering()
    test_transform_symmetry_and_quadrants()
    test_transform_angular_integration()
    test_transform_verbose()
    test_basis_dir()
    test_basis_dir_deferred_make()
    test_basis_dir_cleanup()

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_raises

import abel


def test_symmetry_get_put_quadrants(image_shape=(5, 5), verbose=False):

    n, m = image_shape
    z = np.ones((n, m)) * (-1)     # odd-image axes tagged with '-1'
    c2 = m // 2
    r2 = n // 2
    # tag each quadrant with its number
    z[:r2, -c2:] = 0
    z[:r2, :c2] = 1
    z[-r2:, :c2] = 2
    z[-r2:, -c2:] = 3

    if verbose:
        print("test image of shape ", z.shape)
        if n % 2 or m % 2:
            print(" odd-size axes tagged with '-1'")
        print(z)

    q = abel.tools.symmetry.get_image_quadrants(z, reorient=True)

    if verbose:
        for i, qi in enumerate(q):
            print(f'\nreoriented quadrant Q{i}')
            print(qi)

    r = abel.tools.symmetry.put_image_quadrants(
        q, original_image_shape=z.shape)

    if verbose:
        print("\nreassembled image, shape = ", r.shape)
        print(r)

    assert not (z - r).any()


def test_symmetry_roundtrip_shapes():
    """Verify get/put quadrant round-trip for odd and even dimensions."""
    rng = np.random.default_rng(0)
    for shape in ((5, 5), (6, 6), (5, 6), (6, 5)):
        im = rng.uniform(0, 1, shape)
        quads = abel.tools.symmetry.get_image_quadrants(im, reorient=True)
        out = abel.tools.symmetry.put_image_quadrants(
            quads, original_image_shape=shape)
        assert_allclose(out, im, err_msg=f'shape={shape}')


def test_symmetry_quadrant_averaging():
    """Verify quadrant averaging across symmetry_axis and use_quadrants."""
    # Even 4x4 image so all 4 quadrants are disjoint 2x2 blocks
    im = np.empty((4, 4), dtype=float)
    q_vals = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),       # Q0 (top-right)
        np.array([[5.0, 6.0], [7.0, 8.0]]),       # Q1 (top-left, reoriented)
        np.array([[9.0, 10.0], [11.0, 12.0]]),    # Q2 (bot-left, reoriented)
        np.array([[13.0, 14.0], [15.0, 16.0]]),   # Q3 (bot-right, reoriented)
    ]
    im[:2, 2:] = q_vals[0]
    im[:2, :2] = np.fliplr(q_vals[1])
    im[2:, :2] = np.fliplr(np.flipud(q_vals[2]))
    im[2:, 2:] = np.flipud(q_vals[3])

    get_q = abel.tools.symmetry.get_image_quadrants

    # No symmetry: None, [], (), (None,)
    for sym in (None, [], (), (None,)):
        res = get_q(im, symmetry_axis=sym)
        for i in range(4):
            assert_allclose(res[i], q_vals[i], err_msg=f'sym={sym!r}, Q{i}')

    # Vertical symmetry (axis 0): int, list, tuple
    for sym in (0, [0], (0,)):
        q0, q1, q2, q3 = get_q(im, symmetry_axis=sym,
                               use_quadrants=(True, True, False, True))
        assert_allclose(q0, 0.5 * (q_vals[0] + q_vals[1]))
        assert_allclose(q1, q0)
        assert_allclose(q2, q_vals[3])
        assert_allclose(q3, q_vals[3])

    # Horizontal symmetry (axis 1): int, list, tuple
    for sym in (1, [1], (1,)):
        q0, q1, q2, q3 = get_q(im, symmetry_axis=sym,
                               use_quadrants=(True, False, True, True))
        assert_allclose(q0, 0.5 * (q_vals[0] + q_vals[3]))
        assert_allclose(q3, q0)
        assert_allclose(q1, q_vals[2])
        assert_allclose(q2, q_vals[2])

    # Both axes: (0, 1), [0, 1], (1, 0), [1, 0] must average equally
    for quads in ((True, False, False, False),
                  (True, True, False, False),
                  (True, True, False, True),
                  (True, True, True, True)):
        expected = (sum(q for q, keep in zip(q_vals, quads) if keep) /
                    sum(quads))
        for sym in ((0, 1), [0, 1], (1, 0), [1, 0]):
            res = get_q(im, symmetry_axis=sym, use_quadrants=quads)
            for i in range(4):
                assert_allclose(res[i], expected,
                                err_msg=f'sym={sym!r}, quads={quads!r}, Q{i}')


def test_symmetry_validation():
    """Verify validation errors and warnings in get_image_quadrants."""
    im = np.ones((6, 6))
    get_q = abel.tools.symmetry.get_image_quadrants

    # Empty-quadrant errors for all symmetry_axis representations
    assert_raises(ValueError, get_q, im, symmetry_axis=None,
                  use_quadrants=(True, True, True, False))
    assert_raises(ValueError, get_q, im, symmetry_axis=(),
                  use_quadrants=(True, True, True, False))
    assert_raises(ValueError, get_q, im, symmetry_axis=(None,),
                  use_quadrants=(True, True, True, False))
    assert_raises(ValueError, get_q, im, symmetry_axis=0,
                  use_quadrants=(False, False, True, True))
    assert_raises(ValueError, get_q, im, symmetry_axis=(0,),
                  use_quadrants=(False, False, True, True))
    assert_raises(ValueError, get_q, im, symmetry_axis=1,
                  use_quadrants=(True, False, False, True))
    assert_raises(ValueError, get_q, im, symmetry_axis=(1,),
                  use_quadrants=(True, False, False, True))
    assert_raises(ValueError, get_q, im, symmetry_axis=(0, 1),
                  use_quadrants=(False, False, False, False))

    # reorient=False must reject symmetry axes, but allow symmetry_axis=None
    for sym in (0, 1, [0], (0,), [1], (1,), (0, 1), [0, 1], (1, 0)):
        assert_raises(ValueError, get_q, im, reorient=False,
                      symmetry_axis=sym)
    q_noreorient = get_q(im, reorient=False, symmetry_axis=None)
    assert len(q_noreorient) == 4

    # Invalid symmetry_axis or symmetrize_method
    assert_raises(ValueError, get_q, im, symmetry_axis=2)
    assert_raises(ValueError, get_q, im, symmetry_axis=True)
    assert_raises(ValueError, get_q, im, symmetrize_method='unknown')

    # Fourier symmetrization warns when fewer than 4 quadrants are selected
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        get_q(im, symmetry_axis=(0, 1), symmetrize_method='fourier',
              use_quadrants=(True, True, True, False))
    assert any('Fourier' in str(w.message) for w in caught)


if __name__ == "__main__":
    test_symmetry_get_put_quadrants(image_shape=(5, 5), verbose=True)
    test_symmetry_roundtrip_shapes()
    test_symmetry_quadrant_averaging()
    test_symmetry_validation()

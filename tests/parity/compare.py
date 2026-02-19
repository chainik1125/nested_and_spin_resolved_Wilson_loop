import numpy as np
from scipy.optimize import linear_sum_assignment


def sort_last_axis(array):
    return np.sort(np.asarray(array), axis=-1)


def assert_allclose(name, actual, expected, *, rtol=1e-7, atol=1e-9):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {actual.shape} != {expected.shape}")
    if np.allclose(actual, expected, rtol=rtol, atol=atol):
        return
    diff = np.abs(actual - expected)
    max_diff = float(np.max(diff))
    idx = tuple(int(i) for i in np.unravel_index(np.argmax(diff), diff.shape))
    raise AssertionError(f"{name}: max abs diff {max_diff} at index {idx}, rtol={rtol}, atol={atol}")


def _phase_delta(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    return np.angle(np.exp(1j * (actual - expected)))


def assert_phase_close(name, actual, expected, *, atol=1e-7):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {actual.shape} != {expected.shape}")
    delta = np.abs(_phase_delta(actual, expected))
    max_delta = float(np.max(delta))
    if max_delta <= atol:
        return
    idx = tuple(int(i) for i in np.unravel_index(np.argmax(delta), delta.shape))
    raise AssertionError(f"{name}: max wrapped phase diff {max_delta} at index {idx}, atol={atol}")


def assert_phase_set_close(name, actual, expected, *, atol=1e-7):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {actual.shape} != {expected.shape}")
    if actual.ndim == 0:
        raise AssertionError(f"{name}: expected at least 1D phase arrays")

    nph = actual.shape[-1]
    if nph == 0:
        return

    actual_rows = actual.reshape(-1, nph)
    expected_rows = expected.reshape(-1, nph)
    worst = -1.0
    worst_row = 0
    worst_pair = (0, 0)

    for row_ind, (a_row, e_row) in enumerate(zip(actual_rows, expected_rows)):
        cost = np.abs(np.angle(np.exp(1j * (a_row[:, None] - e_row[None, :]))))
        row_idx, col_idx = linear_sum_assignment(cost)
        row_worst = float(np.max(cost[row_idx, col_idx]))
        if row_worst > worst:
            worst = row_worst
            worst_row = row_ind
            pair_ind = int(np.argmax(cost[row_idx, col_idx]))
            worst_pair = (int(row_idx[pair_ind]), int(col_idx[pair_ind]))

    if worst <= atol:
        return

    outer_idx = np.unravel_index(worst_row, actual.shape[:-1]) if actual.ndim > 1 else ()
    raise AssertionError(
        f"{name}: max wrapped phase-set diff {worst} at outer index {tuple(int(i) for i in outer_idx)} "
        f"pair {worst_pair}, atol={atol}"
    )


def assert_projector_close(name, actual_state, expected_state, *, atol=1e-7):
    actual = np.asarray(actual_state, dtype=complex).reshape(-1)
    expected = np.asarray(expected_state, dtype=complex).reshape(-1)
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: state shape mismatch {actual.shape} != {expected.shape}")
    actual_norm = np.linalg.norm(actual)
    expected_norm = np.linalg.norm(expected)
    if actual_norm == 0 or expected_norm == 0:
        raise AssertionError(f"{name}: zero-norm state encountered")
    actual = actual / actual_norm
    expected = expected / expected_norm
    projector_actual = np.outer(actual, np.conj(actual))
    projector_expected = np.outer(expected, np.conj(expected))
    diff = float(np.linalg.norm(projector_actual - projector_expected))
    if diff <= atol:
        return
    raise AssertionError(f"{name}: projector Frobenius diff {diff}, atol={atol}")

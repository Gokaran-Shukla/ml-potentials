"""Test harness for the course's auto-graded Python exercises (used in the browser and by tools/check.py).

Every check records a result line; nothing raises, so all checks run and you see every failure.
"""
import numpy as _np

_RESULTS = []


def _record(ok, label, msg=""):
    _RESULTS.append({"ok": bool(ok), "label": str(label), "msg": "" if ok else str(msg)})
    return bool(ok)


def check(cond, label, msg="the condition is False"):
    """check(expression, 'description')"""
    try:
        return _record(bool(cond), label, msg)
    except Exception as e:  # e.g. an ambiguous truth value of an array
        return _record(False, label, f"{type(e).__name__}: {e}")


def check_close(actual, expected, label, tol=1e-7):
    """Numbers, vectors or matrices equal within tol (absolute)."""
    try:
        a, b = _np.asarray(actual, dtype=complex), _np.asarray(expected, dtype=complex)
        if a.shape != b.shape:
            return _record(False, label, f"shape {a.shape}, expected {b.shape}")
        ok = _np.allclose(a, b, atol=tol, rtol=0)
        return _record(ok, label, "" if ok else f"got {_short(actual)}, expected {_short(expected)}")
    except Exception as e:
        return _record(False, label, f"{type(e).__name__}: {e}")


def check_state(actual, expected, label, tol=1e-6):
    """Two state vectors (or matrices) equal up to a global phase."""
    try:
        a = _np.asarray(actual, dtype=complex).reshape(-1)
        b = _np.asarray(expected, dtype=complex).reshape(-1)
        if a.shape != b.shape:
            return _record(False, label, f"length {a.size}, expected {b.size}")
        k = int(_np.argmax(_np.abs(b)))
        if abs(a[k]) < 1e-12:
            return _record(False, label, f"got {_short(actual)}, expected {_short(expected)} (up to a global phase)")
        ph = b[k] / a[k]
        ok = abs(abs(ph) - 1) < 1e-5 and _np.allclose(a * ph, b, atol=tol)
        return _record(ok, label, "" if ok else f"got {_short(actual)}, expected {_short(expected)} (up to a global phase)")
    except Exception as e:
        return _record(False, label, f"{type(e).__name__}: {e}")


def check_raises(fn, exc, label):
    try:
        fn()
    except exc:
        return _record(True, label)
    except Exception as e:
        return _record(False, label, f"raised {type(e).__name__} instead of {exc.__name__}")
    return _record(False, label, f"did not raise {exc.__name__}")


def _short(x):
    try:
        a = _np.asarray(x)
        if a.size > 16:
            return f"array of shape {a.shape}"
        return _np.array2string(_np.round(a, 4), separator=", ", max_line_width=200).replace("\n", " ")
    except Exception:
        return repr(x)[:200]


def _results():
    return list(_RESULTS)

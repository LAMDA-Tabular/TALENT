"""Estimator validation across supported scikit-learn versions."""

from sklearn.utils import validation

try:
    from sklearn.utils.validation import validate_data
    _FINITE_KEY = "ensure_all_finite"
    _OTHER_FINITE_KEY = "force_all_finite"
except ImportError:  # scikit-learn 1.4 and 1.5
    _FINITE_KEY = "force_all_finite"
    _OTHER_FINITE_KEY = "ensure_all_finite"

    def validate_data(estimator, *args, **kwargs):
        if "skip_check_array" in kwargs:
            kwargs["cast_to_ndarray"] = not kwargs.pop("skip_check_array")
        return estimator._validate_data(*args, **_validation_options(kwargs))


def _validation_options(kwargs):
    if _OTHER_FINITE_KEY in kwargs and _FINITE_KEY not in kwargs:
        kwargs[_FINITE_KEY] = kwargs.pop(_OTHER_FINITE_KEY)
    return kwargs


def check_array(*args, **kwargs):
    return validation.check_array(*args, **_validation_options(kwargs))


def check_X_y(*args, **kwargs):
    return validation.check_X_y(*args, **_validation_options(kwargs))

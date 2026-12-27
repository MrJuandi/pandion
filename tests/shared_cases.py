"""Loaded cases share their equal parts, so a test fails if anything changes one in place."""
from contextlib import contextmanager
from unittest.mock import patch

from pandion.geographic_family import canonical_hash


@contextmanager
def unchanged_cases(module):
    """Check on the way out every case that ``module`` loaded or configured inside the block against its hash.

    ``module`` is one that names the three functions, like ``geographic_ppo``. Cases that a worker process receives are
    its own copies and are not seen here.
    """
    seen = []

    def recording(function):
        def call(*args, **kwargs):
            cases = function(*args, **kwargs)
            seen.extend(cases)
            return cases
        return call

    names = ("load_geographic_split", "with_fleet", "with_water_model")
    with patch.multiple(module, **{name: recording(getattr(module, name)) for name in names}):
        try:
            yield seen
        finally:
            for case in seen:
                actual = canonical_hash({key: value for key, value in case.items() if key != "scenario_hash"})
                if actual != case["scenario_hash"]:
                    raise AssertionError(f"{case['scenario_id']}: a case was changed in place")

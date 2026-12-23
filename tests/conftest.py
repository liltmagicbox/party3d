import pytest


@pytest.fixture(scope="session")
def dev():
    try:
        import gpux
        return gpux.Device.headless(256, 256)
    except Exception as e:  # no display / no GL 4.5
        pytest.skip(f"no GL 4.5 context here: {e}")

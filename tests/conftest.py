import shutil
from pathlib import Path

import pytest

ASSETS = Path(__file__).parent / 'assets'


def pytest_addoption(parser):
    parser.addoption('--runslow', action='store_true', help='also run the slow tests '
                     '(the 87,000-node mullion jamb, about a minute each)')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: takes about a minute; run with --runslow')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--runslow'):
        return
    skip = pytest.mark.skip(reason='slow; run with --runslow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def sample(tmp_path):
    """Copy of a sample .thmz in a temporary folder (runs write into the file)."""
    def copy(name):
        dst = tmp_path / name
        shutil.copy(ASSETS / name, dst)
        return dst
    return copy

import re

import stromdesk


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", stromdesk.__version__)

import atexit
import logging
import os
import shutil
import tempfile

# A root handler stops the CLI's logging.basicConfig() from printing run
# progress to stderr during the test suite. Run logs are still written.
logging.getLogger().addHandler(logging.NullHandler())

# Keep the suite away from the real per-user settings and run folders.
_HOME = tempfile.mkdtemp(prefix="imageforge-tests-")
os.environ["IMAGEFORGE_CONFIG_DIR"] = os.path.join(_HOME, "config")
os.environ["IMAGEFORGE_DATA_DIR"] = os.path.join(_HOME, "data")
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)

# A developer's own program-folder config.json must not be migrated into
# the suite's settings (tests that need it patch this themselves).
import imageforge.config as _config  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_config.legacy_config_path = lambda: _Path(_HOME) / "no-legacy-config.json"

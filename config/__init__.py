"""Configuration package exports.

This keeps legacy `import config` calls working after moving settings into
`config/config.py`.
"""

from .config import *  # noqa: F401,F403


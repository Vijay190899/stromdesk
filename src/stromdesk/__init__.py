"""stromdesk: RL environment and benchmark for customer-service agents of a fictional
German electricity supplier, in German and English, by text and by voice.

The environment is specified in docs/ENVIRONMENT_SPEC.md and is built in stage 1.
"""

from importlib.metadata import version as _version

__all__ = ["__version__"]

__version__ = _version("stromdesk")

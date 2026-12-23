"""VoxLat-R: regeneratively cooled thrust chamber of a liquid rocket engine.

Task R0 provides the reference engine (``configs/rocket_reference.yaml``) and the
validation case of Task R3 (``data/validation/haemisch2019_*``). CEA and real-fluid
properties need the optional extra ``pip install -e ".[rocket]"``; importing this
package does not.

>>> from voxlat.rocket import load_rocket_config
>>> cfg = load_rocket_config()
>>> cfg.engine.mixture_ratio
3.0
"""

from voxlat.rocket.config import RocketConfig, default_rocket_config_path, load_rocket_config
from voxlat.rocket.validation import HaemischCase, htd_threshold, load_haemisch2019

__all__ = [
    "RocketConfig",
    "default_rocket_config_path",
    "load_rocket_config",
    "HaemischCase",
    "htd_threshold",
    "load_haemisch2019",
]

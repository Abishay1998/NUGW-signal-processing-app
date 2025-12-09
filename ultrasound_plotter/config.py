"""
Configuration settings
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
CACHE_DIR = PROJECT_ROOT / 'dispersion_cache'
LOG_DIR = PROJECT_ROOT / 'logs'

# Don't create directories at import time
# They will be created on demand by DCManager and other classes

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'your-api-key-here')

PLOT_DEFAULTS = {
    'figsize': (14, 6),
    'dpi': 100,
    'font_size': 11,
    'cmap': 'viridis'
}

MATERIAL_PROPERTIES = {
    'Steel': {'E': 210e9, 'nu': 0.3, 'rho': 7850},
    'Aluminum': {'E': 70e9, 'nu': 0.33, 'rho': 2700},
    'Titanium': {'E': 100e9, 'nu': 0.34, 'rho': 4500},
}

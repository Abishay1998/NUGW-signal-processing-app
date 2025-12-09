"""
Ultrasonic Plotter Package
Data processing, visualization, and dispersion curve management
"""

from .data_processor import DataProcessor
from .plot_tools import PlotTools

try:
    from .dispersion_manager import DCManager
except ImportError:
    DCManager = None

__all__ = ['DataProcessor', 'PlotTools', 'DCManager']

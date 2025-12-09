#!/usr/bin/env python3
"""
Automated Setup Script
Creates all necessary files for the ultrasonic plotter project
Run this once to set up the entire project structure
"""

import os
import sys
from pathlib import Path

def create_file(filepath, content):
    """Create a file with given content."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Only create if doesn't exist
    if filepath.exists():
        print(f"⏭️  Skipping (exists): {filepath}")
        return
    
    with open(filepath, 'w') as f:
        f.write(content)
    print(f"✓ Created: {filepath}")

def setup_project():
    """Create all project files."""
    
    project_root = Path.cwd()
    
    print("=" * 60)
    print("ULTRASONIC PLOTTER - AUTOMATED SETUP")
    print("=" * 60)
    print(f"\nProject root: {project_root}\n")
    
    # Create directories
    dirs = ['data', 'dispersion_cache', 'logs', 'ultrasound_plotter']
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
        print(f"✓ Created directory: {d}/")
    
    print("\n--- Creating Python Package Files ---\n")
    
    # Create __init__.py
    create_file('ultrasound_plotter/__init__.py', '''"""
Nonlinear Ultrasonic Guided-Wave Plotter
AI-assisted visualization tool for acoustic data
"""

__version__ = "0.1.0"

from .data_processor import DataProcessor
from .plot_tools import PlotTools
from .dc_manager import DCManager
from .ai_agent import PlottingAgent

__all__ = ['DataProcessor', 'PlotTools', 'DCManager', 'PlottingAgent']
''')
    
    # Create config.py
    create_file('ultrasound_plotter/config.py', '''"""
Configuration settings
"""
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
CACHE_DIR = PROJECT_ROOT / 'dispersion_cache'
LOG_DIR = PROJECT_ROOT / 'logs'

# Ensure directories exist
for dir_path in [DATA_DIR, CACHE_DIR, LOG_DIR]:
    dir_path.mkdir(exist_ok=True)

# OpenAI API Key (set as environment variable)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'your-api-key-here')

# Plotting defaults
PLOT_DEFAULTS = {
    'figsize': (12, 7),
    'dpi': 100,
    'cmap': 'viridis',
    'font_size': 10
}

# Material properties (for reference)
MATERIAL_PROPERTIES = {
    'Steel': {'E': 210e9, 'nu': 0.30, 'rho': 7850, 'c_l': 5960, 'c_t': 3200},
    'Aluminum': {'E': 70e9, 'nu': 0.33, 'rho': 2700, 'c_l': 6420, 'c_t': 3040},
    'Titanium': {'E': 100e9, 'nu': 0.34, 'rho': 4500, 'c_l': 6100, 'c_t': 3125},
}
''')
    
    # Create dc_manager.py
    create_file('ultrasound_plotter/dc_manager.py', '''"""
Dispersion Calculator Manager
Loads pre-computed dispersion curves from CSV cache
"""

import pandas as pd
from pathlib import Path
from .config import CACHE_DIR

class DCManager:
    """Manage dispersion curve data (pre-computed)."""
    
    def __init__(self, cache_dir=None):
        """
        Initialize DC Manager.
        
        Args:
            cache_dir (Path): Directory containing cached dispersion CSVs
        """
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(exist_ok=True)
    
    def load(self, material, thickness_mm):
        """
        Load pre-computed dispersion curves.
        
        Args:
            material (str): Material type (e.g., 'Steel')
            thickness_mm (float): Thickness in mm
        
        Returns:
            dict with 'symmetric' and 'antisymmetric' DataFrames
        """
        cache_key = f"{material}_{thickness_mm}".replace(' ', '_').replace('.', 'p')
        sym_file = self.cache_dir / f"{cache_key}_sym.csv"
        asym_file = self.cache_dir / f"{cache_key}_asym.csv"
        
        if not sym_file.exists() or not asym_file.exists():
            raise FileNotFoundError(
                f"Dispersion curves not found for {material} {thickness_mm}mm.\\n"
                f"Please pre-compute using MATLAB and place in {self.cache_dir}"
            )
        
        print(f"✓ Loaded: {material} {thickness_mm}mm")
        
        return {
            'symmetric': pd.read_csv(sym_file),
            'antisymmetric': pd.read_csv(asym_file),
            'material': material,
            'thickness_mm': thickness_mm
        }
    
    def list_available(self):
        """List all available pre-computed dispersion curves."""
        csv_files = list(self.cache_dir.glob("*_sym.csv"))
        available = set()
        for f in csv_files:
            name = f.stem.replace("_sym", "")
            available.add(name)
        return sorted(list(available))
''')
    
    # Create data_processor.py (truncated for brevity)
    create_file('ultrasound_plotter/data_processor.py', '''"""
Data Processing Module
Load CSV, compute spectrograms, envelopes, harmonics
"""

import numpy as np
import pandas as pd
from scipy import signal
from pathlib import Path

class DataProcessor:
    """Process ultrasonic waveform data."""
    
    def __init__(self, csv_path):
        """Load CSV file."""
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(csv_path)
        self.time = self.df.iloc[:, 0].values
        self.channels = self.df.columns[1:].tolist()
        self.fs = self._estimate_sampling_rate()
    
    def _estimate_sampling_rate(self):
        """Estimate sampling rate from time column."""
        time_diffs = np.diff(self.time)
        dt = np.mean(time_diffs)
        fs = 1.0 / dt
        return fs
    
    def get_channel(self, channel_name):
        """Get amplitude data for a specific channel."""
        if channel_name not in self.channels:
            raise ValueError(f"Channel '{channel_name}' not found. Available: {self.channels}")
        return self.df[channel_name].values
    
    def compute_spectrogram(self, channel_name, nperseg=256, noverlap=None):
        """Compute spectrogram using Welch's method."""
        if noverlap is None:
            noverlap = nperseg // 2
        
        data = self.get_channel(channel_name)
        freqs, times, Sxx = signal.spectrogram(data, fs=self.fs, nperseg=nperseg, noverlap=noverlap)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        
        return {'frequencies': freqs, 'times': times, 'Sxx': Sxx_db, 'channel': channel_name}
    
    def get_summary_stats(self):
        """Get summary statistics of loaded data."""
        return {
            'num_samples': len(self.time),
            'duration_us': (self.time[-1] - self.time[0]) * 1e6,
            'sampling_rate_mhz': self.fs / 1e6,
            'channels': self.channels,
            'num_channels': len(self.channels)
        }
''')
    
    # Create plot_tools.py (truncated for brevity)
    create_file('ultrasound_plotter/plot_tools.py', '''"""
Plotting Tools Module
Create all types of plots
"""

import numpy as np
import matplotlib.pyplot as plt
from .config import PLOT_DEFAULTS

class PlotTools:
    """Collection of plotting functions for ultrasonic data."""
    
    @staticmethod
    def plot_time_domain(data_processor, channel_names=None):
        """Plot time-domain waveforms."""
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        
        if channel_names is None:
            channel_names = data_processor.channels
        
        time_us = data_processor.time * 1e6
        
        for ch in channel_names:
            data = data_processor.get_channel(ch)
            ax.plot(time_us, data, label=ch, linewidth=1.5)
        
        ax.set_xlabel('Time (µs)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_ylabel('Amplitude (V)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title('Time-Domain Waveforms', fontsize=PLOT_DEFAULTS['font_size'] + 2)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig, ax
    
    @staticmethod
    def plot_histogram(data_array, bins=20, title='Histogram'):
        """Plot histogram."""
        fig, ax = plt.subplots(figsize=(10, 6), dpi=PLOT_DEFAULTS['dpi'])
        ax.hist(data_array, bins=bins, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_title(title, fontsize=PLOT_DEFAULTS['font_size'] + 2)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return fig, ax
''')
    
    # Create ai_agent.py
    create_file('ultrasound_plotter/ai_agent.py', '''"""
AI Agent Module
LLM-based plotting orchestration
"""

import os
from openai import OpenAI
from .config import OPENAI_API_KEY

class PlottingAgent:
    """AI agent for intelligent plot generation."""
    
    def __init__(self, api_key=None):
        """Initialize plotting agent."""
        self.api_key = api_key or OPENAI_API_KEY
        self.client = OpenAI(api_key=self.api_key)
        
        if self.api_key == 'your-api-key-here':
            print("⚠️  Warning: OPENAI_API_KEY not set.")
''')
    
    print("\n--- Creating Configuration Files ---\n")
    
    # Create requirements.txt
    create_file('requirements.txt', '''numpy==1.24.3
pandas==2.0.3
scipy==1.11.2
matplotlib==3.7.2
openai==1.3.0
streamlit==1.28.1
plotly==5.17.0
''')
    
    print("\n" + "=" * 60)
    print("✓ SETUP COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run: pip install -r requirements.txt")
    print("2. Pre-compute dispersion curves in MATLAB")
    print("3. Copy dispersion CSVs to dispersion_cache/")
    print("4. Run: streamlit run app.py")
    print("\n" + "=" * 60)

if __name__ == '__main__':
    setup_project()

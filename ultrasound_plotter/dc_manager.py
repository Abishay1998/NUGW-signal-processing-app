"""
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
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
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
                f"Dispersion curves not found for {material} {thickness_mm}mm.\n"
                f"Expected: {sym_file.name}, {asym_file.name}\n"
                f"In: {self.cache_dir}"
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

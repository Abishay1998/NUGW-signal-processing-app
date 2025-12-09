"""
Dispersion Curve Loader
Loads CSV files from dispersion_cache directory
Handles the full format with all mode properties (phase velocity, energy velocity, etc.)
"""

import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict

CACHE_DIR = Path(__file__).parent.parent / "dispersion_cache"


def load_dispersion_curves(
    material: Optional[str] = None,
    thickness: Optional[float] = None,
    mode_type: Optional[str] = None
) -> Optional[pd.DataFrame | List[Dict]]:
    """
    Load dispersion curves from CSV files.
    
    Handles CSVs with format:
    - Symmetric: S0 f (kHz), S0 Phase velocity (m/ms), S0 Energy velocity (m/ms), ...
    - Antisymmetric: A0 f (kHz), A0 Phase velocity (m/ms), A0 Energy velocity (m/ms), ...
    
    Args:
        material: Material name (e.g., 'Aluminium_2024'). If None, returns list of available configs.
        thickness: Plate thickness in mm (e.g., 2.0, 5.0). If None, returns list of available configs.
        mode_type: 'sym' for symmetric or 'asym' for antisymmetric. If None, returns list of available configs.
    
    Returns:
        If material, thickness, and mode_type specified:
            pd.DataFrame with all columns from CSV (frequency, phase velocity, energy velocity, etc.)
        Otherwise:
            List of dicts with available configurations
    """
    
    # Ensure cache directory exists
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # If no parameters, return list of available configs
    if material is None or thickness is None or mode_type is None:
        return _get_available_configs()
    
    # Build filename from parameters
    # Handle thickness formatting: 2.0 -> 2p0 or 2.0
    thickness_str = str(thickness)
    if '.' in thickness_str:
        thickness_str = thickness_str.replace('.', 'p')
    
    filename = f"{material}_{thickness_str}_{mode_type}.csv"
    filepath = CACHE_DIR / filename
    
    if not filepath.exists():
        print(f"Warning: File not found: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def extract_mode_data(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    Extract data for a specific mode from the full dataframe.
    
    Args:
        df: Full dataframe with all modes
        mode: Mode name (e.g., 'S0', 'A0')
    
    Returns:
        DataFrame with columns: Frequency_MHz, Phase_kms, Group_kms, and other properties
    """
    mode_cols = {col: col for col in df.columns if col.startswith(f"{mode} ")}
    
    if not mode_cols:
        return None
    
    # Extract relevant columns
    freq_col = f"{mode} f (kHz)"
    phase_col = f"{mode} Phase velocity (m/ms)"
    energy_col = f"{mode} Energy velocity (m/ms)"
    
    result = pd.DataFrame()
    
    if freq_col in df.columns:
        result['Frequency_MHz'] = df[freq_col] / 1000.0  # Convert kHz to MHz
    
    if phase_col in df.columns:
        result['Phase_kms'] = df[phase_col]  # m/ms = km/s (no conversion)
    
    if energy_col in df.columns:
        result['Group_kms'] = df[energy_col]  # Energy velocity = group velocity
    
    # Add other properties if they exist
    optional_cols = [
        'Wavelength (mm)',
        'Wavenumber (rad/mm)',
        'Coincidence angle (deg)',
        'Attenuation (Np/m)',
        'Propagation time (micsec)'
    ]
    
    for prop in optional_cols:
        col_name = f"{mode} {prop}"
        if col_name in df.columns:
            result[prop] = df[col_name]
    
    return result


def _get_available_configs() -> List[Dict]:
    """
    Scan dispersion_cache directory and return list of available configurations.
    
    Handles filenames like:
    - Aluminium_2024_2p0_sym.csv
    - Steel_304_2p2_asym.csv
    
    Returns:
        List of dicts with keys: 'material', 'thickness', 'mode_type', 'filepath'
    """
    configs = []
    
    # Ensure cache directory exists
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Scan for CSV files matching pattern: *_sym.csv and *_asym.csv
    for csv_file in sorted(CACHE_DIR.glob("*_sym.csv")) + sorted(CACHE_DIR.glob("*_asym.csv")):
        try:
            stem = csv_file.stem  # Remove .csv
            
            # Split by last underscore to get mode type
            if '_sym' in stem:
                base_name = stem.replace('_sym', '')
                mode = 'sym'
            elif '_asym' in stem:
                base_name = stem.replace('_asym', '')
                mode = 'asym'
            else:
                continue
            
            # Extract material and thickness from base_name
            # Format: Material_Thickness or Material_Subtype_Thickness
            parts = base_name.rsplit('_', 1)
            
            if len(parts) == 2:
                material, thickness_str = parts
                # Convert thickness string (handle both '2p0' and '2.0' formats)
                thickness_str_normalized = thickness_str.replace('p', '.')
                
                try:
                    thickness = float(thickness_str_normalized)
                    configs.append({
                        'material': material,
                        'thickness': thickness,
                        'mode_type': mode,
                        'filepath': csv_file
                    })
                except ValueError:
                    print(f"Warning: Could not parse thickness '{thickness_str}' from {csv_file.name}")
        except Exception as e:
            print(f"Error parsing {csv_file}: {e}")
    
    return configs


def get_materials() -> List[str]:
    """Get list of available materials."""
    configs = _get_available_configs()
    return sorted(list(set([cfg['material'] for cfg in configs])))


def get_thicknesses(material: str) -> List[float]:
    """Get list of available thicknesses for a material."""
    configs = _get_available_configs()
    thicknesses = [
        cfg['thickness'] for cfg in configs
        if cfg['material'] == material
    ]
    return sorted(list(set(thicknesses)))


def get_modes_in_file(df: pd.DataFrame, is_symmetric: bool = True) -> List[str]:
    """
    Extract available modes from dataframe.
    
    Args:
        df: Dataframe with mode columns
        is_symmetric: True for S modes, False for A modes
    
    Returns:
        List of mode names (e.g., ['S0', 'S1', 'S2'])
    """
    prefix = 'S' if is_symmetric else 'A'
    modes = []
    
    for i in range(10):  # Check S0-S9 or A0-A9
        freq_col = f"{prefix}{i} f (kHz)"
        if freq_col in df.columns:
            modes.append(f"{prefix}{i}")
    
    return modes


if __name__ == "__main__":
    # Test the loader
    print("Available configurations:")
    configs = _get_available_configs()
    for cfg in configs:
        print(f"  {cfg['material']} - {cfg['thickness']}mm ({cfg['mode_type']})")
    
    if configs:
        # Test loading first config
        cfg = configs[0]
        df = load_dispersion_curves(cfg['material'], cfg['thickness'], cfg['mode_type'])
        if df is not None:
            print(f"\nLoaded {cfg['material']} {cfg['thickness']}mm ({cfg['mode_type']}):")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns[:10])}...")
            
            # Test mode extraction
            is_sym = cfg['mode_type'] == 'sym'
            modes = get_modes_in_file(df, is_symmetric=is_sym)
            print(f"Modes: {modes}")
            
            if modes:
                first_mode = modes[0]
                mode_df = extract_mode_data(df, first_mode)
                print(f"\n{first_mode} data:")
                print(mode_df.head())

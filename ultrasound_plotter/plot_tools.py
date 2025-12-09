"""
Plotting Module
Visualization functions for ultrasonic data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# Plot defaults
PLOT_DEFAULTS = {
    'figsize': (14, 6),
    'dpi': 100,
    'font_size': 11,
    'cmap': 'viridis'
}

class PlotTools:
    """Collection of plotting utilities for ultrasonic data."""
    
    @staticmethod
    def plot_time_domain(data_proc, channel_names=None, figsize=(14, 6)):
        """
        Plot time-domain waveforms with amplitude centered at zero.
        Uses original time (including pre-trigger).
        """
        if channel_names is None:
            channel_names = data_proc.channels

        fig, axes = plt.subplots(len(channel_names), 1, figsize=figsize, dpi=100, sharex=True)
        if len(channel_names) == 1:
            axes = [axes]

        # Use ORIGINAL time (includes pre-trigger)
        time_us = data_proc.time_original * 1e6  # seconds -> microseconds

        for idx, ch_name in enumerate(channel_names):
            # Raw channel data (NumPy array from DataProcessor)
            raw = data_proc.get_channel(ch_name)

            # Robust conversion to numeric (via Series, then to_numpy)
            data = pd.to_numeric(pd.Series(raw), errors='coerce').to_numpy()
            valid = ~np.isnan(data)
            data_clean = data[valid]
            time_clean = time_us[valid]

            ax = axes[idx]
            ax.plot(time_clean, data_clean, linewidth=0.8, color='steelblue')

            if data_clean.size > 0:
                max_amp = np.max(np.abs(data_clean))
                ax.set_ylim(-max_amp * 1.1, max_amp * 1.1)

            ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(f'{ch_name}\n(V)', fontsize=10)
            ax.set_title(f'Time-Domain Waveform - {ch_name}', fontsize=11, fontweight='bold')

        axes[-1].set_xlabel('Time (µs)', fontsize=10)
        plt.tight_layout()

        return fig, axes[0] if len(axes) == 1 else axes
    
    @staticmethod
    def plot_spectrogram(spectrogram_data, clim_percentile=95):
        """
        Plot spectrogram (power vs time vs frequency).
        """
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        
        freqs = spectrogram_data['frequencies'] / 1e6  # Hz -> MHz
        times = spectrogram_data['times'] * 1e6        # s -> µs
        Sxx = spectrogram_data['Sxx']
        
        clim_max = np.percentile(Sxx, clim_percentile)
        im = ax.pcolormesh(times, freqs, Sxx, shading='auto', cmap=PLOT_DEFAULTS['cmap'],
                           vmin=np.min(Sxx), vmax=clim_max)
        
        ax.set_xlabel('Time (µs)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_ylabel('Frequency (MHz)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title(f"Spectrogram - {spectrogram_data['channel']}", 
                     fontsize=PLOT_DEFAULTS['font_size'] + 2)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Power (dB)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        
        return fig, ax
    
    @staticmethod
    def plot_spectrogram_with_dispersion(spectrogram_data, dispersion_data=None,
                                         propagation_distance_mm=None,
                                         clim_percentile=95, 
                                         show_modes=['S0', 'A0']):
        """
        Plot spectrogram with overlaid dispersion curves for multiple modes.
        Uses GROUP VELOCITY only.
        """
        if propagation_distance_mm is None:
            propagation_distance_mm = 300  # Default: 300mm
        
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        
        freqs = spectrogram_data['frequencies'] / 1e6  # Hz -> MHz
        times = spectrogram_data['times'] * 1e6        # s -> µs
        Sxx = spectrogram_data['Sxx']
        
        clim_max = np.percentile(Sxx, clim_percentile)
        im = ax.pcolormesh(times, freqs, Sxx, shading='auto', cmap=PLOT_DEFAULTS['cmap'],
                           vmin=np.min(Sxx), vmax=clim_max, zorder=1)
        
        # Mode line styles: symmetric=bold solid, antisymmetric=dashed, all black
        mode_styles = {
            'S0': {'linestyle': '-', 'linewidth': 3.5},
            'S1': {'linestyle': '-', 'linewidth': 3.5},
            'S2': {'linestyle': '-', 'linewidth': 3.5},
            'S3': {'linestyle': '-', 'linewidth': 3.5},
            'S4': {'linestyle': '-', 'linewidth': 3.5},
            'A0': {'linestyle': '--', 'linewidth': 2.5},
            'A1': {'linestyle': '--', 'linewidth': 2.5},
            'A2': {'linestyle': '--', 'linewidth': 2.5},
            'A3': {'linestyle': '--', 'linewidth': 2.5},
            'A4': {'linestyle': '--', 'linewidth': 2.5},
        }
        
        if dispersion_data is not None:
            dist_m = propagation_distance_mm / 1000.0
            
            # Symmetric modes
            df_sym = dispersion_data.get('symmetric')
            if df_sym is not None:
                for mode_name in ['S0', 'S1', 'S2', 'S3', 'S4']:
                    if mode_name not in show_modes:
                        continue
                    
                    # Use GROUP velocity only
                    col_group = f'{mode_name}_Group_kms'
                    
                    if col_group not in df_sym.columns or 'Frequency_MHz' not in df_sym.columns:
                        continue
                    
                    vel_kms = df_sym[col_group].to_numpy()
                    freq_mhz = df_sym['Frequency_MHz'].to_numpy()
                    
                    # Convert velocity from km/s to m/s
                    vel_ms = vel_kms * 1000.0
                    
                    # Calculate arrival times
                    # Valid = not NaN AND positive velocity
                    valid = ~np.isnan(vel_ms) & (vel_ms > 0)
                    
                    if not np.any(valid):
                        continue
                    
                    arrival_time_us = np.full_like(vel_ms, np.nan, dtype=float)
                    arrival_time_us[valid] = (dist_m / vel_ms[valid]) * 1e6
                    
                    style = mode_styles.get(mode_name, {'linestyle': '-', 'linewidth': 3.5})
                    ax.plot(arrival_time_us, freq_mhz,
                            color='black',
                            linestyle=style['linestyle'],
                            linewidth=style['linewidth'],
                            label=mode_name, alpha=0.95, zorder=100)
                    
                    # Add mode label at the end of the valid curve
                    valid_idx = np.where(valid)[0]
                    if len(valid_idx) > 0:
                        last_valid = valid_idx[-1]
                        if not np.isnan(arrival_time_us[last_valid]):
                            ax.text(arrival_time_us[last_valid], freq_mhz[last_valid],
                                   f'  {mode_name}', fontsize=8, color='black',
                                   fontweight='bold', va='center', zorder=101)
            
            # Antisymmetric modes
            df_asym = dispersion_data.get('antisymmetric')
            if df_asym is not None:
                for mode_name in ['A0', 'A1', 'A2', 'A3', 'A4']:
                    if mode_name not in show_modes:
                        continue
                    
                    # Use GROUP velocity only
                    col_group = f'{mode_name}_Group_kms'
                    
                    if col_group not in df_asym.columns or 'Frequency_MHz' not in df_asym.columns:
                        continue
                    
                    vel_kms = df_asym[col_group].to_numpy()
                    freq_mhz = df_asym['Frequency_MHz'].to_numpy()
                    
                    # Convert velocity from km/s to m/s
                    vel_ms = vel_kms * 1000.0
                    
                    # Calculate arrival times
                    # Valid = not NaN AND positive velocity
                    valid = ~np.isnan(vel_ms) & (vel_ms > 0)
                    
                    if not np.any(valid):
                        continue
                    
                    arrival_time_us = np.full_like(vel_ms, np.nan, dtype=float)
                    arrival_time_us[valid] = (dist_m / vel_ms[valid]) * 1e6
                    
                    style = mode_styles.get(mode_name, {'linestyle': '--', 'linewidth': 2.5})
                    ax.plot(arrival_time_us, freq_mhz,
                            color='black',
                            linestyle=style['linestyle'],
                            linewidth=style['linewidth'],
                            label=mode_name, alpha=0.95, zorder=100)
                    
                    # Add mode label at the end of the valid curve
                    valid_idx = np.where(valid)[0]
                    if len(valid_idx) > 0:
                        last_valid = valid_idx[-1]
                        if not np.isnan(arrival_time_us[last_valid]):
                            ax.text(arrival_time_us[last_valid], freq_mhz[last_valid],
                                   f'  {mode_name}', fontsize=8, color='black',
                                   va='center', zorder=101)
        
        # Ensure curves are visible by setting axis limits
        ax.set_xlim(times.min(), times.max())
        ax.set_ylim(freqs.min(), freqs.max())
        
        ax.set_xlabel('Time (µs)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_ylabel('Frequency (MHz)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title(f"Spectrogram with Dispersion Curves - {spectrogram_data['channel']}", 
                     fontsize=PLOT_DEFAULTS['font_size'] + 2)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Power (dB)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.legend(loc='upper right', fontsize=9, ncol=2, handlelength=3)
        ax.grid(True, alpha=0.2, zorder=0)
        plt.tight_layout()
        
        return fig, ax
    
    @staticmethod
    def plot_histogram(data, bins=20, title='Histogram'):
        """Plot histogram of amplitude distribution."""
        data = pd.to_numeric(pd.Series(data), errors='coerce').to_numpy()
        data = data[~np.isnan(data)]
        
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        ax.hist(data, bins=bins, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Amplitude (V)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_ylabel('Frequency', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title(title, fontsize=PLOT_DEFAULTS['font_size'] + 2)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_scatter(x_data, y_data, title='Scatter Plot'):
        """Plot scatter plot of two channels."""
        x = pd.to_numeric(pd.Series(x_data), errors='coerce').to_numpy()
        y = pd.to_numeric(pd.Series(y_data), errors='coerce').to_numpy()
        valid = ~(np.isnan(x) | np.isnan(y))
        x_clean = x[valid]
        y_clean = y[valid]
        
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        ax.scatter(x_clean, y_clean, alpha=0.5, s=10, color='steelblue')
        ax.set_xlabel('Channel 1 (V)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_ylabel('Channel 2 (V)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title(title, fontsize=PLOT_DEFAULTS['font_size'] + 2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_boxplot(data_dict, title='Box Plot'):
        """Plot box plot comparison of multiple channels."""
        data_clean = {}
        for ch_name, data in data_dict.items():
            arr = pd.to_numeric(pd.Series(data), errors='coerce').to_numpy()
            data_clean[ch_name] = arr[~np.isnan(arr)]
        
        fig, ax = plt.subplots(figsize=PLOT_DEFAULTS['figsize'], dpi=PLOT_DEFAULTS['dpi'])
        ax.boxplot(list(data_clean.values()), labels=list(data_clean.keys()))
        ax.set_ylabel('Amplitude (V)', fontsize=PLOT_DEFAULTS['font_size'])
        ax.set_title(title, fontsize=PLOT_DEFAULTS['font_size'] + 2)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return fig, ax

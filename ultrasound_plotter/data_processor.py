"""
Data Processing Module
Load CSV, compute spectrograms, envelopes, harmonics
"""

import numpy as np
import pandas as pd
from scipy import signal
from pathlib import Path
import io

class DataProcessor:
    """Process ultrasonic waveform data."""
    
    def __init__(self, csv_path):
        """Load CSV file from path or Streamlit UploadedFile."""
        # Handle Streamlit UploadedFile objects
        if hasattr(csv_path, 'read'):  # Streamlit UploadedFile
            csv_path.seek(0)
            df = pd.read_csv(csv_path)
            self.csv_path = csv_path.name
        else:
            self.csv_path = Path(csv_path)
            df = pd.read_csv(csv_path)

        # Ensure first column is numeric time
        df.iloc[:, 0] = pd.to_numeric(df.iloc[:, 0], errors='coerce')
        df = df.dropna(subset=[df.columns[0]])

        self.df = df
        self.time = self.df.iloc[:, 0].values
        
        # If time appears to be in milliseconds, convert to seconds
        if self.time[-1] > 1.0:  # Max time > 1 second in units
            self.time = self.time * 1e-3  # Convert ms to seconds
        
        # Store original time (for time-domain plots, includes pre-trigger)
        self.time_original = self.time.copy()
        
        # Find where time becomes non-negative (start of actual data after pre-trigger)
        self.t_zero_idx = np.argmax(self.time >= 0)
        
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
        """
        Compute spectrogram using Welch's method.
        Only uses data from time >= 0 (excludes pre-trigger).
        
        Args:
            channel_name (str): Channel to analyze
            nperseg (int): Segment length
            noverlap (int): Overlap length (default: nperseg/2)
        
        Returns:
            dict with 'frequencies', 'times', 'Sxx' (power spectrogram)
        """
        if noverlap is None:
            noverlap = nperseg // 2
        
        data = self.get_channel(channel_name)

        # Ensure numeric data (convert strings to floats, drop non-numeric)
        data = pd.to_numeric(pd.Series(data), errors='coerce').to_numpy()
        data = data[~np.isnan(data)]
        
        # Trim to data from t >= 0 (exclude pre-trigger)
        data_trimmed = data[self.t_zero_idx:]
        time_trimmed = self.time[self.t_zero_idx:]
        
        freqs, times, Sxx = signal.spectrogram(
            data_trimmed, fs=self.fs, nperseg=nperseg, noverlap=noverlap
        )
        
        # Adjust spectrogram times to match original time scale
        times = times + time_trimmed[0]
        
        # Convert to dB scale
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        
        return {
            'frequencies': freqs,
            'times': times,
            'Sxx': Sxx_db,
            'channel': channel_name
        }
    
    def compute_envelope(self, channel_name, fc=100e3):
        """
        Compute envelope using Hilbert transform.
        
        Args:
            channel_name (str): Channel to analyze
            fc (float): Center frequency for bandpass filter (Hz)
        
        Returns:
            envelope (ndarray): Envelope signal
        """
        data = self.get_channel(channel_name)
        
        # Bandpass filter around center frequency
        nyquist = self.fs / 2
        low = max(fc - 50e3, 1) / nyquist
        high = min(fc + 50e3, nyquist - 1) / nyquist
        
        if low >= high:
            high = min(low + 0.1, 0.99)
        
        b, a = signal.butter(3, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, data)
        
        # Hilbert transform to get analytic signal
        analytic = signal.hilbert(filtered)
        envelope = np.abs(analytic)
        
        return envelope
    
    def compute_harmonics(self, channel_name, fundamental_freq, max_harmonic=5):
        """
        Extract harmonic amplitudes.
        
        Args:
            channel_name (str): Channel to analyze
            fundamental_freq (float): Fundamental frequency (Hz)
            max_harmonic (int): Maximum harmonic order
        
        Returns:
            dict with harmonic frequencies and amplitudes
        """
        data = self.get_channel(channel_name)
        freqs = np.fft.rfftfreq(len(data), 1/self.fs)
        fft = np.abs(np.fft.rfft(data))
        
        harmonics = {}
        for n in range(1, max_harmonic + 1):
            target_freq = n * fundamental_freq
            idx = np.argmin(np.abs(freqs - target_freq))
            harmonics[f'{n}f0'] = {
                'frequency': freqs[idx],
                'amplitude': fft[idx]
            }
        
        return harmonics
    
    def get_summary_stats(self):
        """Get summary statistics of loaded data."""
        return {
            'num_samples': len(self.time_original),
            'duration_us': (self.time_original[-1] - self.time_original[0]) * 1e6,
            'sampling_rate_mhz': self.fs / 1e6,
            'channels': self.channels,
            'num_channels': len(self.channels)
        }

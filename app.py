"""
Main Streamlit Web Application
Nonlinear Ultrasonic Guided-Wave Plotter
FIXED - Sxx is already in dB
"""

import streamlit as st
import pandas as pd
import os
import sys
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# Add package to path
sys.path.insert(0, str(Path(__file__).parent))

from ultrasound_plotter import DataProcessor, PlotTools
from ultrasound_plotter.config import DATA_DIR, CACHE_DIR
from ultrasound_plotter.dc_manager import DCManager

# ============================================================================
# PLOTLY FUNCTION: Interactive Spectrogram with Dispersion
# ============================================================================

def plot_spectrogram_with_dispersion_interactive(spec, dispersion_data, dist_mm, modes, max_time_us=None, max_freq_mhz=None):
    """
    Create interactive Plotly spectrogram with dispersion curves overlaid.
    """
    times = spec['times']
    freqs = spec['frequencies']
    
    # Find spectrogram data key
    data_key = None
    for key in ['Sxx', 'spectrogram', 'data', 'power']:
        if key in spec:
            data_key = key
            break
    
    if data_key is None:
        st.error(f"Could not find spectrogram data. Found keys: {list(spec.keys())}")
        return None
    
    spectrogram = spec[data_key]
    times_us = times * 1e6
    freqs_mhz = freqs / 1e6
    
    # === FIX: Sxx is ALREADY in dB, don't convert again! ===
    power_db = spectrogram.copy()
    
    # Just ensure no NaN or Inf values
    power_db = np.nan_to_num(power_db, nan=-100, posinf=-100, neginf=-100)
    
    st.write(f"**Spectrogram Data Info:**")
    st.write(f"- Shape: {power_db.shape}")
    st.write(f"- Min: {power_db.min():.2f} dB")
    st.write(f"- Max: {power_db.max():.2f} dB")
    st.write(f"- Mean: {power_db.mean():.2f} dB")
    
    # Create figure
    fig = go.Figure()
    
    # === STEP 1: ADD SPECTROGRAM AS HEATMAP ===
    fig.add_trace(go.Heatmap(
        x=times_us,
        y=freqs_mhz,
        z=power_db,
        colorscale='Viridis',
        colorbar=dict(title="Power (dB)", thickness=15, len=0.7),
        name="Spectrogram",
        hovertemplate="<b>Time: %{x:.2f} µs</b><br><b>Freq: %{y:.3f} MHz</b><br><b>Power: %{z:.2f} dB</b><extra></extra>",
        showscale=True
    ))
    
    # === STEP 2: OVERLAY DISPERSION CURVES ===
    colors_plot = ['red', 'cyan', 'yellow', 'orange', 'lime', 'magenta', 'white', 'purple']
    plotted_modes = 0
    
    for idx, mode in enumerate(modes):
        try:
            is_sym = mode.startswith('S')
            key = 'symmetric' if is_sym else 'antisymmetric'
            
            if key not in dispersion_data:
                continue
            
            df = dispersion_data[key]
            
            col_f = f"{mode} f (kHz)"
            col_v_energy = f"{mode} Energy velocity (m/ms)"
            
            if col_f not in df.columns or col_v_energy not in df.columns:
                continue
            
            f_khz = df[col_f].values
            v_energy = df[col_v_energy].values
            
            # Filter valid velocities
            valid_mask = (v_energy > 0.01) & (~np.isnan(v_energy)) & (~np.isnan(f_khz))
            v_valid = v_energy[valid_mask]
            f_valid = f_khz[valid_mask]
            
            if len(v_valid) == 0:
                continue
            
            # Calculate arrival times: t_arrival = distance / velocity
            t_arrival_us = dist_mm / v_valid
            f_arrival_mhz = f_valid / 1000.0
            
            # Sort by frequency for smooth curve
            sort_idx = np.argsort(f_arrival_mhz)
            t_sorted = t_arrival_us[sort_idx]
            f_sorted = f_arrival_mhz[sort_idx]
            
            color = colors_plot[idx % len(colors_plot)]
            
            # Add dispersion curve
            fig.add_trace(go.Scatter(
                x=t_sorted,
                y=f_sorted,
                mode='lines',
                name=mode,
                line=dict(
                    color=color,
                    width=3,
                    dash='solid'
                ),
                hovertemplate=f"<b>{mode}</b><br>Time: %{{x:.2f}} µs<br>Freq: %{{y:.3f}} MHz<extra></extra>",
                connectgaps=False,
                showlegend=True
            ))
            
            plotted_modes += 1
            
        except Exception as e:
            st.warning(f"Error plotting mode '{mode}': {str(e)}")
            continue
    
    # Set axis limits
    time_max = max_time_us if max_time_us else times_us.max()
    freq_max = max_freq_mhz if max_freq_mhz else freqs_mhz.max()
    
    # === UPDATE LAYOUT WITH INTERACTIVE CONTROLS ===
    fig.update_layout(
        title=f'Guided Wave Propagation - Spectrogram with Dispersion (Distance = {dist_mm} mm)',
        xaxis_title='Time of Arrival (µs)',
        yaxis_title='Frequency (MHz)',
        width=1400,
        height=800,
        hovermode='closest',
        font=dict(size=12),
        showlegend=True,
        legend=dict(
            x=1.02,
            y=1,
            xanchor='left',
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1
        ),
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=False,
            range=[0, time_max]
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=False,
            range=[0, freq_max] if freq_max else None
        ),
        plot_bgcolor='rgba(240, 240, 240, 0.0)'
    )
    
    # Make it fully interactive (no fixed ranges)
    fig.update_xaxes(fixedrange=False)
    fig.update_yaxes(fixedrange=False)
    
    return fig


# ============================================================================
# STREAMLIT PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="Ultrasonic Plotter",
    page_icon="🔊",
    layout="wide"
)

st.title("🔊 Nonlinear Ultrasonic Guided-Wave Plotter (Interactive)")

@st.cache_resource
def load_dispersion_cached(cache_dir):
    """Cache dispersion manager."""
    return DCManager(cache_dir)

# ============================================================================
# SIDEBAR: CONFIGURATION
# ============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.subheader("Dispersion Data")
    
    dc_manager = load_dispersion_cached(CACHE_DIR)
    available = dc_manager.list_available()
    
    if available:
        cfg_name = st.selectbox("Available dispersion configs", available, key="cfg_select")
        
        parts = cfg_name.rsplit('_', 1)
        if len(parts) == 2:
            material_part = parts[0]
            thickness_part = parts[1].replace('p', '.')
            thickness_mm = float(thickness_part)
        else:
            material_part = cfg_name
            thickness_mm = 1.0
        
        if st.button("Load dispersion data", key="load_disp_btn"):
            try:
                st.session_state.dispersion_data = dc_manager.load(material_part, thickness_mm)
                st.session_state.dispersion_loaded = True
                st.success(f"✓ Loaded dispersion: {material_part} {thickness_mm} mm")
            except Exception as e:
                st.error(f"Error loading dispersion: {e}")
    else:
        st.info(f"No *_sym.csv dispersion files found in {dc_manager.cache_dir}")

# ============================================================================
# MAIN CONTENT: TABS
# ============================================================================

tab1, tab2, tab3 = st.tabs(["Upload & Preview", "Plot Data", "Help"])

with tab1:
    st.header("1. Upload CSV File")
    
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file:
        st.session_state.uploaded_file = uploaded_file
        st.success(f"✓ Loaded: {uploaded_file.name}")
        
        with st.expander("📊 Data Preview"):
            df_preview = pd.read_csv(uploaded_file)
            st.dataframe(df_preview.head(20))
        
        st.subheader("Summary Statistics")
        cols = df_preview.columns
        st.write(f"- Total samples: {len(df_preview)}")
        st.write(f"- Columns: {list(cols)}")

with tab2:
    st.header("2. Generate Plots")
    
    if 'uploaded_file' not in st.session_state:
        st.info("👆 Upload a CSV file in the 'Upload & Preview' tab to start plotting")
    else:
        data_proc = DataProcessor(st.session_state.uploaded_file)
        plot_tools = PlotTools()
        
        st.subheader("Select Plot Type")
        
        plot_type = st.radio(
            "Choose plot:",
            [
                "Time-Domain Waveforms", 
                "Spectrogram", 
                "Spectrogram with Dispersion",
                "Harmonic Content", 
                "Histogram", 
                "Scatter Plot", 
                "Box Plot"
            ]
        )
        
        channels = st.multiselect(
            "Select channels to plot",
            data_proc.channels,
            default=data_proc.channels[:1] if data_proc.channels else []
        )
        
        # === Time-Domain Waveforms ===
        if plot_type == "Time-Domain Waveforms":
            if st.button("Generate Plot", key="plot_btn_time"):
                try:
                    fig, ax = plot_tools.plot_time_domain(
                        data_proc,
                        channel_names=channels,
                    )
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating plot: {e}")
        
        # === Spectrogram (plain) ===
        elif plot_type == "Spectrogram":
            if st.button("Generate Plot", key="plot_btn_spec"):
                try:
                    for ch in channels:
                        spec = data_proc.compute_spectrogram(ch)
                        fig, ax = plot_tools.plot_spectrogram(spec)
                        st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating plot: {e}")
        
        # === Spectrogram with Dispersion - INTERACTIVE PLOTLY ===
        elif plot_type == "Spectrogram with Dispersion":
            if 'dispersion_data' not in st.session_state:
                st.error("❌ Please load dispersion data first in the sidebar.")
            else:
                st.info("💡 **Interactive Plot - Hover | Drag | Zoom | Scroll | Double-click to reset | Toggle legend items**")
                
                # === CONTROLS ===
                st.subheader("📊 Plot Controls")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    prop_dist = st.slider(
                        "Distance (mm)",
                        min_value=10, max_value=5000, value=300, step=10,
                        key="prop_dist_slider"
                    )
                
                with col2:
                    max_time = st.slider(
                        "Max Time (µs)",
                        min_value=10, max_value=500, value=200, step=10,
                        key="max_time_slider"
                    )
                
                with col3:
                    max_freq = st.slider(
                        "Max Frequency (MHz)",
                        min_value=0.5, max_value=20.0, value=5.0, step=0.5,
                        key="max_freq_slider"
                    )
                
                with col4:
                    available_modes = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5',
                                      'A0', 'A1', 'A2', 'A3', 'A4']
                    selected_modes = st.multiselect(
                        "Modes",
                        available_modes,
                        default=['S0', 'A0'],
                        key="mode_select"
                    )
                
                if st.button("Generate Interactive Plot", key="plot_btn_spec_disp"):
                    if not channels:
                        st.warning("Please select at least one channel to plot.")
                    else:
                        try:
                            for ch in channels:
                                st.subheader(f"Channel: {ch}")
                                
                                with st.spinner(f"Computing spectrogram for {ch}..."):
                                    spec = data_proc.compute_spectrogram(ch)
                                
                                # Generate interactive Plotly plot
                                fig = plot_spectrogram_with_dispersion_interactive(
                                    spec,
                                    dispersion_data=st.session_state.dispersion_data,
                                    dist_mm=prop_dist,
                                    modes=selected_modes,
                                    max_time_us=max_time,
                                    max_freq_mhz=max_freq
                                )
                                
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)
                                    st.success("✓ Plot generated successfully!")
                                else:
                                    st.error("Failed to generate plot.")
                            
                        except Exception as e:
                            st.error(f"❌ Error generating plot: {e}")
                            import traceback
                            st.write(traceback.format_exc())
        
        # === Other plot types ===
        elif plot_type == "Harmonic Content":
            freq = st.number_input("Fundamental frequency (Hz)", 100000.0, 1000000.0, 500000.0)
            if st.button("Generate Plot", key="plot_btn_harmonic"):
                try:
                    for ch in channels:
                        harmonics = data_proc.compute_harmonics(ch, freq)
                        st.write(f"**{ch} Harmonics:**")
                        for mode, data in harmonics.items():
                            st.write(f"- {mode}: {data['amplitude']:.2e}")
                except Exception as e:
                    st.error(f"Error generating plot: {e}")
        
        elif plot_type == "Histogram":
            bins = st.slider("Number of bins", 5, 100, 20)
            if st.button("Generate Plot", key="plot_btn_hist"):
                try:
                    for ch in channels:
                        data = data_proc.get_channel(ch)
                        fig, ax = plot_tools.plot_histogram(data, bins=bins, title=f"Histogram - {ch}")
                        st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating plot: {e}")
        
        elif plot_type == "Scatter Plot":
            if st.button("Generate Plot", key="plot_btn_scatter"):
                try:
                    if len(channels) >= 2:
                        fig, ax = plot_tools.plot_scatter(
                            data_proc.get_channel(channels[0]),
                            data_proc.get_channel(channels[1]),
                            title=f"{channels[0]} vs {channels[1]}"
                        )
                        st.pyplot(fig)
                    else:
                        st.error("Need at least 2 channels for scatter plot")
                except Exception as e:
                    st.error(f"Error generating plot: {e}")
        
        elif plot_type == "Box Plot":
            if st.button("Generate Plot", key="plot_btn_box"):
                try:
                    data_dict = {ch: data_proc.get_channel(ch) for ch in channels}
                    fig, ax = plot_tools.plot_boxplot(data_dict, title="Box Plot Comparison")
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating plot: {e}")

with tab3:
    st.header("❓ Help & Documentation")
    
    st.subheader("📝 CSV File Format")
    st.code("time,Channel_B,Channel_D\n0.0,0.001,-0.002\n1e-7,0.002,0.001\n...", language="text")
    
    st.subheader("📊 Interactive Features")
    st.write("""
**Plotly Interactive Controls:**
- **Hover**: Move mouse over plot to see exact values at any point
- **Drag**: Click and drag to pan across the plot
- **Scroll**: Use mouse wheel to zoom in/out
- **Double-click**: Reset view to original axis ranges
- **Legend**: Click mode names (S0, A0, etc) to toggle visibility
- **Save**: Click camera icon to download plot as PNG
- **Box/Lasso**: Use toolbar tools to select and zoom regions
""")
    
    st.subheader("🎛️ Axis Scale Controls")
    st.write("""
**Before generating the plot:**
- **Distance Slider**: Set propagation distance (10-5000 mm)
- **Max Time Slider**: Set maximum time display (10-500 µs)
- **Max Frequency Slider**: Set maximum frequency display (0.5-20 MHz)
- **Modes Selector**: Choose which modes to display (S0, A0, S1, etc)

**After plotting:**
- Use Plotly zoom/pan tools to explore interactively
- Double-click to reset to your slider settings
- Adjust sliders and regenerate for different views
""")
    
    st.subheader("📚 Understanding the Plot")
    st.write("""
**X-axis (Time - µs):** Time of arrival = distance / group velocity

**Y-axis (Frequency - MHz):** Frequency component

**Background (Heatmap):** Power spectral density from STFT in dB

**Curves (Overlaid Lines):** Dispersion curves showing arrival pattern
- Red = S0 (Symmetric 0)
- Cyan = A0 (Antisymmetric 0)
- Yellow = S1
- Orange = A1
- etc.

**Interaction Tips:**
1. Zoom in on specific time/frequency region
2. Click legend items to focus on single modes
3. Hover over curves to see exact frequency-time mapping
4. Use controls to compare different propagation distances
""")

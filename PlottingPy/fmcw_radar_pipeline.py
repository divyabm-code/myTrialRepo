import numpy as np
import matplotlib.pyplot as plt

# 1. Radar Configuration
c = 3e8                  # Speed of light (m/s)
f_start = 77e9           # Start frequency (77 GHz automotive radar)
sweep_bw = 4e9           # Sweep bandwidth (4 GHz)
max_range = 200          # Max range (m)
range_res = c / (2 * sweep_bw) # Range resolution (~0.0375m)

# 2. Target Definition
target_range = 90.0      # Target initial distance (m)
target_velocity = 25.0   # Target relative velocity (m/s)

# 3. Waveform Setup
num_chirps = 128         # Number of chirps per frame (Doppler bins)
num_samples = 512        # Number of ADC samples per chirp (Range bins)
t_chirp = 2.5 * 2 * max_range / c # Chirp duration
slope = sweep_bw / t_chirp        # Frequency sweep rate
fs = num_samples / t_chirp        # ADC sampling rate

t = np.linspace(0, t_chirp, num_samples, endpoint=False)
frame_data = np.zeros((num_chirps, num_samples), dtype=complex)

# 4. Raw Signal Generation (Beat Frequency + Phase Shift)
for chirp_idx in range(num_chirps):
    t_frame = chirp_idx * t_chirp
    # Account for target movement across chirps
    current_range = target_range + target_velocity * t_frame
    tau = 2 * current_range / c
    
    # Calculate beat frequency and Doppler phase shift
    beat_freq = slope * tau
    doppler_shift = 2 * target_velocity * f_start / c
    
    # Generate I/Q data
    phase = 2 * np.pi * (beat_freq * t + 0.5 * slope * (t**2)) + (2 * np.pi * doppler_shift * t_frame)
    frame_data[chirp_idx, :] = np.exp(1j * phase)

# 5. 2D FFT Processing (Range-Doppler Matrix)
# 1st FFT across samples (Range)
range_fft = np.fft.fft(frame_data, axis=1)
# 2nd FFT across chirps (Doppler)
rd_matrix = np.fft.fftshift(np.fft.fft(range_fft, axis=0), axes=0)
rd_power = 20 * np.log10(np.abs(rd_matrix) + 1e-6)

# 6. Mapping Axes
ranges = np.linspace(0, (fs * c) / (2 * slope), num_samples)
velocities = np.fft.fftshift(np.fft.fftfreq(num_chirps, d=t_chirp)) * (c / (2 * f_start))

# 7. Visualization
plt.figure(figsize=(10, 6))
plt.imshow(rd_power, extent=[ranges[0], ranges[-1], velocities[0], velocities[-1]], 
           aspect='auto', origin='lower', cmap='jet')
plt.title('2D Range-Doppler FFT Map')
plt.xlabel('Range (meters)')
plt.ylabel('Velocity (m/s)')
plt.colorbar(label='Power (dB)')
plt.xlim(0, max_range)
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

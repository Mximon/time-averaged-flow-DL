import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

L_OBS = 0.017
X_UP = 5.0 * L_OBS
X_DOWN = 15.0 * L_OBS
DOMAIN_LENGTH = X_UP + L_OBS + X_DOWN
L_CHAR = 0.01
NU = 1.5e-5

DATA_PATTERN = "data_U_*/postProcessing/forceCoeffs1/0/coefficient.dat"


def read_openfoam_coeffs(filepath):
    """Safely parses OpenFOAM coefficient.dat files, handling commented headers."""
    with open(filepath, "r") as f:
        lines = f.readlines()

    # Extract column names from the last commented line
    header_line = [l for l in lines if l.startswith("#")][-1]
    cols = header_line.replace("#", "").split()

    # Load raw numbers, ignoring all comment lines
    data = np.loadtxt(filepath, comments="#")

    # If standard 0-column format, ensure it matches
    df = pd.DataFrame(data, columns=cols)
    return df


def plot_time_and_spectrum(u, Re, t, cl, cd, freqs, fft_cl, fft_cd):
    """Generates a 3-row column plot for Cl, Cd, and their frequency spectrums."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10))  # noqa: RUF059

    ax1.plot(t, cl, color="#1f77b4", linewidth=1.5)
    ax1.set_ylabel("Lift Coefficient ($C_l$)", fontsize=12)
    ax1.set_title(f"Flow Characteristics for U={u} (Re={Re:.0f})", fontsize=14)
    ax1.grid(True, alpha=0.6)

    ax2.plot(t, cd, color="#d62728", linewidth=1.5)
    ax2.set_ylabel("Drag Coefficient ($C_d$)", fontsize=12)
    ax2.set_xlabel("Time (s)", fontsize=12)
    ax2.grid(True, alpha=0.6)

    ax3.plot(freqs, fft_cl, color="#1f77b4", label="$C_l$ Spectrum", linewidth=1.5)
    ax3.plot(
        freqs, fft_cd, color="#d62728", label="$C_d$ Spectrum", linewidth=1.5, alpha=0.7
    )
    ax3.set_ylabel("FFT Magnitude", fontsize=12)
    ax3.set_xlabel("Frequency (Hz)", fontsize=12)

    max_freq = freqs[np.argmax(fft_cl[1:]) + 1] * 5 if len(freqs) > 1 else 10
    ax3.set_xlim(0, max_freq)

    ax3.legend(loc="upper right")
    ax3.grid(True, alpha=0.6)

    plt.tight_layout()
    filename = f"coeffs_and_fft_U_{u:.5f}.png"
    plt.savefig(os.path.join("Figures", filename), dpi=300)
    plt.close()
    print(f"  -> Plot saved as '{filename}'")


def analyze_vortex_shedding():
    os.makedirs("Figures", exist_ok=True)
    pattern = re.compile(r"^data_U_(\d+\.?\d*)$")
    cases = []

    for entry in os.listdir(os.path.join(os.getcwd(), "..", "rawData2")):
        match = pattern.match(entry)
        full_path = os.path.join(os.getcwd(), "..", "rawData2", entry)
        if match and os.path.isdir(full_path):
            cases.append((float(match.group(1)), full_path))

    cases.sort(key=lambda x: x[0])

    if not cases:
        raise FileNotFoundError(
            "Aucun répertoire 'data_U_*' trouvé dans le dossier courant."
        )

    results = []

    for u, case_dir in cases:
        file_path = os.path.join(
            case_dir, "postProcessing", "forceCoeffs1", "0", "coefficient.dat"
        )

        Re = (u * L_CHAR) / NU
        t_ft = DOMAIN_LENGTH / u

        if Re < 80:
            n_stabilize, n_average = 4.0, 2.0
        elif Re < 500:
            n_stabilize, n_average = 8.0, 12.0
        else:
            n_stabilize, n_average = 10.0, 15.0

        start_averaging = round(n_stabilize * t_ft, 4)
        end_time = round((n_stabilize + n_average) * t_ft, 4)

        df = read_openfoam_coeffs(file_path)

        time_col = "Time" if "Time" in df.columns else df.columns[0]

        df_filtered = df[(df[time_col] >= start_averaging) & (df[time_col] <= end_time)]

        if df_filtered.empty:
            print(
                f"Warning: No data left for U={u} after filtering (Start: {start_averaging}s)."
            )
            continue

        t = df_filtered[time_col].values
        cl = df_filtered["Cl"].values
        cd = df_filtered["Cd"].values

        mean_cd = np.mean(cd)
        mean_cl = np.mean(cl)

        # interpolate to uniform grid before FFT.
        num_steps = len(t)
        t_uniform, dt_uniform = np.linspace(t[0], t[-1], num=num_steps, retstep=True)

        # Added bounds_error=False to ignore microscopic floating-point rounding at the edges
        cl_uniform = interp1d(
            t, cl, kind="cubic", bounds_error=False, fill_value="extrapolate"
        )(t_uniform)
        cd_uniform = interp1d(
            t, cd, kind="cubic", bounds_error=False, fill_value="extrapolate"
        )(t_uniform)

        cl_centered = cl_uniform - np.mean(cl_uniform)
        cd_centered = cd_uniform - np.mean(cd_uniform)

        n = len(cl_centered)
        freqs = np.fft.rfftfreq(n, d=dt_uniform)
        fft_mag_cl = np.abs(np.fft.rfft(cl_centered))
        fft_mag_cd = np.abs(np.fft.rfft(cd_centered))

        prominence = 1
        alpha = 0.5
        if Re > 550:
            prominence = 10
            alpha = 0.4
        if Re > 2000:
            alpha = 0.6
        peaks, _ = find_peaks(fft_mag_cl, prominence=prominence)

        if len(peaks) > 0:
            max_peak_mag = np.max(fft_mag_cl[peaks])

            threshold = alpha * max_peak_mag

            valid_peaks = [p for p in peaks if fft_mag_cl[p] >= threshold]
            # print(f"{u:.4f} - valid peaks: {valid_peaks}")

            if valid_peaks:
                dominant_idx = valid_peaks[0]
            else:
                dominant_idx = peaks[0]
        else:
            dominant_idx = np.argmax(fft_mag_cl[1:]) + 1

        f_shedding = freqs[dominant_idx]
        strouhal = (f_shedding * L_CHAR) / u

        results.append(
            {
                "Velocity_U": round(u, 5),
                "Reynolds": round(Re, 5),
                "Start_Time": round(start_averaging, 5),
                "End_Time": round(end_time, 5),
                "Mean_Cd": round(mean_cd, 5),
                "Mean_Cl": round(mean_cl, 5),
                "Shedding_Freq_Hz": round(f_shedding, 5),
                "Strouhal_Number": round(strouhal, 5),
            }
        )

        print(
            f"Processed U={u:.4f} | Re={Re:.0f} | Freq={f_shedding:.3f} Hz | St={strouhal:.3f} | Cd={mean_cd:.3f} | Cl={mean_cl:.3f}"
        )

        plot_time_and_spectrum(u, Re, t, cl, cd, freqs, fft_mag_cl, fft_mag_cd)
    df_results = (
        pd.DataFrame(results).sort_values(by="Velocity_U").reset_index(drop=True)
    )
    df_results.to_csv(
        "sim_summary.csv",
        index=False,
    )
    print("\nAnalysis complete. Results saved to sim_summary.csv.")

    return df_results


if __name__ == "__main__":
    df_summary = analyze_vortex_shedding()

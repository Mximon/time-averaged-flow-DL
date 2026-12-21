import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# SAMPLING PARAMETERS
# ==========================================
NEW_SAMPLES_PER_BATCH = 12
L_OBS = 0.017
X_UP = 5.0 * L_OBS
X_DOWN = 15.0 * L_OBS
DOMAIN_LENGTH = X_UP + L_OBS + X_DOWN
L_CHAR = 0.01
NU = 1.5e-5


def set_publication_style():
    """Configures clean, publication-ready matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 16,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_number_vs_reynolds(df, number, labely, savepath):
    """Plots the Strouhal number (adimensional frequency) across the Reynolds range."""
    plt.figure(figsize=(8, 6))

    plt.plot(
        df["Reynolds"],
        df[number],
        marker="o",
        linestyle="-",
        color="#1f77b4",
        linewidth=2,
        markersize=8,
    )

    plt.xlabel("Reynolds number (Re)", fontsize=14)
    plt.ylabel(labely, fontsize=14)
    # plt.title("Adimensional Frequency (Strouhal) vs. Reynolds Number", fontsize=14)

    plt.grid(True, which="major", linestyle="-", alpha=0.6)
    plt.grid(True, which="minor", linestyle="--", alpha=0.3)
    plt.minorticks_on()

    plt.tight_layout()
    plt.savefig(savepath, dpi=300)
    # plt.show()


def generate_adaptive_samples():
    df = pd.read_csv("sim_summary.csv")
    df = df.sort_values("Reynolds").reset_index(drop=True)

    plot_number_vs_reynolds(
        df, "Mean_Cd", "Mean Drag Coefficient ($C_d$)", "Cd_vs_Reynolds.pdf"
    )
    plot_number_vs_reynolds(
        df, "Strouhal_Number", "Strouhal number ($St$)", "Strouhal_vs_Reynolds.pdf"
    )

    # Compute the gradient of Mean_Cd w.r.t Reynolds number
    dCd = np.abs(df["Mean_Cd"].diff().shift(-1))
    dRe = df["Reynolds"].diff().shift(-1)

    df["dCd_dRe"] = dCd / dRe

    df_intervals = df.dropna(subset=["dCd_dRe"]).copy()

    df_intervals = df_intervals.sort_values("dCd_dRe", ascending=False)

    new_simulations = []

    for idx, row in df_intervals.head(NEW_SAMPLES_PER_BATCH).iterrows():
        re_left = row["Reynolds"]

        next_idx = df[df["Reynolds"] == re_left].index[0] + 1
        re_right = df.iloc[next_idx]["Reynolds"]

        new_re = (re_left + re_right) / 2.0

        new_u = (new_re * NU) / L_CHAR

        new_simulations.append(
            {
                "Target_Reynolds": new_re,
                "Inlet_Velocity_U": new_u,
                "Interval_Gradient": row["dCd_dRe"],
                "Bounds": f"[{re_left:.1f} - {re_right:.1f}]",
            }
        )

    df_new_samples = (
        pd.DataFrame(new_simulations)
        .sort_values("Target_Reynolds")
        .reset_index(drop=True)
    )

    print(f"--- NEXT BATCH OF {NEW_SAMPLES_PER_BATCH} SIMULATIONS ---")
    print(df_new_samples.to_string(index=False))

    return df_new_samples


if __name__ == "__main__":
    generate_adaptive_samples()

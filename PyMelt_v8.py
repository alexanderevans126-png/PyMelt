# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 11:19:15 2026

@author: ALE
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path
from datetime import datetime
import json
import traceback
from scipy.special import expit


# ============================================================
# USER INPUTS — EDIT THIS SECTION ONLY
# ============================================================

WORKING_DIRECTORY = str(Path.home())

# Working directory is applied by the GUI when analysis starts.

# Single wide-format CSV input. Expected paired columns:
# Cell1Temp, Cell1Abs, Cell2Temp, Cell2Abs, ... CellNTemp, CellNAbs
INPUT_CSV = ""
INPUT_FOLDER = WORKING_DIRECTORY  # retained for compatibility with older helper code
OUTPUT_FOLDER = Path(WORKING_DIRECTORY) / ""


# ------------------------------------------------------------
# File naming
# ------------------------------------------------------------

# The script expects files like:
#     experimentName-cell1.txt or experimentName-cell1.csv
#     experimentName-cell2.txt or experimentName-cell2.csv
#     ...
#
# Example:
#     EXPERIMENT_NAME = "GC Control Melt 03"
# looks for:
#     GC Control Melt 03-Cell1.txt / .csv
#     GC Control Melt 03-Cell2.txt / .csv
#
# Note: the script is case-flexible for Cell/cell in filenames.
EXPERIMENT_NAME = ""

INPUT_FOLDER = "."

# The fitting part uses CSV files.
# If CONVERT_TXT_TO_CSV_FIRST = False, .txt files will be converted to .csv first.
FILE_EXTENSION = ".csv"

CELLS_TO_ANALYZE = [1, 2, 3, 4, 5, 6, 7]

TEMP_COL = "temperature_C"
ABSORBANCE_COL = "absorbance"

CONVERT_TXT_TO_CSV_FIRST = True

# ------------------------------------------------------------
# Model type
# ------------------------------------------------------------

# Choose one:
#     "hairpin"
#     "self_complementary"
#     "nonself_complementary"
MODEL_TYPE = "hairpin"

# ------------------------------------------------------------
# Sequence settings
# ------------------------------------------------------------

# Main sequence:
#     hairpin: hairpin strand
#     self_complementary: self-complementary strand
#     nonself_complementary: strand 1
SEQUENCE_1 = "" #"GGACGCAAGTCC"

# Second sequence:
#     only required for MODEL_TYPE = "nonself_complementary"
#     ignored for hairpin and self_complementary
SEQUENCE_2 = None
# Example:
# SEQUENCE_2 = "GGACTTGCGTCC"

MOLECULE_TYPE = "DNA"  # "DNA" or "RNA"
PATH_LENGTH_CM = 1.0

# ------------------------------------------------------------
# Fitting/output settings
# ------------------------------------------------------------

RMSE_CUTOFF = 0.001
RMSE_WARNING_STATUS = "fit_success: RMSE > 0.001"


def fit_status(rmse):
    return RMSE_WARNING_STATUS if rmse > RMSE_CUTOFF else "fit_success"


BASELINE_POINTS = 10

FIT_TEMP_STEP_C = 0.1

# Optional temperature range used for fitting. None = use the full data range.
FIT_TEMP_MIN_C = None
FIT_TEMP_MAX_C = None
# Optional sample-specific limits populated by the GUI: {cell: (min_C, max_C)}
CELL_FIT_RANGES = {}

TRANSITION_TEMP_MIN_C = None
TRANSITION_TEMP_MAX_C = None
# Example:
# TRANSITION_TEMP_MIN_C = 40
# TRANSITION_TEMP_MAX_C = 80

MAKE_FIT_PLOTS = True
MAKE_RESIDUAL_PLOTS = True
MAKE_BLANK_SUBTRACTION_PLOTS = True

OUTPUT_FOLDER = "PublicDisplay"
COMBINED_SUMMARY_CSV = "ALL_cells_general_NA_fit_summary.csv"

# ------------------------------------------------------------
# Concentration settings
# ------------------------------------------------------------

# For hairpins, concentration is ignored automatically.
# For duplexes, concentration is calculated from each cell's final absorbance.
USE_END_ABSORBANCE_FOR_EACH_CELL = True

# If blank subtraction is enabled, choose whether concentration should be
# calculated from raw final absorbance or blank-subtracted final absorbance.
#
# Usually False if concentration was measured from raw absorbance.
USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION = True

# Optional manual fallback concentration.
# Used only if CALCULATE_CONCENTRATION_FROM_ABSORBANCE is False.
MANUAL_TOTAL_STRAND_CONCENTRATION_M = None

# Automatically decide whether concentration is needed.
CONCENTRATION_REQUIRED = MODEL_TYPE.lower() in [
    "self_complementary",
    "nonself_complementary",
]

# Automatically decide whether to calculate concentration from absorbance.
# Hairpin: False
# Duplexes: True
CALCULATE_CONCENTRATION_FROM_ABSORBANCE = CONCENTRATION_REQUIRED

# ------------------------------------------------------------
# Blank subtraction
# ------------------------------------------------------------

USE_BLANK_SUBTRACTION = True
BLANK_CELL = 8

# ------------------------------------------------------------
# Initial guesses
# ------------------------------------------------------------

# Use negative values if dH and dS describe FORMATION:
#
#     hairpin: unfolded -> folded
#     duplex: separated strands -> duplex
INITIAL_DH_KCAL = -50.0
INITIAL_DS_CAL = -150.0

# ------------------------------------------------------------
# Bounds
# ------------------------------------------------------------

# These assume formation parameters are negative.
DH_LOWER_KCAL = -300.0
DH_UPPER_KCAL = -1.0

DS_LOWER_CAL = -1000.0
DS_UPPER_CAL = -1.0

# Baseline bounds are intentionally broad.
LOW_BASELINE_INTERCEPT_LOWER = -10.0
LOW_BASELINE_INTERCEPT_UPPER = 10.0

LOW_BASELINE_SLOPE_LOWER = -0.1
LOW_BASELINE_SLOPE_UPPER = 0.1

HIGH_BASELINE_INTERCEPT_LOWER = -10.0
HIGH_BASELINE_INTERCEPT_UPPER = 10.0

HIGH_BASELINE_SLOPE_LOWER = -0.1
HIGH_BASELINE_SLOPE_UPPER = 0.1

# ------------------------------------------------------------
# van't Hoff plot settings
# ------------------------------------------------------------

# Automatically false for hairpin, true for duplex models.
MAKE_VANT_HOFF_PLOT = MODEL_TYPE.lower() != "hairpin"

VANT_HOFF_OUTPUT_CSV = "vant_hoff_1_over_Tm_vs_lnCt_results.csv"
VANT_HOFF_PLOT_PNG = "vant_hoff_1_over_Tm_vs_lnCt_plot.png"
VANT_HOFF_POINTS_CSV = "vant_hoff_1_over_Tm_vs_lnCt_points.csv"

# ============================================================
# END USER INPUTS
# ============================================================


R_KCAL = 0.00198720425864083  # kcal/mol/K
R_CAL = 1.98720425864083      # cal/mol/K
REFERENCE_TM_CONCENTRATION_M = 1.0e-4 #M

# ============================================================
# TXT to CSV conversion
# ============================================================

def convert_txt_file_to_csv(txt_path, output_csv_path=None):
    """
    Convert one raw melt .txt file into a .csv file with columns:

        temperature_C, absorbance

    Assumes the .txt file contains two numeric columns:
        temperature absorbance

    Handles comma, tab, or whitespace separated files.
    Skips non-numeric/header lines automatically.
    """
    txt_path = Path(txt_path)

    if output_csv_path is None:
        output_csv_path = txt_path.with_suffix(".csv")
    else:
        output_csv_path = Path(output_csv_path)

    rows = []

    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            cleaned = line.replace(",", " ").replace("\t", " ")
            parts = cleaned.split()

            if len(parts) < 2:
                continue

            try:
                temperature = float(parts[0])
                absorbance = float(parts[1])
            except ValueError:
                continue

            rows.append([temperature, absorbance])

    if not rows:
        raise ValueError(f"No numeric temperature/absorbance rows found in {txt_path}")

    df = pd.DataFrame(rows, columns=[TEMP_COL, ABSORBANCE_COL])
    df.to_csv(output_csv_path, index=False)

    return output_csv_path


def convert_all_txt_files_to_csv(input_folder=None):
    """
    Convert all .txt files in input_folder to .csv files.
    """
    if input_folder is None:
        input_folder = INPUT_FOLDER

    input_folder = Path(input_folder)
    txt_files = sorted(input_folder.glob("*.txt"))

    if not txt_files:
        print(f"No .txt files found in: {input_folder}")
        return []

    converted_files = []

    print("\nConverting .txt files to .csv...\n")

    for txt_file in txt_files:
        try:
            csv_file = convert_txt_file_to_csv(txt_file)
            converted_files.append(csv_file)
            print(f"  Converted: {txt_file.name} -> {csv_file.name}")

        except Exception as e:
            print(f"  ERROR converting {txt_file.name}: {e}")

    print("\nTXT to CSV conversion complete.\n")

    return converted_files


# ============================================================
# Extinction coefficient and concentration helpers
# ============================================================

NN_DNA = {
    "AA": 13650, "TT": 8610,
    "AT": 11420, "TA": 11780,
    "CA": 10670, "TG": 9700,
    "GT": 10220, "AC": 10670,
    "CT": 7600, "AG": 12790,
    "GA": 12920, "TC": 8150,
    "CG": 9390, "GC": 9190,
    "GG": 11430, "CC": 7520,
}

NN_RNA = {
    "AA": 13650, "UU": 10110,
    "AU": 12140, "UA": 12520,
    "CA": 10670, "UG": 10400,
    "GU": 10960, "AC": 10670,
    "CU": 8370, "AG": 12790,
    "GA": 12920, "UC": 8900,
    "CG": 9390, "GC": 9190,
    "GG": 11430, "CC": 7520,
}

BASES = {
    "A": 15340,
    "C": 7600,
    "G": 12160,
    "T": 8700,
    "U": 10210,
}


def clean_sequence(seq):
    """
    Clean a DNA/RNA sequence string.
    """
    if seq is None:
        return None

    return (
        seq.upper()
        .replace(" ", "")
        .replace("\n", "")
        .replace("\r", "")
        .replace("5'", "")
        .replace("3'", "")
        .replace("-", "")
    )


def validate_model_and_sequences():
    """
    Check MODEL_TYPE and sequence inputs.

    SEQUENCE_2 is required only for nonself_complementary.
    """
    model = MODEL_TYPE.lower()

    if model not in ["hairpin", "self_complementary", "nonself_complementary"]:
        raise ValueError(
            "MODEL_TYPE must be 'hairpin', 'self_complementary', "
            "or 'nonself_complementary'."
        )

    seq1 = clean_sequence(SEQUENCE_1)
    seq2 = clean_sequence(SEQUENCE_2)

    if seq1 is None or len(seq1) == 0:
        raise ValueError("SEQUENCE_1 is required for all model types.")

    if model == "nonself_complementary":
        if seq2 is None or len(seq2) == 0:
            raise ValueError(
                "SEQUENCE_2 is required when "
                "MODEL_TYPE = 'nonself_complementary'."
            )

    return seq1, seq2


def epsilon_nn(seq, molecule="DNA"):
    """
    Calculate nearest-neighbor extinction coefficient at 260 nm.

    Formula:
        epsilon = 2 * sum(dinucleotide epsilons) - sum(internal base epsilons)

    Returns:
        epsilon in M^-1 cm^-1
    """
    seq = clean_sequence(seq)

    if seq is None or len(seq) == 0:
        raise ValueError("Empty sequence.")

    molecule = molecule.upper()

    if molecule == "DNA":
        NN = NN_DNA
    elif molecule == "RNA":
        NN = NN_RNA
    else:
        raise ValueError("MOLECULE_TYPE must be 'DNA' or 'RNA'.")

    if len(seq) == 1:
        if seq not in BASES:
            raise ValueError(f"Unknown base '{seq}'.")
        return BASES[seq]

    dimer_sum = 0

    for i in range(len(seq) - 1):
        dimer = seq[i:i + 2]

        if dimer not in NN:
            raise ValueError(
                f"Unknown dimer '{dimer}' for {molecule}. "
                f"Check sequence and MOLECULE_TYPE."
            )

        dimer_sum += NN[dimer]

    internal_sum = 0

    for base in seq[1:-1]:
        if base not in BASES:
            raise ValueError(
                f"Unknown base '{base}'. "
                f"Check sequence and MOLECULE_TYPE."
            )

        internal_sum += BASES[base]

    epsilon = 2 * dimer_sum - internal_sum

    return epsilon


def get_extinction_info_for_model():
    """
    Use MODEL_TYPE to automatically choose extinction coefficient logic.

    hairpin:
        sequence_1 only
        epsilon_total = epsilon_1
        concentration not used

    self_complementary:
        sequence_1 only
        epsilon_total = epsilon_1
        Ct = A / (epsilon_1 * pathlength)

    nonself_complementary:
        sequence_1 + sequence_2
        epsilon_total = epsilon_1 + epsilon_2
        Ct = 2 * A / [(epsilon_1 + epsilon_2) * pathlength]
    """
    model = MODEL_TYPE.lower()

    seq1, seq2 = validate_model_and_sequences()

    eps1 = epsilon_nn(seq1, molecule=MOLECULE_TYPE)

    if model in ["hairpin", "self_complementary"]:
        return {
            "model_type": model,
            "sequence_1": seq1,
            "sequence_2": "",
            "epsilon_1": eps1,
            "epsilon_2": np.nan,
            "epsilon_total": eps1,
        }

    if model == "nonself_complementary":
        eps2 = epsilon_nn(seq2, molecule=MOLECULE_TYPE)

        return {
            "model_type": model,
            "sequence_1": seq1,
            "sequence_2": seq2,
            "epsilon_1": eps1,
            "epsilon_2": eps2,
            "epsilon_total": eps1 + eps2,
        }

    raise ValueError("Unknown MODEL_TYPE.")


def concentration_from_absorbance(absorbance, epsilon, path_length_cm=1.0):
    """
    Beer-Lambert law:

        A = epsilon * c * l

    so:

        c = A / (epsilon * l)

    Returns concentration in molar.
    """
    if epsilon <= 0:
        raise ValueError("Extinction coefficient must be positive.")

    if path_length_cm <= 0:
        raise ValueError("Path length must be positive.")

    return absorbance / (epsilon * path_length_cm)


def total_strand_concentration_from_absorbance(concentration_absorbance):
    """
    Automatically calculate total strand concentration Ct based on MODEL_TYPE.

    hairpin:
        returns None

    self_complementary:
        Ct = A / (epsilon_1 * pathlength)

    nonself_complementary:
        For equimolar strands:
            epsilon_total = epsilon_1 + epsilon_2
            C_pair = A / (epsilon_total * pathlength)
            Ct = [strand 1] + [strand 2] = 2*C_pair

        Therefore:
            Ct = 2*A / [(epsilon_1 + epsilon_2)*pathlength]
    """
    model = MODEL_TYPE.lower()

    if model == "hairpin":
        return None

    info = get_extinction_info_for_model()
    epsilon_total = info["epsilon_total"]

    if concentration_absorbance is None:
        raise ValueError("concentration_absorbance cannot be None for duplex models.")

    concentration_absorbance = float(concentration_absorbance)

    if model == "self_complementary":
        Ct_M = concentration_from_absorbance(
            absorbance=concentration_absorbance,
            epsilon=epsilon_total,
            path_length_cm=PATH_LENGTH_CM,
        )

        return Ct_M

    if model == "nonself_complementary":
        C_pair_M = concentration_from_absorbance(
            absorbance=concentration_absorbance,
            epsilon=epsilon_total,
            path_length_cm=PATH_LENGTH_CM,
        )

        Ct_M = 2.0 * C_pair_M

        return Ct_M

    raise ValueError("Unknown MODEL_TYPE.")


def get_total_strand_concentration_M(concentration_absorbance=None):
    """
    Return total strand concentration for the selected model.

    hairpin:
        returns None

    duplexes:
        calculates concentration from absorbance by default
        or uses manual concentration if configured.
    """
    model = MODEL_TYPE.lower()

    if model == "hairpin":
        return None

    if CALCULATE_CONCENTRATION_FROM_ABSORBANCE:
        if concentration_absorbance is None:
            raise ValueError(
                "concentration_absorbance is required for duplex models "
                "when CALCULATE_CONCENTRATION_FROM_ABSORBANCE = True."
            )

        return total_strand_concentration_from_absorbance(
            concentration_absorbance=concentration_absorbance
        )

    if MANUAL_TOTAL_STRAND_CONCENTRATION_M is None:
        raise ValueError(
            "MANUAL_TOTAL_STRAND_CONCENTRATION_M must be provided if "
            "CALCULATE_CONCENTRATION_FROM_ABSORBANCE = False."
        )

    return MANUAL_TOTAL_STRAND_CONCENTRATION_M


# ============================================================
# Thermodynamic model
# ============================================================

def delta_g_kcal(T_K, dH_kcal, dS_cal):
    """
    ΔG(T) = ΔH - TΔS

    dH_kcal: kcal/mol
    dS_cal: cal/mol/K
    T_K: Kelvin

    Returns ΔG in kcal/mol.
    """
    return dH_kcal - T_K * (dS_cal / 1000.0)


def equilibrium_constant_formation(T_C, dH_kcal, dS_cal):
    """
    Formation equilibrium constant:

        K = exp(-ΔG/RT)

    where ΔG is for formation:
        hairpin: unfolded -> folded
        duplex: separated strands -> duplex
    """
    T_K = T_C + 273.15
    dG = delta_g_kcal(T_K, dH_kcal, dS_cal)

    # Clip exponent to prevent floating-point overflow during difficult fits.
    K = np.exp(np.clip(-dG / (R_KCAL * T_K), -600.0, 600.0))

    return K


def theta_hairpin(T_C, dH_kcal, dS_cal):
    """
    Unimolecular hairpin:

        unfolded <-> folded

    K = [folded] / [unfolded]

    theta = fraction folded = K / (1 + K)
    """
    T_K = np.asarray(T_C, dtype=float) + 273.15
    log_K = -delta_g_kcal(T_K, dH_kcal, dS_cal) / (R_KCAL * T_K)
    theta = expit(log_K)

    return theta


def theta_nonself_complementary(T_C, dH_kcal, dS_cal, Ct_M):
    """
    Non-self-complementary duplex:

        A + B <-> AB

    Assumes equimolar A and B.

    Ct_M is total strand concentration:
        Ct = [A]total + [B]total

    theta = fraction of strands in duplex.

    Relationship:
        K = 2theta / [Ct(1-theta)^2]
    """
    K = equilibrium_constant_formation(T_C, dH_kcal, dS_cal)

    a = K * Ct_M

    # Rationalized expression avoids catastrophic cancellation at small a.
    theta = a / (a + 1.0 + np.sqrt(2.0 * a + 1.0))

    return theta


def theta_self_complementary(T_C, dH_kcal, dS_cal, Ct_M):
    """
    Self-complementary duplex:

        A + A <-> A2

    Ct_M is total strand concentration of A.

    theta = fraction of strands in duplex.

    Relationship:
        K = theta / [2 Ct (1-theta)^2]

    Uses an algebraically equivalent form of the quadratic
    solution that is numerically stable when K*Ct is small.
    """

    K = equilibrium_constant_formation(
        T_C,
        dH_kcal,
        dS_cal,
    )

    a = 2.0 * K * Ct_M

    theta = np.where(
        a > 0,
        (2.0 * a) / (
            2.0 * a
            + 1.0
            + np.sqrt(4.0 * a + 1.0)
        ),
        0.0,
    )

    return theta


def theta_model(T_C, dH_kcal, dS_cal, Ct_M=None):
    """
    Dispatch function for model-specific fraction folded/duplexed.

    Ct_M is ignored for hairpins and required for duplexes.
    """
    model = MODEL_TYPE.lower()

    if model == "hairpin":
        return theta_hairpin(T_C, dH_kcal, dS_cal)

    if Ct_M is None:
        raise ValueError("Ct_M is required for duplex models.")

    if model == "nonself_complementary":
        return theta_nonself_complementary(
            T_C,
            dH_kcal,
            dS_cal,
            Ct_M,
        )

    if model == "self_complementary":
        return theta_self_complementary(
            T_C,
            dH_kcal,
            dS_cal,
            Ct_M,
        )

    raise ValueError(
        "MODEL_TYPE must be 'hairpin', 'self_complementary', "
        "or 'nonself_complementary'."
    )


def dG37_from_dH_dS(dH_kcal, dS_cal):
    """
    Calculate ΔG at 37 °C.
    """
    T37_K = 310.15
    return delta_g_kcal(T37_K, dH_kcal, dS_cal)


def predicted_tm_C(dH_kcal, dS_cal, Ct_M=None):
    """
    Model-specific Tm.

    Hairpin:
        Tm = dH / dS

    Non-self-complementary:
        Tm = dH / [dS + R ln(Ct/4)]

    Self-complementary:
        Tm = dH / [dS + R ln(Ct)]

    dH is converted to cal/mol to match dS.
    """
    model = MODEL_TYPE.lower()
    dH_cal = dH_kcal * 1000.0

    if model == "hairpin":
        Tm_K = dH_cal / dS_cal

    elif model == "nonself_complementary":
        if Ct_M is None:
            raise ValueError("Ct_M required for nonself_complementary Tm.")
        Tm_K = dH_cal / (dS_cal + R_CAL * np.log(Ct_M / 4.0))

    elif model == "self_complementary":
        if Ct_M is None:
            raise ValueError("Ct_M required for self_complementary Tm.")
        Tm_K = dH_cal / (dS_cal + R_CAL * np.log(Ct_M))

    else:
        raise ValueError(
            "MODEL_TYPE must be 'hairpin', 'self_complementary', "
            "or 'nonself_complementary'."
        )

    return Tm_K - 273.15

def predicted_tm_at_reference_C(dH_kcal, dS_cal, reference_Ct_M=REFERENCE_TM_CONCENTRATION_M):
    """
    Calculate the standardized reported Tm at REFERENCE_TM_CONCENTRATION_M.

    For hairpins:
        Tm_ref = dH / dS
        concentration is ignored.

    For self-complementary duplexes:
        Tm_ref = dH / [dS + R ln(Cref)]

    For non-self-complementary duplexes:
        Tm_ref = dH / [dS + R ln(Cref/4)]

    dH is converted to cal/mol to match dS.
    Returns Tm in Celsius.
    """
    model = MODEL_TYPE.lower()

    if model == "hairpin":
        return predicted_tm_C(dH_kcal, dS_cal, Ct_M=None)

    if reference_Ct_M is None or reference_Ct_M <= 0:
        raise ValueError("REFERENCE_TM_CONCENTRATION_M must be positive for duplex models.")

    return predicted_tm_C(dH_kcal, dS_cal, Ct_M=reference_Ct_M)

# ============================================================
# Full absorbance model
# ============================================================

def make_full_absorbance_model_for_cell(Ct_M=None):
    """
    Create a model function for curve_fit that knows this cell's concentration.

    curve_fit expects:
        model(T, fitted_parameter_1, fitted_parameter_2, ...)

    Ct_M is fixed for that cell, not fitted.
    """
    def model(
        T_C,
        dH_kcal,
        dS_cal,
        low_intercept,
        low_slope,
        high_intercept,
        high_slope,
    ):
        theta = theta_model(T_C, dH_kcal, dS_cal, Ct_M=Ct_M)

        A_low = low_intercept + low_slope * T_C
        A_high = high_intercept + high_slope * T_C

        A_pred = theta * A_low + (1.0 - theta) * A_high

        return A_pred

    return model


# ============================================================
# Initial guesses and bounds
# ============================================================

def estimate_initial_baselines(T_C, absorbance, n_points):
    """
    Estimate initial low- and high-temperature baselines.
    """
    if len(T_C) < 2 * n_points:
        raise ValueError(
            f"Not enough data points for BASELINE_POINTS={n_points}. "
            f"Decrease BASELINE_POINTS or check your input data."
        )

    order = np.argsort(T_C)
    T_sorted = T_C[order]
    A_sorted = absorbance[order]

    low_T = T_sorted[:n_points]
    low_A = A_sorted[:n_points]

    high_T = T_sorted[-n_points:]
    high_A = A_sorted[-n_points:]

    # Repeated temperature readings can make the baseline regression singular.
    if np.ptp(low_T) < 1e-9 or np.ptp(high_T) < 1e-9:
        raise ValueError("Too few distinct temperatures near an endpoint for baseline estimation.")
    low_slope, low_intercept = np.polyfit(low_T, low_A, 1)
    high_slope, high_intercept = np.polyfit(high_T, high_A, 1)

    return low_intercept, low_slope, high_intercept, high_slope


'''def make_initial_guess(T_C, absorbance):
    """
    Parameter order:
        dH_kcal,
        dS_cal,
        low_intercept,
        low_slope,
        high_intercept,
        high_slope
    """
    low_i, low_s, high_i, high_s = estimate_initial_baselines(
        T_C,
        absorbance,
        n_points=BASELINE_POINTS,
    )

    p0 = [
        INITIAL_DH_KCAL,
        INITIAL_DS_CAL,
        low_i,
        low_s,
        high_i,
        high_s,
    ]

    return p0
'''
def make_initial_guess(T_C, absorbance, Ct_M=None):
    """
    Parameter order:
        dH_kcal,
        dS_cal,
        low_intercept,
        low_slope,
        high_intercept,
        high_slope
    
    For duplex models, estimate an initial Tm directly from the
    absorbance curve and use the cell-specific concentration to
    calculate an initial dS.
    
    Hairpin behavior is left unchanged.
    """

    low_i, low_s, high_i, high_s = estimate_initial_baselines(
        T_C,
        absorbance,
        n_points=BASELINE_POINTS,
    )

    # Default behavior used by the existing hairpin and
    # self-complementary fits.
    dH_initial = INITIAL_DH_KCAL
    dS_initial = INITIAL_DS_CAL

    # --------------------------------------------------------
    # Special initialization for duplex models
    # --------------------------------------------------------
    model = MODEL_TYPE.lower()
    
    if model in ["self_complementary", "nonself_complementary"]:
    
        if Ct_M is None or Ct_M <= 0:
            raise ValueError(
                f"A positive Ct_M is required to initialize the "
                f"{model} fit."
            )
    
        T_C = np.asarray(T_C, dtype=float)
        absorbance = np.asarray(absorbance, dtype=float)
    
        # Estimated low- and high-temperature baselines
        A_low_est = low_i + low_s * T_C
        A_high_est = high_i + high_s * T_C
    
        # theta = 0.5 corresponds to the midpoint between
        # the folded and unfolded baselines.
        A_mid_est = 0.5 * (
            A_low_est + A_high_est
        )
    
        midpoint_index = np.nanargmin(
            np.abs(absorbance - A_mid_est)
        )
    
        Tm_initial_C = float(
            T_C[midpoint_index]
        )
        Tm_initial_K = Tm_initial_C + 273.15
    
        # --------------------------------------------------
        # Calculate dS so the initial thermodynamic model
        # has its Tm at the observed transition.
        # --------------------------------------------------
    
        if model == "nonself_complementary":
    
            # Tm = dH / [dS + R ln(Ct/4)]
            dS_initial = (
                (dH_initial * 1000.0) / Tm_initial_K
                - R_CAL * np.log(Ct_M / 4.0)
            )
    
        elif model == "self_complementary":
    
            # Tm = dH / [dS + R ln(Ct)]
            dS_initial = (
                (dH_initial * 1000.0) / Tm_initial_K
                - R_CAL * np.log(Ct_M)
            )
    
        # Keep the initial value inside the fitting bounds.
        margin = 1e-6
    
        dS_initial = np.clip(
            dS_initial,
            DS_LOWER_CAL + margin,
            DS_UPPER_CAL - margin,
        )
    
        print(
            f"  {model} initial guess: "
            f"Tm ≈ {Tm_initial_C:.2f} °C, "
            f"dH = {dH_initial:.3f} kcal/mol, "
            f"dS = {dS_initial:.3f} cal/mol/K"
        )
    

    p0 = [
        dH_initial,
        dS_initial,
        low_i,
        low_s,
        high_i,
        high_s,
    ]

    return p0

def make_bounds():
    """
    Bounds in same order as p0.
    """
    lower_bounds = [
        DH_LOWER_KCAL,
        DS_LOWER_CAL,
        LOW_BASELINE_INTERCEPT_LOWER,
        LOW_BASELINE_SLOPE_LOWER,
        HIGH_BASELINE_INTERCEPT_LOWER,
        HIGH_BASELINE_SLOPE_LOWER,
    ]

    upper_bounds = [
        DH_UPPER_KCAL,
        DS_UPPER_CAL,
        LOW_BASELINE_INTERCEPT_UPPER,
        LOW_BASELINE_SLOPE_UPPER,
        HIGH_BASELINE_INTERCEPT_UPPER,
        HIGH_BASELINE_SLOPE_UPPER,
    ]

    return lower_bounds, upper_bounds


# ============================================================
# File loading and blank subtraction
# ============================================================

def detect_cells_in_paired_csv(csv_path):
    """
    Detect complete CellNTemp / CellNAbs column pairs in a wide CSV.

    Column matching is case-insensitive and ignores spaces, underscores, and hyphens,
    so names such as Cell1Temp, Cell1_Temp, and Cell 1 Temp are accepted.

    Returns:
        cells: sorted list of cell numbers with both temperature and absorbance columns
        mapping: {cell_number: {"temp": actual_column_name, "abs": actual_column_name}}
    """
    import re

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find input CSV: {csv_path}")

    # Read only the header for fast detection.
    columns = list(pd.read_csv(csv_path, nrows=0).columns)
    found = {}

    for col in columns:
        normalized = re.sub(r"[\s_-]+", "", str(col)).lower()
        match = re.fullmatch(r"cell(\d+)(temp|temperature|abs|absorbance)", normalized)
        if not match:
            continue
        cell = int(match.group(1))
        kind = match.group(2)
        key = "temp" if kind in ("temp", "temperature") else "abs"
        found.setdefault(cell, {})[key] = col

    complete = {cell: pair for cell, pair in found.items() if "temp" in pair and "abs" in pair}
    cells = sorted(complete)

    if not cells:
        raise ValueError(
            "No complete cell column pairs were found. Expected columns like "
            "Cell1Temp, Cell1Abs, Cell2Temp, Cell2Abs, ..."
        )

    incomplete = sorted(cell for cell, pair in found.items() if not ("temp" in pair and "abs" in pair))
    if incomplete:
        missing = []
        for cell in incomplete:
            pair = found[cell]
            need = []
            if "temp" not in pair:
                need.append("Temp")
            if "abs" not in pair:
                need.append("Abs")
            missing.append(f"Cell{cell} missing {' and '.join(need)}")
        raise ValueError("Incomplete cell pair(s): " + "; ".join(missing))

    return cells, complete


def build_input_file_path(cell_number):
    """Return the single wide-format CSV path (kept for summary/error compatibility)."""
    return Path(INPUT_CSV)


def clean_input_data(df, temp_col, absorbance_col):
    """
    Keep one cell's temperature/absorbance columns, remove missing values,
    convert to floats, and sort by temperature.
    """
    if temp_col not in df.columns:
        raise ValueError(f"Temperature column '{temp_col}' was not found.")
    if absorbance_col not in df.columns:
        raise ValueError(f"Absorbance column '{absorbance_col}' was not found.")

    data = df[[temp_col, absorbance_col]].copy().dropna()
    data[temp_col] = pd.to_numeric(data[temp_col], errors="coerce")
    data[absorbance_col] = pd.to_numeric(data[absorbance_col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna().sort_values(temp_col)

    if data.empty:
        raise ValueError(f"No numeric data found for columns '{temp_col}' and '{absorbance_col}'.")

    return (
        data[temp_col].to_numpy(dtype=float),
        data[absorbance_col].to_numpy(dtype=float),
    )


def load_cell_data(cell_number):
    """Load one cell from the single paired-column CSV."""
    input_csv = Path(INPUT_CSV)
    if not input_csv.exists():
        raise FileNotFoundError(f"Could not find input CSV: {input_csv}")

    cells, mapping = detect_cells_in_paired_csv(input_csv)
    if int(cell_number) not in mapping:
        raise ValueError(
            f"Cell {cell_number} was not found in {input_csv.name}. "
            f"Detected cells: {', '.join(map(str, cells))}"
        )

    df = pd.read_csv(input_csv)
    pair = mapping[int(cell_number)]
    T_C, A_obs = clean_input_data(df, pair["temp"], pair["abs"])
    return T_C, A_obs, input_csv

def subtract_blank(sample_T_C, sample_A, blank_T_C, blank_A):
    """Subtract blank on the sample grid, with tightly limited endpoint extrapolation.

    A small temperature mismatch (up to 0.25 C) is allowed at either end.
    Beyond that, fail rather than silently extrapolate a potentially unreliable blank.
    """
    sample_T_C = np.asarray(sample_T_C, dtype=float)
    sample_A = np.asarray(sample_A, dtype=float)
    blank_T_C = np.asarray(blank_T_C, dtype=float)
    blank_A = np.asarray(blank_A, dtype=float)

    if len(sample_T_C) == 0 or len(blank_T_C) < 2:
        raise ValueError("Sample is empty or blank has fewer than two data points.")
    if not all(np.all(np.isfinite(x)) for x in (sample_T_C, sample_A, blank_T_C, blank_A)):
        raise ValueError("Sample and blank temperatures/absorbances must be finite.")
    if len(sample_T_C) != len(sample_A) or len(blank_T_C) != len(blank_A):
        raise ValueError("Temperature and absorbance arrays must match in length.")
    if np.any(np.diff(blank_T_C) <= 0):
        raise ValueError("Blank temperatures must be strictly increasing.")

    max_end_extrapolation_C = 0.25
    below = max(0.0, float(blank_T_C[0] - np.min(sample_T_C)))
    above = max(0.0, float(np.max(sample_T_C) - blank_T_C[-1]))
    if max(below, above) > max_end_extrapolation_C + 1e-8:
        raise ValueError(
            f"Blank temperature range ({blank_T_C[0]:.3f} to {blank_T_C[-1]:.3f} C) "
            f"does not cover the sample ({np.min(sample_T_C):.3f} to "
            f"{np.max(sample_T_C):.3f} C). Only up to "
            f"{max_end_extrapolation_C:.2f} C endpoint extrapolation is allowed. "
            "Adjust this sample's temperature range or collect a wider blank."
        )

    same_temperatures = (len(sample_T_C) == len(blank_T_C)
                         and np.allclose(sample_T_C, blank_T_C, rtol=0, atol=1e-8))
    if same_temperatures:
        blank_A_on_sample_grid = blank_A.copy()
        interpolation_used = False
    else:
        blank_A_on_sample_grid = np.interp(sample_T_C, blank_T_C, blank_A)
        interpolation_used = True
        # np.interp otherwise holds the endpoint constant outside the blank range.
        # Use the adjacent two blank points for a *small* linear continuation instead.
        left = sample_T_C < blank_T_C[0]
        right = sample_T_C > blank_T_C[-1]
        if np.any(left):
            slope = (blank_A[1] - blank_A[0]) / (blank_T_C[1] - blank_T_C[0])
            blank_A_on_sample_grid[left] = blank_A[0] + slope * (sample_T_C[left] - blank_T_C[0])
        if np.any(right):
            slope = (blank_A[-1] - blank_A[-2]) / (blank_T_C[-1] - blank_T_C[-2])
            blank_A_on_sample_grid[right] = blank_A[-1] + slope * (sample_T_C[right] - blank_T_C[-1])
        if np.any(left) or np.any(right):
            print(f"  Note: blank extrapolated by at most {max(below, above):.3f} C "
                  "at a sample endpoint (maximum permitted: 0.25 C).")

    return blank_A_on_sample_grid, sample_A - blank_A_on_sample_grid, interpolation_used


# ============================================================
# Fitting
# ============================================================

def fit_full_model(T_C, A_obs, Ct_M=None):
    """
    Fit dH, dS, and four baseline parameters simultaneously.

    Ct_M is fixed for the cell and used only for duplex models.
    Returns RMSE and R^2 for the data actually used in the fit.
    """
    T_C = np.asarray(T_C, dtype=float)
    A_obs = np.asarray(A_obs, dtype=float)
    if T_C.ndim != 1 or A_obs.shape != T_C.shape:
        raise ValueError("Temperature and absorbance vectors must have matching lengths.")
    if len(T_C) < max(2 * BASELINE_POINTS, 12):
        raise ValueError("Insufficient data to fit six parameters reliably.")
    if not np.all(np.isfinite(T_C)) or not np.all(np.isfinite(A_obs)):
        raise ValueError("Selected fitting data contain NaN or infinite values.")
    if np.ptp(T_C) < 1e-6 or np.ptp(A_obs) < 1e-12:
        raise ValueError("Fitting requires a nonzero temperature span and absorbance variation.")
    p0 = np.asarray(make_initial_guess(T_C, A_obs, Ct_M=Ct_M), dtype=float)
    lower, upper = (np.asarray(x, dtype=float) for x in make_bounds())
    if not np.all(np.isfinite(p0)) or not np.all(lower < upper):
        raise ValueError("Invalid initial guesses or parameter bounds.")
    # Baseline estimates frequently begin outside user-defined bounds.
    # Bring the initial point strictly inside the allowable interval.
    margin = np.minimum((upper - lower) * 1e-5, 1e-5)
    p0 = np.maximum(lower + margin, np.minimum(upper - margin, p0))
    model_for_this_cell = make_full_absorbance_model_for_cell(Ct_M=Ct_M)

    # Previously maxfev=100000 could make an ill-conditioned fit appear hung.
    # This evaluation budget fails that sample gracefully rather than retrying forever.
    popt, pcov = curve_fit(
        model_for_this_cell, T_C, A_obs, p0=p0,
        bounds=(lower, upper), method="trf", max_nfev=1500,
    )
    if not np.all(np.isfinite(popt)):
        raise RuntimeError("Optimizer returned non-finite parameters.")

    A_fit = model_for_this_cell(T_C, *popt)
    residuals = A_obs - A_fit
    rmse = np.sqrt(np.mean(residuals ** 2))

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((A_obs - np.mean(A_obs)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    return popt, pcov, A_fit, residuals, rmse, r_squared


def parameter_uncertainties_from_covariance(pcov):
    """
    Approximate standard errors from covariance matrix.
    """
    if pcov is None:
        return [np.nan] * 6

    diag = np.diag(pcov)

    if np.any(diag < 0):
        return [np.nan] * 6

    return np.sqrt(diag)


# ============================================================
# Plotting
# ============================================================

def make_fit_plot(
    cell_name, T_C, A_obs, T_smooth, A_smooth, output_png, rmse=None, r_squared=None
):
    plt.figure(figsize=(8, 5))

    # Raw fit data use the default blue; the fitted curve is red for contrast.
    plt.scatter(T_C, A_obs, s=20, label="Data used for fit")
    plt.plot(
        T_smooth,
        A_smooth,
        linewidth=2.2,
        color="tab:red",
        label="Full fitted model",
    )

    # Force the visible x-axis to exactly the data range used for the fit.
    if len(T_C) > 0:
        plt.xlim(float(np.min(T_C)), float(np.max(T_C)))

    plt.xlabel("Temperature, °C")
    plt.ylabel("Absorbance")
    plt.title(f"{cell_name}: {MODEL_TYPE} fit")

    stats = []
    if rmse is not None and np.isfinite(rmse):
        stats.append(f"RMSE = {rmse:.4g}")
    if r_squared is not None and np.isfinite(r_squared):
        stats.append(f"R² = {r_squared:.4f}")
    if stats:
        plt.gca().text(
            0.98,
            0.04,
            "\n".join(stats),
            transform=plt.gca().transAxes,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()


def make_residual_plot(cell_name, T_C, residuals, output_png):
    plt.figure(figsize=(8, 5))

    plt.axhline(0, linewidth=1)
    plt.plot(
        T_C,
        residuals,
        marker="o",
        markersize=4,
        linewidth=1.5,
    )

    # Match the residual plot x-axis to the selected fit range too.
    if len(T_C) > 0:
        plt.xlim(float(np.min(T_C)), float(np.max(T_C)))

    plt.xlabel("Temperature, °C")
    plt.ylabel("Residual: measured - fit")
    plt.title(f"{cell_name}: residuals")
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()


def make_blank_subtraction_plot(
    cell_name,
    T_C,
    raw_A,
    blank_A_on_sample_grid,
    blank_subtracted_A,
    output_png,
):
    plt.figure(figsize=(8, 5))

    plt.plot(T_C, raw_A, marker="o", markersize=3, linewidth=1.5, label="Raw sample")
    plt.plot(T_C, blank_A_on_sample_grid, marker="o", markersize=3, linewidth=1.5, label="Blank")
    plt.plot(T_C, blank_subtracted_A, marker="o", markersize=3, linewidth=1.5, label="Sample - blank")

    plt.xlabel("Temperature, °C")
    plt.ylabel("Absorbance")
    plt.title(f"{cell_name}: blank subtraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()


# ============================================================
# van't Hoff plot: 1/Tm vs ln(Ct)
# ============================================================

def make_vant_hoff_plot_from_summary(summary_df, output_dir):
    """
    Make a plot of:

        1/Tm vs ln(Ct)

    using fitted Tm_C and total_strand_concentration_M values.

    Duplex models only:
        self_complementary
        nonself_complementary
    """
    model = MODEL_TYPE.lower()

    if model == "hairpin":
        print("\nSkipping van't Hoff plot: hairpin model does not use concentration.")
        return None

    if model not in ["self_complementary", "nonself_complementary"]:
        print(f"\nSkipping van't Hoff plot: unknown model type '{MODEL_TYPE}'.")
        return None

    required_cols = [
        "status",
        "Tm_C",
        "total_strand_concentration_M",
    ]

    for col in required_cols:
        if col not in summary_df.columns:
            print(f"\nSkipping van't Hoff plot: missing column '{col}'.")
            return None

    df = summary_df.copy()
    df = df[df["status"] == "fit_success"].copy()
    df = df.dropna(subset=["Tm_C", "total_strand_concentration_M"])
    df = df[df["total_strand_concentration_M"] > 0].copy()

    if len(df) < 2:
        print("\nSkipping van't Hoff plot: need at least two valid concentration/Tm points.")
        return None

    df["Tm_K"] = df["Tm_C"] + 273.15
    df["ln_Ct"] = np.log(df["total_strand_concentration_M"])
    df["one_over_Tm_K"] = 1.0 / df["Tm_K"]

    unique_ct = np.unique(
        np.round(df["total_strand_concentration_M"].to_numpy(), decimals=15)
    )

    if len(unique_ct) < 2:
        print(
            "\nSkipping van't Hoff plot: all valid points have the same concentration. "
            "A 1/Tm vs ln(Ct) fit requires multiple concentrations."
        )
        return None

    x = df["ln_Ct"].to_numpy(dtype=float)
    y = df["one_over_Tm_K"].to_numpy(dtype=float)

    slope, intercept = np.polyfit(x, y, 1)

    y_fit = slope * x + intercept
    residuals = y - y_fit

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot > 0:
        r_squared = 1.0 - ss_res / ss_tot
    else:
        r_squared = np.nan

    dH_cal = R_CAL / slope
    dH_kcal = dH_cal / 1000.0

    if model == "self_complementary":
        dS_cal = intercept * dH_cal

    elif model == "nonself_complementary":
        dS_cal = intercept * dH_cal + R_CAL * np.log(4.0)

    dG37_kcal = dG37_from_dH_dS(dH_kcal, dS_cal)

    x_smooth = np.linspace(x.min(), x.max(), 200)
    y_smooth = slope * x_smooth + intercept

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["ln_Ct"],
        df["one_over_Tm_K"],
        s=45,
        label="Fit-derived cell values",
    )

    plt.plot(
        x_smooth,
        y_smooth,
        linewidth=2,
        label="Linear fit",
    )

    for _, row in df.iterrows():
        label = str(row["cell_name"]) if "cell_name" in df.columns else str(row["cell"])
        plt.annotate(
            label,
            (row["ln_Ct"], row["one_over_Tm_K"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    plt.xlabel("ln(Ct)")
    plt.ylabel("1 / Tm, K$^{-1}$")
    plt.title(f"van't Hoff plot: {MODEL_TYPE}")
    plt.legend()
    plt.tight_layout()

    plot_path = output_dir / VANT_HOFF_PLOT_PNG
    plt.savefig(plot_path, dpi=300)
    plt.close()

    points_path = output_dir / VANT_HOFF_POINTS_CSV

    points_cols = [
        "cell",
        "cell_name",
        "total_strand_concentration_M",
        "ln_Ct",
        "Tm_C",
        "Tm_K",
        "one_over_Tm_K",
    ]

    existing_points_cols = [col for col in points_cols if col in df.columns]
    df[existing_points_cols].to_csv(points_path, index=False)

    results = {
        "model_type": MODEL_TYPE,
        "n_points": len(df),
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "dH_from_vant_hoff_kcal_per_mol": dH_kcal,
        "dS_from_vant_hoff_cal_per_mol_K": dS_cal,
        "dG37_from_vant_hoff_kcal_per_mol": dG37_kcal,
        "x_axis": "ln(Ct)",
        "y_axis": "1/Tm_K",
        "plot_png": str(plot_path),
        "points_csv": str(points_path),
    }

    results_df = pd.DataFrame([results])

    results_path = output_dir / VANT_HOFF_OUTPUT_CSV
    results_df.to_csv(results_path, index=False)

    print("\nvan't Hoff plot complete.")
    print(f"  Plot saved as: {plot_path}")
    print(f"  Points saved as: {points_path}")
    print(f"  Linear-fit results saved as: {results_path}")

    print("\nvan't Hoff linear fit:")
    print(f"  slope = {slope:.10g}")
    print(f"  intercept = {intercept:.10g}")
    print(f"  R^2 = {r_squared:.6f}")

    print("\nThermodynamics from van't Hoff line:")
    print(f"  dH = {dH_kcal:.6f} kcal/mol")
    print(f"  dS = {dS_cal:.6f} cal/mol/K")
    print(f"  dG37 = {dG37_kcal:.6f} kcal/mol")

    return results_df


# ============================================================
# Analyze one cell
# ============================================================

def analyze_one_cell(cell_number, output_dir, blank_T_C=None, blank_A=None):
    """
    Analyze one cell.
    """
    cell_name = f"cell{cell_number}"

    raw_T_C, raw_A, input_csv = load_cell_data(cell_number)

    if USE_BLANK_SUBTRACTION:
        if blank_T_C is None or blank_A is None:
            raise ValueError("Blank subtraction is enabled, but blank data were not provided.")

        blank_A_on_grid, A_to_fit, interpolation_used = subtract_blank(
            sample_T_C=raw_T_C,
            sample_A=raw_A,
            blank_T_C=blank_T_C,
            blank_A=blank_A,
        )
    else:
        blank_A_on_grid = np.full_like(raw_A, np.nan)
        A_to_fit = raw_A.copy()
        interpolation_used = False

    # --------------------------------------------------------
    # Restrict data to the selected fitting temperature range
    # --------------------------------------------------------

    fit_mask = np.ones_like(raw_T_C, dtype=bool)

    cell_min, cell_max = CELL_FIT_RANGES.get(
        int(cell_number), (FIT_TEMP_MIN_C, FIT_TEMP_MAX_C)
    )
    if cell_min is not None:
        fit_mask &= raw_T_C >= cell_min

    if cell_max is not None:
        fit_mask &= raw_T_C <= cell_max

    if not np.any(fit_mask):
        raise ValueError(
            f"No data points remain in the selected fit range "
            f"({cell_min} to {cell_max} °C)."
        )

    fit_T_C = raw_T_C[fit_mask]
    fit_raw_A = raw_A[fit_mask]
    fit_A_to_fit = A_to_fit[fit_mask]
    fit_blank_A_on_grid = blank_A_on_grid[fit_mask]

    if len(fit_T_C) < max(2 * BASELINE_POINTS, 12):
        raise ValueError(
            f"Only {len(fit_T_C)} points remain in the selected fit range. "
            f"At least {2 * BASELINE_POINTS} are needed for "
            f"BASELINE_POINTS={BASELINE_POINTS}."
        )

    # --------------------------------------------------------
    # Determine cell-specific concentration
    # --------------------------------------------------------

    concentration_absorbance_used = np.nan
    Ct_M = None

    if MODEL_TYPE.lower() != "hairpin":
        if USE_END_ABSORBANCE_FOR_EACH_CELL:
            if USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION:
                concentration_absorbance_used = float(fit_A_to_fit[-1])
            else:
                concentration_absorbance_used = float(fit_raw_A[-1])
        else:
            raise ValueError(
                "USE_END_ABSORBANCE_FOR_EACH_CELL must be True unless "
                "you manually modify the script to provide another absorbance."
            )

        Ct_M = get_total_strand_concentration_M(
            concentration_absorbance=concentration_absorbance_used
        )

    if Ct_M is not None and (not np.isfinite(Ct_M) or Ct_M <= 0):
        raise ValueError("Calculated concentration is not positive and finite. "
                         "Check the endpoint absorbance and blank selection.")

    cell_output_dir = output_dir / cell_name
    cell_output_dir.mkdir(parents=True, exist_ok=True)

    popt, pcov, A_fit, residuals, rmse, r_squared = fit_full_model(
        fit_T_C,
        fit_A_to_fit,
        Ct_M=Ct_M,
    )

    perr = parameter_uncertainties_from_covariance(pcov)

    (
        dH_kcal,
        dS_cal,
        low_intercept,
        low_slope,
        high_intercept,
        high_slope,
    ) = popt

    (
        dH_kcal_se,
        dS_cal_se,
        low_intercept_se,
        low_slope_se,
        high_intercept_se,
        high_slope_se,
    ) = perr

    dG37_kcal = dG37_from_dH_dS(dH_kcal, dS_cal)

    Tm_C_at_fit_concentration = predicted_tm_C(
        dH_kcal,
        dS_cal,
        Ct_M=Ct_M,
        )

    Tm_C_at_1e_minus_4_M = predicted_tm_at_reference_C(
        dH_kcal,
        dS_cal,
        reference_Ct_M=REFERENCE_TM_CONCENTRATION_M,
        )

    # Keep this for compatibility with the rest of the script
    Tm_C = Tm_C_at_fit_concentration

    model_for_this_cell = make_full_absorbance_model_for_cell(Ct_M=Ct_M)

    T_smooth = np.arange(
        fit_T_C.min(),
        fit_T_C.max() + FIT_TEMP_STEP_C,
        FIT_TEMP_STEP_C,
    )

    A_smooth = model_for_this_cell(T_smooth, *popt)

    theta_measured = theta_model(fit_T_C, dH_kcal, dS_cal, Ct_M=Ct_M)
    theta_smooth = theta_model(T_smooth, dH_kcal, dS_cal, Ct_M=Ct_M)

    low_baseline_measured = low_intercept + low_slope * fit_T_C
    high_baseline_measured = high_intercept + high_slope * fit_T_C

    low_baseline_smooth = low_intercept + low_slope * T_smooth
    high_baseline_smooth = high_intercept + high_slope * T_smooth

    measured_fit_df = pd.DataFrame({
        "temperature_C": fit_T_C,
        "raw_sample_absorbance": fit_raw_A,
        "blank_absorbance_on_sample_temperature_grid": fit_blank_A_on_grid,
        "absorbance_used_for_fit": fit_A_to_fit,
        "theta_fraction_folded_or_duplexed": theta_measured,
        "low_temp_baseline_absorbance": low_baseline_measured,
        "high_temp_baseline_absorbance": high_baseline_measured,
        "fit_absorbance": A_fit,
        "residual_measured_minus_fit": residuals,
        "squared_residual": residuals ** 2,
    })

    smooth_fit_df = pd.DataFrame({
        "temperature_C": T_smooth,
        "theta_fraction_folded_or_duplexed": theta_smooth,
        "fit_absorbance": A_smooth,
        "low_temp_baseline_absorbance": low_baseline_smooth,
        "high_temp_baseline_absorbance": high_baseline_smooth,
    })

    transition_rmse = np.nan

    if TRANSITION_TEMP_MIN_C is not None and TRANSITION_TEMP_MAX_C is not None:
        mask = (
            (fit_T_C >= TRANSITION_TEMP_MIN_C)
            & (fit_T_C <= TRANSITION_TEMP_MAX_C)
        )

        if np.any(mask):
            transition_rmse = np.sqrt(np.mean(residuals[mask] ** 2))

    fit_plot_png = cell_output_dir / f"{EXPERIMENT_NAME}-{cell_name}_{MODEL_TYPE}_fit_plot.png"
    residual_plot_png = cell_output_dir / f"{EXPERIMENT_NAME}-{cell_name}_{MODEL_TYPE}_residual_plot.png"
    blank_plot_png = cell_output_dir / f"{EXPERIMENT_NAME}-{cell_name}_blank_subtraction_plot.png"

    measured_csv = cell_output_dir / f"{EXPERIMENT_NAME}-{cell_name}_{MODEL_TYPE}_fit_at_measured_temperatures.csv"
    smooth_csv = cell_output_dir / f"{EXPERIMENT_NAME}-{cell_name}_{MODEL_TYPE}_smooth_fit_values.csv"

    if MAKE_FIT_PLOTS:
        make_fit_plot(
            cell_name=cell_name,
            T_C=fit_T_C,
            A_obs=fit_A_to_fit,
            T_smooth=T_smooth,
            A_smooth=A_smooth,
            output_png=fit_plot_png,
            rmse=rmse,
            r_squared=r_squared,
        )

    if MAKE_RESIDUAL_PLOTS:
        make_residual_plot(
            cell_name=cell_name,
            T_C=fit_T_C,
            residuals=residuals,
            output_png=residual_plot_png,
        )

    if USE_BLANK_SUBTRACTION and MAKE_BLANK_SUBTRACTION_PLOTS:
        make_blank_subtraction_plot(
            cell_name=cell_name,
            T_C=raw_T_C,
            raw_A=raw_A,
            blank_A_on_sample_grid=blank_A_on_grid,
            blank_subtracted_A=A_to_fit,
            output_png=blank_plot_png,
        )

    measured_fit_df.to_csv(measured_csv, index=False)
    smooth_fit_df.to_csv(smooth_csv, index=False)

    extinction_info = get_extinction_info_for_model()

    # --------------------------------------------------------
    # Report concentration for hairpins without using it in the fit
    # --------------------------------------------------------
    # Duplex models already calculate Ct_M before fitting because concentration
    # is required by those thermodynamic models. Hairpins do not require
    # concentration for fitting, but it is still useful experimental information.
    # Therefore, for hairpins only, calculate concentration here AFTER the fit
    # and report it in the summary table/CSV. It is never passed to the model.
    reported_concentration_M = Ct_M

    if MODEL_TYPE.lower() == "hairpin":
        if USE_END_ABSORBANCE_FOR_EACH_CELL:
            if USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION:
                concentration_absorbance_used = float(fit_A_to_fit[-1])
            else:
                concentration_absorbance_used = float(fit_raw_A[-1])

            reported_concentration_M = concentration_from_absorbance(
                absorbance=concentration_absorbance_used,
                epsilon=extinction_info["epsilon_1"],
                path_length_cm=PATH_LENGTH_CM,
            )

    summary_row = {
        "experiment_name": EXPERIMENT_NAME,
        "cell": cell_number,
        "cell_name": cell_name,
        "input_csv": str(input_csv),
        "model_type": MODEL_TYPE,
        "status": fit_status(rmse),

        "blank_subtraction_used": USE_BLANK_SUBTRACTION,
        "blank_cell": BLANK_CELL if USE_BLANK_SUBTRACTION else np.nan,
        "blank_interpolation_used": interpolation_used,

        "sequence_1": extinction_info["sequence_1"],
        "sequence_2": extinction_info["sequence_2"],
        "molecule_type": MOLECULE_TYPE,
        "epsilon_1_M_inv_cm_inv": extinction_info["epsilon_1"],
        "epsilon_2_M_inv_cm_inv": extinction_info["epsilon_2"],
        "epsilon_total_M_inv_cm_inv": extinction_info["epsilon_total"],
        "concentration_absorbance_used": concentration_absorbance_used,
        "total_strand_concentration_M": reported_concentration_M,

        "dH_kcal": dH_kcal,
        "dH_kcal_SE": dH_kcal_se,

        "dS_cal_per_mol_K": dS_cal,
        "dS_cal_per_mol_K_SE": dS_cal_se,

        "dG37_kcal": dG37_kcal,

        "Tm_C": Tm_C,
        "Tm_C_at_fit_concentration": Tm_C_at_fit_concentration,
        "Tm_C_at_1e_minus_4_M": Tm_C_at_1e_minus_4_M,
        "reference_Tm_concentration_M": REFERENCE_TM_CONCENTRATION_M,

        "RMSE_absorbance": rmse,
        "R_squared": r_squared,
        "fit_temp_min_C": float(fit_T_C.min()),
        "fit_temp_max_C": float(fit_T_C.max()),

        "transition_temp_min_C": TRANSITION_TEMP_MIN_C,
        "transition_temp_max_C": TRANSITION_TEMP_MAX_C,
        "transition_RMSE_absorbance": transition_rmse,

        "low_intercept": low_intercept,
        "low_intercept_SE": low_intercept_se,
        "low_slope": low_slope,
        "low_slope_SE": low_slope_se,

        "high_intercept": high_intercept,
        "high_intercept_SE": high_intercept_se,
        "high_slope": high_slope,
        "high_slope_SE": high_slope_se,

        "n_points": len(fit_T_C),

        "fit_plot_png": str(fit_plot_png) if MAKE_FIT_PLOTS else "",
        "residual_plot_png": str(residual_plot_png) if MAKE_RESIDUAL_PLOTS else "",
        "blank_subtraction_plot_png": (
            str(blank_plot_png)
            if USE_BLANK_SUBTRACTION and MAKE_BLANK_SUBTRACTION_PLOTS
            else ""
        ),
        "measured_fit_csv": str(measured_csv),
        "smooth_fit_csv": str(smooth_csv),
    }

    return summary_row


# ============================================================
# Reproducibility: save the full settings used in a run
# ============================================================

def save_run_inputs(output_dir, summary_df=None):
    """Save readable, complete run settings plus each cell's fit window.

    Selected slider boundaries and actual measured points are intentionally
    separate: the first/last retained measured temperatures may not equal
    the slider boundaries exactly.
    """
    keys = [
        "WORKING_DIRECTORY", "INPUT_CSV", "INPUT_FOLDER", "OUTPUT_FOLDER",
        "EXPERIMENT_NAME", "FILE_EXTENSION", "CELLS_TO_ANALYZE", "TEMP_COL",
        "ABSORBANCE_COL", "CONVERT_TXT_TO_CSV_FIRST", "MODEL_TYPE", "SEQUENCE_1",
        "SEQUENCE_2", "MOLECULE_TYPE", "PATH_LENGTH_CM", "BASELINE_POINTS",
        "RMSE_CUTOFF", "FIT_TEMP_STEP_C", "FIT_TEMP_MIN_C", "FIT_TEMP_MAX_C",
        "TRANSITION_TEMP_MIN_C", "TRANSITION_TEMP_MAX_C", "MAKE_FIT_PLOTS",
        "MAKE_RESIDUAL_PLOTS", "MAKE_BLANK_SUBTRACTION_PLOTS",
        "COMBINED_SUMMARY_CSV", "USE_END_ABSORBANCE_FOR_EACH_CELL",
        "USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION",
        "MANUAL_TOTAL_STRAND_CONCENTRATION_M", "CONCENTRATION_REQUIRED",
        "CALCULATE_CONCENTRATION_FROM_ABSORBANCE", "USE_BLANK_SUBTRACTION",
        "BLANK_CELL", "INITIAL_DH_KCAL", "INITIAL_DS_CAL", "DH_LOWER_KCAL",
        "DH_UPPER_KCAL", "DS_LOWER_CAL", "DS_UPPER_CAL",
        "LOW_BASELINE_INTERCEPT_LOWER", "LOW_BASELINE_INTERCEPT_UPPER",
        "LOW_BASELINE_SLOPE_LOWER", "LOW_BASELINE_SLOPE_UPPER",
        "HIGH_BASELINE_INTERCEPT_LOWER", "HIGH_BASELINE_INTERCEPT_UPPER",
        "HIGH_BASELINE_SLOPE_LOWER", "HIGH_BASELINE_SLOPE_UPPER",
        "MAKE_VANT_HOFF_PLOT", "VANT_HOFF_OUTPUT_CSV", "VANT_HOFF_PLOT_PNG",
        "VANT_HOFF_POINTS_CSV", "REFERENCE_TM_CONCENTRATION_M",
    ]
    def readable(value):
        if value is None:
            return "(not set)"
        if isinstance(value, (list, tuple)):
            return ", ".join(str(x) for x in value)
        return str(value)

    records = []
    def add(section, name, value):
        records.append({"Section": section, "Setting": name, "Value": readable(value)})

    add("Run details", "RUN_TIMESTAMP_LOCAL", datetime.now().astimezone().isoformat())
    # Put the most important user inputs at the beginning of the file.
    prominent = ["INPUT_CSV", "OUTPUT_FOLDER", "EXPERIMENT_NAME", "MODEL_TYPE",
                 "SEQUENCE_1", "SEQUENCE_2", "MOLECULE_TYPE", "PATH_LENGTH_CM",
                 "INITIAL_DH_KCAL", "INITIAL_DS_CAL"]
    for key in prominent:
        add("Main inputs", key, globals()[key])

    result_rows = {}
    if summary_df is not None and not summary_df.empty:
        result_rows = {int(r["cell"]): r for _, r in summary_df.iterrows()}

    for cell in CELLS_TO_ANALYZE:
        lo, hi = CELL_FIT_RANGES.get(cell, (FIT_TEMP_MIN_C, FIT_TEMP_MAX_C))
        prefix = f"CELL_{cell}_"
        add(f"Cell {cell} temperature selection", prefix + "SELECTED_FIT_TEMP_MIN_C", lo)
        add(f"Cell {cell} temperature selection", prefix + "SELECTED_FIT_TEMP_MAX_C", hi)
        row = result_rows.get(cell)
        if row is not None:
            success = row.get("status") in ("fit_success", RMSE_WARNING_STATUS)
            add(f"Cell {cell} temperature selection", prefix + "ACTUAL_FIT_TEMP_MIN_C",
                row.get("fit_temp_min_C") if success else "(fit unsuccessful)")
            add(f"Cell {cell} temperature selection", prefix + "ACTUAL_FIT_TEMP_MAX_C",
                row.get("fit_temp_max_C") if success else "(fit unsuccessful)")
            add(f"Cell {cell} temperature selection", prefix + "NUMBER_OF_FIT_POINTS",
                int(row.get("n_points")) if success else "(fit unsuccessful)")
            add(f"Cell {cell} temperature selection", prefix + "FIT_STATUS", row.get("status"))

    for key in keys:
        if key not in prominent:
            add("Other analysis settings", key, globals()[key])

    path = Path(output_dir) / f"{EXPERIMENT_NAME}_analysis_inputs.csv"
    pd.DataFrame(records, columns=["Section", "Setting", "Value"]).to_csv(
        path, index=False, encoding="utf-8-sig")
    return path


# ============================================================
# Run all cells
# ============================================================

def check_output_access():
    """Check intended output paths without truncating existing files."""
    folder = Path(OUTPUT_FOLDER)
    paths = [folder / name for name in (
        COMBINED_SUMMARY_CSV, f"{EXPERIMENT_NAME}_analysis_inputs.csv",
        f"{EXPERIMENT_NAME}_quick_summary.csv", VANT_HOFF_OUTPUT_CSV,
        VANT_HOFF_PLOT_PNG, VANT_HOFF_POINTS_CSV)]
    for cell in CELLS_TO_ANALYZE:
        cell_name = f"cell{cell}"
        base = f"{EXPERIMENT_NAME}-{cell_name}_{MODEL_TYPE}"
        paths.extend(folder / cell_name / name for name in (
            base + "_fit_at_measured_temperatures.csv", base + "_smooth_fit_values.csv",
            base + "_fit_plot.png", base + "_residual_plot.png",
            f"{EXPERIMENT_NAME}-{cell_name}_blank_subtraction_plot.png"))
    existing = [p for p in paths if p.exists()]
    for path in existing:
        if path.resolve() == Path(INPUT_CSV).resolve():
            raise ValueError(f"Output would overwrite input data: {path}")
        try:
            with path.open("r+b"):
                pass
        except OSError as exc:
            raise PermissionError(f"Cannot update {path}. Close the file and check folder permissions.") from exc
    return existing


def run_all_cells_general_model():
    output_dir = Path(OUTPUT_FOLDER)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV:
        raise ValueError("No input CSV has been selected.")

    detected_cells, _ = detect_cells_in_paired_csv(INPUT_CSV)
    missing = [c for c in CELLS_TO_ANALYZE if c not in detected_cells]
    if missing:
        raise ValueError(f"Cells not present in input CSV: {missing}")
    if USE_BLANK_SUBTRACTION and BLANK_CELL not in detected_cells:
        raise ValueError(f"Blank cell {BLANK_CELL} is not present in the input CSV.")

    inputs_path = save_run_inputs(output_dir)
    print(f"Input settings saved as: {inputs_path}")
    print("\nGeneral nucleic-acid melt fitting")
    print(f"Model type: {MODEL_TYPE}")

    validate_model_and_sequences()
    extinction_info = get_extinction_info_for_model()

    print(f"Sequence 1: {extinction_info['sequence_1']}")
    if MODEL_TYPE.lower() == "nonself_complementary":
        print(f"Sequence 2: {extinction_info['sequence_2']}")

    print(f"epsilon 1: {extinction_info['epsilon_1']:.2f} M^-1 cm^-1")
    if MODEL_TYPE.lower() == "nonself_complementary":
        print(f"epsilon 2: {extinction_info['epsilon_2']:.2f} M^-1 cm^-1")
    print(f"epsilon total: {extinction_info['epsilon_total']:.2f} M^-1 cm^-1")

    if MODEL_TYPE.lower() != "hairpin":
        if CALCULATE_CONCENTRATION_FROM_ABSORBANCE and USE_END_ABSORBANCE_FOR_EACH_CELL:
            print("Concentration will be calculated separately for each cell.")
            print(f"Path length: {PATH_LENGTH_CM} cm")
        elif not CALCULATE_CONCENTRATION_FROM_ABSORBANCE:
            print(f"Manual total strand concentration: {MANUAL_TOTAL_STRAND_CONCENTRATION_M:.6e} M")

    print("")

    blank_T_C = None
    blank_A = None

    if USE_BLANK_SUBTRACTION:
        print("Loading blank cell...\n")
        blank_T_C, blank_A, blank_csv = load_cell_data(BLANK_CELL)
        print(f"Blank loaded from: {blank_csv}")
        print(f"Blank cell has {len(blank_T_C)} points.\n")

    summary_rows = []

    print("Starting fits...\n")

    for cell_number in CELLS_TO_ANALYZE:
        cell_name = f"cell{cell_number}"

        print(f"Analyzing {cell_name}...")

        try:
            row = analyze_one_cell(
                cell_number=cell_number,
                output_dir=output_dir,
                blank_T_C=blank_T_C,
                blank_A=blank_A,
            )

            summary_rows.append(row)
            if row["status"] == RMSE_WARNING_STATUS:
                print(f"  WARNING: RMSE > {RMSE_CUTOFF:g}; excluded from aggregate and van't Hoff analyses.")

            print(
                f"  Success: "
                f"dH = {row['dH_kcal']:.3f} kcal/mol, "
                f"dS = {row['dS_cal_per_mol_K']:.3f} cal/mol/K, "
                f"dG37 = {row['dG37_kcal']:.3f} kcal/mol, "
                f"Tm = {row['Tm_C']:.2f} °C, "
                f"RMSE = {row['RMSE_absorbance']:.6g}"
            )

            if MODEL_TYPE.lower() != "hairpin":
                print(
                    f"  Ct = {row['total_strand_concentration_M']:.6e} M "
                    f"from A = {row['concentration_absorbance_used']:.6g}"
                )

            if row["blank_interpolation_used"]:
                print("  Note: blank was interpolated onto the sample temperature grid.")

        except PermissionError:
            raise  # Do not misclassify blocked output files as scientific fit failures.
        except Exception as e:
            print(f"  ERROR: {e}")

            error_row = {
                "experiment_name": EXPERIMENT_NAME,
                "cell": cell_number,
                "cell_name": cell_name,
                "input_csv": str(build_input_file_path(cell_number)),
                "model_type": MODEL_TYPE,
                "status": f"error: {e}",

                "blank_subtraction_used": USE_BLANK_SUBTRACTION,
                "blank_cell": BLANK_CELL if USE_BLANK_SUBTRACTION else np.nan,
                "blank_interpolation_used": np.nan,

                "sequence_1": np.nan,
                "sequence_2": np.nan,
                "molecule_type": MOLECULE_TYPE,
                "epsilon_1_M_inv_cm_inv": np.nan,
                "epsilon_2_M_inv_cm_inv": np.nan,
                "epsilon_total_M_inv_cm_inv": np.nan,
                "concentration_absorbance_used": np.nan,
                "total_strand_concentration_M": np.nan,

                "dH_kcal": np.nan,
                "dH_kcal_SE": np.nan,
                "dS_cal_per_mol_K": np.nan,
                "dS_cal_per_mol_K_SE": np.nan,
                "dG37_kcal": np.nan,
                "Tm_C": np.nan,
                "RMSE_absorbance": np.nan,
                "R_squared": np.nan,
                "fit_temp_min_C": CELL_FIT_RANGES.get(cell_number, (FIT_TEMP_MIN_C, FIT_TEMP_MAX_C))[0],
                "fit_temp_max_C": CELL_FIT_RANGES.get(cell_number, (FIT_TEMP_MIN_C, FIT_TEMP_MAX_C))[1],

                "transition_temp_min_C": TRANSITION_TEMP_MIN_C,
                "transition_temp_max_C": TRANSITION_TEMP_MAX_C,
                "transition_RMSE_absorbance": np.nan,

                "low_intercept": np.nan,
                "low_intercept_SE": np.nan,
                "low_slope": np.nan,
                "low_slope_SE": np.nan,

                "high_intercept": np.nan,
                "high_intercept_SE": np.nan,
                "high_slope": np.nan,
                "high_slope_SE": np.nan,

                "n_points": np.nan,

                "fit_plot_png": "",
                "residual_plot_png": "",
                "blank_subtraction_plot_png": "",
                "measured_fit_csv": "",
                "smooth_fit_csv": "",
            }

            summary_rows.append(error_row)

        print("")

    summary_df = pd.DataFrame(summary_rows)

    combined_summary_path = output_dir / COMBINED_SUMMARY_CSV
    summary_df.to_csv(combined_summary_path, index=False)
    # Add actual retained temperatures and fit status after fitting completes.
    save_run_inputs(output_dir, summary_df=summary_df)

    # Remove previous van't Hoff outputs so skipped analyses cannot display stale results.
    for name in (VANT_HOFF_OUTPUT_CSV, VANT_HOFF_PLOT_PNG, VANT_HOFF_POINTS_CSV):
        (output_dir / name).unlink(missing_ok=True)
    if MAKE_VANT_HOFF_PLOT:
        make_vant_hoff_plot_from_summary(
            summary_df=summary_df,
            output_dir=output_dir,
        )

    print("All fits complete.")
    print(f"\nCombined summary saved as:\n  {combined_summary_path}")

    valid = summary_df[summary_df["status"] == "fit_success"].copy()

    if not valid.empty:
        print("\nQuick summary of successful fits:")
        print(f"  Mean dH = {valid['dH_kcal'].mean():.4f} kcal/mol")
        print(f"  SD dH = {valid['dH_kcal'].std(ddof=1):.4f} kcal/mol")
        print(f"  Mean dS = {valid['dS_cal_per_mol_K'].mean():.4f} cal/mol/K")
        print(f"  SD dS = {valid['dS_cal_per_mol_K'].std(ddof=1):.4f} cal/mol/K")
        print(f"  Mean dG37 = {valid['dG37_kcal'].mean():.4f} kcal/mol")
        print(f"  SD dG37 = {valid['dG37_kcal'].std(ddof=1):.4f} kcal/mol")
        print(f"  Tm at 1e-4 M = {valid['Tm_C_at_1e_minus_4_M'].mean():.2f} °C")
        print(f"  Mean RMSE = {valid['RMSE_absorbance'].mean():.6g}")
        print(f"  Median RMSE = {valid['RMSE_absorbance'].median():.6g}")

    return summary_df


# ============================================================
# FLEXIBLE MELTING DATA IMPORTER (CSV, TXT, TSV, DAT, PRN)
# Place this block ABOVE launch_gui() in EvansPyMelt.
# Output is always Cell1Temp,Cell1Abs,Cell2Temp,Cell2Abs,...
# ============================================================
import csv as _melt_csv
import re as _melt_re
from pathlib import Path as _MeltPath

_MELT_EXTENSIONS = {'.csv', '.txt', '.tsv', '.dat', '.prn'}


def _melt_normalize_header(text):
    return _melt_re.sub(r'[^a-z0-9]+', '', str(text).lower())


def _melt_float(text):
    try:
        value = float(str(text).strip().replace('D+', 'E+').replace('D-', 'E-'))
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _melt_split(line, delimiter=None):
    if delimiter == ',':
        return next(_melt_csv.reader([line]))
    if delimiter == ';':
        return next(_melt_csv.reader([line], delimiter=';'))
    if delimiter == '\t':
        return line.strip().split('\t')
    return _melt_re.split(r'\s+', line.strip())


def _melt_is_temp(header):
    h = _melt_normalize_header(header)
    return ('temp' in h or h in ('tc', 'tdegc', 'degc', 'celsius')) and 'rate' not in h


def _melt_is_abs(header):
    h = _melt_normalize_header(header)
    return ('abs' in h or h.startswith('od') or h in ('a260', 'a280', 'a'))


def _melt_clean_pair(temp, absorbance, source):
    temp = np.asarray(temp, dtype=float)
    absorbance = np.asarray(absorbance, dtype=float)
    mask = np.isfinite(temp) & np.isfinite(absorbance)
    temp, absorbance = temp[mask], absorbance[mask]
    if len(temp) < 10:
        raise ValueError(f'{source}: need at least 10 valid temperature/absorbance pairs.')
    if np.ptp(temp) < 2:
        raise ValueError(f'{source}: temperature varies by less than 2 °C. Check column selection.')
    if np.min(temp) < -100 or np.max(temp) > 300:
        raise ValueError(f'{source}: temperature values outside -100 to 300 °C; check units/columns.')
    if len(np.unique(temp)) < 5:
        raise ValueError(f'{source}: fewer than 5 unique temperatures.')
    order = np.argsort(temp, kind='stable')
    return temp[order], absorbance[order]


def _melt_pairs_from_frame(df, source):
    """Recognize paired-column or shared-temperature labeled tables."""
    if df.empty or len(df.columns) < 2:
        raise ValueError(f'{source}: no usable table.')
    names = list(df.columns)
    normalized = [_melt_normalize_header(c) for c in names]
    pairs = {}
    # Directly supported EvansPyMelt paired-column naming.
    for col, norm in zip(names, normalized):
        match = _melt_re.fullmatch(r'cell(\d+)(temp|temperature|abs|absorbance)', norm)
        if match:
            n = int(match.group(1))
            kind = 'temp' if match.group(2).startswith('temp') else 'abs'
            pairs.setdefault(n, {})[kind] = col
    if pairs:
        if any(set(p) != {'temp', 'abs'} for p in pairs.values()):
            raise ValueError(f'{source}: incomplete CellNTemp/CellNAbs pair(s).')
        return [_melt_clean_pair(df[p['temp']], df[p['abs']], f'{source} cell {n}')
                for n, p in sorted(pairs.items())]
    temp_cols = [c for c in names if _melt_is_temp(c)]
    abs_cols = [c for c in names if _melt_is_abs(c)]
    if len(temp_cols) == 1 and abs_cols:
        return [_melt_clean_pair(df[temp_cols[0]], df[c], f'{source} {c}') for c in abs_cols]
    if len(temp_cols) == len(abs_cols) and len(temp_cols) > 1:
        return [_melt_clean_pair(df[t], df[a], f'{source} {a}')
                for t, a in zip(temp_cols, abs_cols)]
    if len(names) == 2:
        return [_melt_clean_pair(df.iloc[:, 0], df.iloc[:, 1], source)]
    raise ValueError(
        f'{source}: cannot identify temperature and absorbance columns. '
        'Use explicit column names (Temperature, Abs1, Abs2 or Cell1Temp, Cell1Abs).'
    )


def _melt_read_one(path):
    """Import a text melt file, including unlabeled alternating Temp/Abs columns."""
    path = _MeltPath(path)
    if path.suffix.lower() not in _MELT_EXTENSIONS:
        raise ValueError(f'Unsupported extension: {path.suffix}')

    raw = path.read_bytes()
    if b'\x00' in raw[:512] and not (raw.startswith(b'\xff\xfe') or raw.startswith(b'\xfe\xff')):
        raise ValueError(f'{path.name}: binary PRN files are unsupported; export as text.')

    content = None
    for encoding in ('utf-8-sig', 'utf-16', 'cp1252'):
        try:
            content = raw.decode(encoding)
            break
        except UnicodeError:
            continue
    if content is None:
        raise ValueError(f'{path.name}: could not decode file.')

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f'{path.name}: file is empty.')

    candidates = []
    for delimiter in (',', '\t', ';', None):
        groups, current = [], []
        for index, line in enumerate(lines):
            parts = _melt_split(line, delimiter)
            values = [_melt_float(p) for p in parts]
            numeric = len(values) >= 2 and all(np.isfinite(values))
            if numeric:
                if current and len(values) != len(current[-1][1]):
                    groups.append(current)
                    current = []
                current.append((index, values))
            elif current:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        for group in groups:
            if len(group) >= 10:
                candidates.append((len(group), group, delimiter))

    if not candidates:
        raise ValueError(f'{path.name}: no numeric data table with at least 10 rows was found.')

    _, group, delimiter = max(candidates, key=lambda item: item[0])
    values = np.asarray([row for _, row in group], dtype=float)
    ncol = values.shape[1]

    # Use an explicit column header when one is present.
    first_index = group[0][0]
    if first_index > 0:
        possible = _melt_split(lines[first_index - 1], delimiter)
        if len(possible) == ncol and any(
            _melt_is_temp(h) or _melt_is_abs(h) for h in possible
        ):
            return _melt_pairs_from_frame(
                pd.DataFrame(values, columns=possible), path.name
            )

    if ncol == 2:
        return [_melt_clean_pair(values[:, 0], values[:, 1], path.name)]

    def looks_like_temperature(column):
        """Identify a smooth, mostly monotonic Celsius temperature ramp."""
        x = np.asarray(column, dtype=float)
        if len(x) < 10 or not np.all(np.isfinite(x)):
            return False
        if not (-30 <= np.min(x) <= 150 and -30 <= np.max(x) <= 150):
            return False
        if not (10 <= np.ptp(x) <= 180):
            return False
        differences = np.diff(x)
        if np.median(np.abs(differences)) > 5:
            return False
        rising = np.mean(differences >= -0.05)
        falling = np.mean(differences <= 0.05)
        return max(rising, falling) >= 0.90

    temp_indices = [i for i in range(ncol)
                    if looks_like_temperature(values[:, i])]

    if not temp_indices or temp_indices[0] != 0:
        raise ValueError(
            f'{path.name}: could not confidently identify the temperature columns. '
            'Please export labeled columns (e.g. Temp1 Abs1 Temp2 Abs2).'
        )

    if temp_indices == [0]:
        # Format: Temp, Abs1, Abs2, Abs3, ...
        return [
            _melt_clean_pair(values[:, 0], values[:, j],
                             f'{path.name} absorbance column {j+1}')
            for j in range(1, ncol)
        ]

    # Format: Temp1, Abs1, Temp2, Abs2, ...
    # Every even-positioned column must be a temperature ramp.
    expected = list(range(0, ncol, 2))
    if ncol % 2 == 0 and temp_indices == expected:
        return [
            _melt_clean_pair(values[:, j], values[:, j+1],
                             f'{path.name} pair {j//2+1}')
            for j in expected
        ]

    raise ValueError(
        f'{path.name}: detected temperature columns at positions '
        f'{[i+1 for i in temp_indices]}, but their arrangement is ambiguous. '
        'No curves were imported to avoid treating temperature as absorbance. '
        'Please use labeled columns (Temp1 Abs1 Temp2 Abs2).'
    )

def import_melting_files(paths, output_csv=None):
    """Convert one or several text instrument exports to EvansPyMelt paired CSV.

    Returns (output_path, number_of_cells). Original files are never modified.
    Files with 2-column temperature/absorbance curves can be selected together.
    """
    paths = [_MeltPath(p) for p in paths]
    if not paths:
        raise ValueError('Select at least one file.')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    pairs = []
    for path in paths:
        pairs.extend(_melt_read_one(path))
    if not pairs:
        raise ValueError('No melting curves were found.')
    if output_csv is None:
        name = paths[0].stem if len(paths) == 1 else 'Combined_melting_curves'

        # Save converted CSV alongside the original instrument file(s).
        output_csv = paths[0].parent / (name + '_EvansPyMelt.csv')
    output_csv = _MeltPath(output_csv)
    if output_csv.resolve() in [p.resolve() for p in paths]:
        raise ValueError('Will not overwrite an original input file.')
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = {}
    for n, (temp, abs_) in enumerate(pairs, start=1):
        columns[f'Cell{n}Temp'] = pd.Series(temp)
        columns[f'Cell{n}Abs'] = pd.Series(abs_)
    pd.DataFrame(columns).to_csv(output_csv, index=False)
    # Provenance: keep track of which source files were imported.
    report_path = output_csv.with_name(output_csv.stem + '_sources.txt')
    with report_path.open('w', encoding='utf-8') as out:
        out.write('EvansPyMelt imported sources\n')
        for p in paths:
            out.write(str(p.resolve()) + '\n')
        out.write(f'Imported curves: {len(pairs)}\n')
        out.write('Cell numbers are assigned in file-selection and column order.\n')
        out.write('Review sample numbering and blank selection before fitting.\n')
    return output_csv, len(pairs)


# ============================================================
# Tkinter GUI
# ============================================================

def launch_gui():
    import sys
    import queue
    import threading
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    # Give Windows a distinct taskbar identity before creating the window.
    if sys.platform == "win32":
        try:
            import ctypes
            set_app_id = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
            set_app_id.argtypes = [ctypes.c_wchar_p]
            set_app_id.restype = ctypes.c_long
            result = set_app_id("EvansLab.PyMelt.V8")
            if result != 0:
                print(f"PyMelt taskbar identity could not be set: {result:#x}")
        except (AttributeError, OSError) as exc:
            print(f"PyMelt taskbar identity could not be set: {exc}")

    root = tk.Tk()
    root.title("PyMelt")
    # Embedded PyMelt window icon (no external image required).
    root._pymelt_icon = tk.PhotoImage(master=root, data=(
        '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'
        'v73+P9I78HtnlV3HAAAAAElFTkSuQmCC'
    ))
    root.iconphoto(True, root._pymelt_icon)
    if sys.platform == "win32":
        import base64
        import tempfile
        # Keep a native Windows ICO available for the lifetime of the window.
        root._pymelt_icon_dir = tempfile.TemporaryDirectory(prefix="PyMelt_icon_")
        icon_path = Path(root._pymelt_icon_dir.name) / "PyMelt.ico"
        icon_path.write_bytes(base64.b64decode(
            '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'
            'AuBh0/h/CswAxoQR/R8AAAAASUVORK5CYII='
        ))
        try:
            root.iconbitmap(default=str(icon_path))
            root.iconbitmap(str(icon_path))
        except tk.TclError as exc:
            print(f"PyMelt native icon could not be set: {exc}")
    root.geometry("980x700")
    root.minsize(800, 560)

    # ========================================================
    # One scrollable page for both inputs and outputs
    # ========================================================
    outer = ttk.Frame(root)
    outer.pack(fill="both", expand=True)

    page_canvas = tk.Canvas(outer, highlightthickness=0)
    page_scroll = ttk.Scrollbar(outer, orient="vertical", command=page_canvas.yview)
    page = ttk.Frame(page_canvas, padding=10)
    page_window = page_canvas.create_window((0, 0), window=page, anchor="nw")
    page_canvas.configure(yscrollcommand=page_scroll.set)
    page_canvas.pack(side="left", fill="both", expand=True)
    page_scroll.pack(side="right", fill="y")
    page.columnconfigure(0, weight=1)

    def update_page_scrollregion(event=None):
        page_canvas.configure(scrollregion=page_canvas.bbox("all"))

    def resize_page(event):
        page_canvas.itemconfigure(page_window, width=event.width)

    page.bind("<Configure>", update_page_scrollregion)
    page_canvas.bind("<Configure>", resize_page)

    # ========================================================
    # Tk variables
    # ========================================================
    cwd_default = str(Path(WORKING_DIRECTORY)) if Path(WORKING_DIRECTORY).is_dir() else str(Path.cwd())
    v = {
        "input_csv": tk.StringVar(value=""),
        "working_directory": tk.StringVar(value=cwd_default),
        "output_folder": tk.StringVar(value=""),
        "experiment_name": tk.StringVar(value=EXPERIMENT_NAME),
        "detected_cells": tk.StringVar(value="No CSV scanned yet"),
        "cells": tk.StringVar(value=""),
        "blank_cell": tk.StringVar(value=""),
        "use_blank": tk.BooleanVar(value=USE_BLANK_SUBTRACTION),
        "model_type": tk.StringVar(value=MODEL_TYPE),
        "sequence_1": tk.StringVar(value=SEQUENCE_1),
        "sequence_2": tk.StringVar(value=SEQUENCE_2 or ""),
        "molecule_type": tk.StringVar(value=MOLECULE_TYPE),
        "path_length": tk.StringVar(value=str(PATH_LENGTH_CM)),
        "baseline_points": tk.StringVar(value=str(BASELINE_POINTS)),
        "fit_temp_step": tk.StringVar(value=str(FIT_TEMP_STEP_C)),
        "use_fit_temp_range": tk.BooleanVar(value=False),
        "fit_temp_min": tk.StringVar(value="0.0"),
        "fit_temp_max": tk.StringVar(value="100.0"),
        "transition_min": tk.StringVar(value="" if TRANSITION_TEMP_MIN_C is None else str(TRANSITION_TEMP_MIN_C)),
        "transition_max": tk.StringVar(value="" if TRANSITION_TEMP_MAX_C is None else str(TRANSITION_TEMP_MAX_C)),
        "make_fit_plots": tk.BooleanVar(value=MAKE_FIT_PLOTS),
        "make_residual_plots": tk.BooleanVar(value=MAKE_RESIDUAL_PLOTS),
        "make_blank_plots": tk.BooleanVar(value=MAKE_BLANK_SUBTRACTION_PLOTS),
        "summary_csv": tk.StringVar(value=COMBINED_SUMMARY_CSV),
        "use_end_abs": tk.BooleanVar(value=USE_END_ABSORBANCE_FOR_EACH_CELL),
        "use_blank_abs_conc": tk.BooleanVar(value=USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION),
        "manual_conc": tk.StringVar(value="" if MANUAL_TOTAL_STRAND_CONCENTRATION_M is None else str(MANUAL_TOTAL_STRAND_CONCENTRATION_M)),
        "initial_dh": tk.StringVar(value=str(INITIAL_DH_KCAL)),
        "initial_ds": tk.StringVar(value=str(INITIAL_DS_CAL)),
        "dh_lower": tk.StringVar(value=str(DH_LOWER_KCAL)),
        "dh_upper": tk.StringVar(value=str(DH_UPPER_KCAL)),
        "ds_lower": tk.StringVar(value=str(DS_LOWER_CAL)),
        "ds_upper": tk.StringVar(value=str(DS_UPPER_CAL)),
        "low_i_lower": tk.StringVar(value=str(LOW_BASELINE_INTERCEPT_LOWER)),
        "low_i_upper": tk.StringVar(value=str(LOW_BASELINE_INTERCEPT_UPPER)),
        "low_s_lower": tk.StringVar(value=str(LOW_BASELINE_SLOPE_LOWER)),
        "low_s_upper": tk.StringVar(value=str(LOW_BASELINE_SLOPE_UPPER)),
        "high_i_lower": tk.StringVar(value=str(HIGH_BASELINE_INTERCEPT_LOWER)),
        "high_i_upper": tk.StringVar(value=str(HIGH_BASELINE_INTERCEPT_UPPER)),
        "high_s_lower": tk.StringVar(value=str(HIGH_BASELINE_SLOPE_LOWER)),
        "high_s_upper": tk.StringVar(value=str(HIGH_BASELINE_SLOPE_UPPER)),
        "reference_tm_conc": tk.StringVar(value=str(REFERENCE_TM_CONCENTRATION_M)),
        "vant_results": tk.StringVar(value=VANT_HOFF_OUTPUT_CSV),
        "vant_plot": tk.StringVar(value=VANT_HOFF_PLOT_PNG),
        "vant_points": tk.StringVar(value=VANT_HOFF_POINTS_CSV),
    }

    detected_cells_state = []
    cell_data_state = {}       # cell -> (temperature, absorbance)
    cell_ranges_state = {}     # cell -> {low: StringVar, high: StringVar}
    preview_canvases = []     # keep canvas references alive
    scanned_path_state = [None]

    def entry(parent, r, c, label, var, browse=None, width=None):
        ttk.Label(parent, text=label).grid(row=r, column=c, sticky="w", padx=(6, 4), pady=3)
        f = ttk.Frame(parent)
        f.grid(row=r, column=c + 1, sticky="ew", padx=(0, 8), pady=3)
        f.columnconfigure(0, weight=1)
        e = ttk.Entry(f, textvariable=var, width=width)
        e.grid(row=0, column=0, sticky="ew")
        if browse:
            ttk.Button(f, text="Browse…", command=browse).grid(row=0, column=1, padx=(5, 0))
        return e

    def combo(parent, r, c, label, var, values, state="readonly"):
        ttk.Label(parent, text=label).grid(row=r, column=c, sticky="w", padx=(6, 4), pady=3)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state=state)
        cb.grid(row=r, column=c + 1, sticky="ew", padx=(0, 8), pady=3)
        return cb

    def check(parent, r, c, text, var, command=None):
        ttk.Checkbutton(parent, text=text, variable=var, command=command).grid(
            row=r, column=c, columnspan=2, sticky="w", padx=6, pady=3
        )

    def section(title, row):
        f = ttk.LabelFrame(input_frame, text=title, padding=6)
        f.grid(row=row, column=0, sticky="ew", padx=4, pady=4)
        for c in range(4):
            f.columnconfigure(c, weight=1 if c in (1, 3) else 0)
        return f

    # ========================================================
    # Inputs
    # ========================================================
    input_outer = ttk.LabelFrame(page, text="Inputs", padding=6)
    input_outer.grid(row=0, column=0, sticky="ew", pady=(0, 2))
    input_outer.columnconfigure(0, weight=1)
    # Inputs have their own notebook: general settings and individual fit ranges.
    input_nb = ttk.Notebook(input_outer)
    input_nb.grid(row=0, column=0, sticky="ew")
    input_frame = ttk.Frame(input_nb, padding=4)
    rangetab = ttk.Frame(input_nb, padding=4)
    input_nb.add(input_frame, text="General settings")
    input_nb.add(rangetab, text="Temperature ranges")
    instructions_tab = ttk.Frame(input_nb, padding=4)
    input_nb.add(instructions_tab, text="Instructions for Use")
    input_frame.columnconfigure(0, weight=1)

    def browse_csv():
        """Select regular CSV or import legacy instrument PRN/TXT/DAT files."""
        current = v["input_csv"].get().strip()
        initialdir = str(Path(current).parent) if current else v["working_directory"].get()
        paths = filedialog.askopenfilenames(
            initialdir=initialdir,
            title="Select melting instrument file(s)",
            filetypes=[("Melting data", "*.csv *.prn *.txt *.tsv *.dat"),
                       ("All files", "*.*")],
        )
        if not paths:
            return
        try:
            # For existing EvansPyMelt CSVs, retain the original input file.
            if len(paths) == 1 and Path(paths[0]).suffix.lower() == ".csv":
                try:
                    detect_cells_in_paired_csv(paths[0])
                    converted = Path(paths[0])
                except ValueError:
                    converted, count = import_melting_files(paths)
                    messagebox.showinfo("Data converted", f"Imported {count} curve(s).\nSaved: {converted}")
            else:
                converted, count = import_melting_files(paths)
                messagebox.showinfo(
                    "Data converted",
                    f"Imported {count} curve(s) into a standard CSV.\n"
                    f"Saved: {converted}\n\n"
                    "Please verify the cell numbering and blank selection."
                )
            v["input_csv"].set(str(converted))
            v["working_directory"].set(str(converted.parent))
            v["experiment_name"].set(Path(paths[0]).stem if len(paths) == 1 else "Combined_melting_curves")
        except Exception as exc:
            messagebox.showerror("Could not import melting data", str(exc))

    def browse_output():
        initial = v["working_directory"].get() or cwd_default
        d = filedialog.askdirectory(initialdir=initial)
        if d:
            v["output_folder"].set(d)

    class DualRangeSlider(tk.Canvas):
        """Simple two-handle range slider tied to two StringVars."""
        def __init__(self, master, low_var, high_var, minimum=0.0, maximum=100.0,
                     on_change=None, **kwargs):
            super().__init__(master, height=52, highlightthickness=0, **kwargs)
            self.low_var = low_var
            self.high_var = high_var
            self.minimum = float(minimum)
            self.maximum = float(maximum)
            self.active = None
            self.on_change = on_change
            self.bind("<Configure>", lambda e: self.redraw())
            self.bind("<Button-1>", self.press)
            self.bind("<B1-Motion>", self.drag)
            low_var.trace_add("write", lambda *_: self.changed())
            high_var.trace_add("write", lambda *_: self.changed())

        def changed(self):
            self.redraw()
            if self.on_change is not None:
                self.on_change()

        def set_limits(self, minimum, maximum, set_values=True):
            self.minimum = float(minimum)
            self.maximum = float(maximum)
            if set_values:
                self.low_var.set(f"{self.minimum:.3f}")
                self.high_var.set(f"{self.maximum:.3f}")
            self.redraw()

        def x_from_value(self, value):
            w = max(self.winfo_width(), 200)
            left, right = 16, w - 16
            span = max(self.maximum - self.minimum, 1e-12)
            return left + (float(value) - self.minimum) / span * (right - left)

        def value_from_x(self, x):
            w = max(self.winfo_width(), 200)
            left, right = 16, w - 16
            x = min(max(x, left), right)
            frac = (x - left) / max(right - left, 1)
            return self.minimum + frac * (self.maximum - self.minimum)

        def values(self):
            try:
                lo = float(self.low_var.get())
                hi = float(self.high_var.get())
            except Exception:
                lo, hi = self.minimum, self.maximum
            return lo, hi

        def press(self, event):
            lo, hi = self.values()
            self.active = "low" if abs(event.x - self.x_from_value(lo)) <= abs(event.x - self.x_from_value(hi)) else "high"
            self.drag(event)

        def drag(self, event):
            value = self.value_from_x(event.x)
            lo, hi = self.values()
            if self.active == "low":
                value = min(value, hi)
                self.low_var.set(f"{value:.3f}")
            else:
                value = max(value, lo)
                self.high_var.set(f"{value:.3f}")
            # Each slider directly controls only its own cell.

        def redraw(self):
            self.delete("all")
            w = max(self.winfo_width(), 200)
            y = 20
            x1, x2 = 16, w - 16
            lo, hi = self.values()
            lo = min(max(lo, self.minimum), self.maximum)
            hi = min(max(hi, self.minimum), self.maximum)
            lx, hx = self.x_from_value(lo), self.x_from_value(hi)
            self.create_line(x1, y, x2, y, width=3)
            self.create_line(lx, y, hx, y, width=6)
            self.create_oval(lx-7, y-7, lx+7, y+7, fill="white", outline="black", width=2)
            self.create_oval(hx-7, y-7, hx+7, y+7, fill="white", outline="black", width=2)
            self.create_text(x1, 40, text=f"{self.minimum:.1f}", anchor="w")
            self.create_text(x2, 40, text=f"{self.maximum:.1f}", anchor="e")

    s = section("Data file", 0)
    entry(s, 0, 0, "Input file / imported CSV", v["input_csv"], browse_csv)
    entry(s, 1, 0, "Output folder", v["output_folder"], browse_output)
    entry(s, 1, 2, "Experiment name", v["experiment_name"])

    ttk.Button(s, text="Read cells from CSV", command=lambda: scan_csv()).grid(
        row=2, column=0, padx=6, pady=6, sticky="w"
    )
    ttk.Label(s, textvariable=v["detected_cells"]).grid(
        row=2, column=1, columnspan=3, sticky="w", padx=6, pady=6
    )

    entry(s, 3, 0, "Cells to analyze", v["cells"])
    blank_combo = combo(s, 3, 2, "Blank cell", v["blank_cell"], [])
    #check(s, 4, 0, "Use blank subtraction", v["use_blank"])
    ttk.Label(
        s,
        text="Choose CSV, PRN, TXT, TSV or DAT. Imports are converted to paired-column CSV; review cell and blank assignments.",
    ).grid(row=5, column=0, columnspan=4, sticky="w", padx=6, pady=(2, 6))

    s = section("Model and sequence", 1)
    combo(s, 0, 0, "Model type", v["model_type"], ["hairpin", "self_complementary", "nonself_complementary"])
    combo(s, 0, 2, "Molecule type", v["molecule_type"], ["DNA", "RNA"])
    entry(s, 1, 0, "Sequence 1", v["sequence_1"])
    seq2 = entry(s, 1, 2, "Sequence 2", v["sequence_2"])
    entry(s, 2, 0, "Path length (cm)", v["path_length"])
    #entry(s, 2, 2, "Reference Tm conc. (M)", v["reference_tm_conc"])

    def update_seq2(*_):
        seq2.configure(state="normal" if v["model_type"].get() == "nonself_complementary" else "disabled")
    v["model_type"].trace_add("write", update_seq2)
    update_seq2()

    s = section("Fitting and output", 2)
    ttk.Label(s, text="After reading the CSV, choose a separate temperature range for each cell in the Inputs > Temperature ranges tab.",
              wraplength=850).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=6)
    #entry(s, 3, 0, "Transition min (°C)", v["transition_min"])
    #entry(s, 3, 2, "Transition max (°C)", v["transition_max"])
    #check(s, 4, 0, "Make fit plots", v["make_fit_plots"])
    #check(s, 4, 2, "Make residual plots", v["make_residual_plots"])
    #check(s, 5, 0, "Make blank-subtraction plots", v["make_blank_plots"])
    #entry(s, 6, 0, "Summary CSV", v["summary_csv"])

    #s = section("Concentration", 3)
    #check(s, 0, 0, "Use end absorbance for each cell", v["use_end_abs"])
    #check(s, 0, 2, "Use blank-subtracted absorbance for concentration", v["use_blank_abs_conc"])
    #entry(s, 1, 0, "Manual total strand concentration (M)", v["manual_conc"])

    s = section("Initial guesses and bounds", 4)
    entry(s, 0, 0, "Initial dH (kcal/mol)", v["initial_dh"])
    entry(s, 0, 2, "Initial dS (cal/mol/K)", v["initial_ds"])
    #entry(s, 1, 0, "dH lower", v["dh_lower"])
    #entry(s, 1, 2, "dH upper", v["dh_upper"])
    #entry(s, 2, 0, "dS lower", v["ds_lower"])
    #entry(s, 2, 2, "dS upper", v["ds_upper"])
    #entry(s, 3, 0, "Low baseline intercept lower", v["low_i_lower"])
    #entry(s, 3, 2, "Low baseline intercept upper", v["low_i_upper"])
    #entry(s, 4, 0, "Low baseline slope lower", v["low_s_lower"])
    #entry(s, 4, 2, "Low baseline slope upper", v["low_s_upper"])
    #entry(s, 5, 0, "High baseline intercept lower", v["high_i_lower"])
    #entry(s, 5, 2, "High baseline intercept upper", v["high_i_upper"])
    #entry(s, 6, 0, "High baseline slope lower", v["high_s_lower"])
    #entry(s, 6, 2, "High baseline slope upper", v["high_s_upper"])

    #s = section("van't Hoff output names", 5)
    #entry(s, 0, 0, "Results CSV", v["vant_results"])
    #entry(s, 0, 2, "Plot PNG", v["vant_plot"])
    #entry(s, 1, 0, "Points CSV", v["vant_points"])

    controls = ttk.Frame(input_frame, padding=(4, 8))
    controls.grid(row=6, column=0, sticky="ew")
    status = tk.StringVar(value="Ready")
    run = ttk.Button(controls, text="Run Analysis")
    run.pack(side="left")
    ttk.Label(controls, textvariable=status).pack(side="left", padx=12)

    def cells_from_text(text):
        parts = [z for z in text.replace(";", ",").replace(" ", ",").split(",") if z]
        if not parts:
            raise ValueError("Cells to analyze cannot be empty.")
        return sorted(set(int(z) for z in parts))

    def optfloat(text):
        text = text.strip()
        return None if not text else float(text)

    def scan_csv():
        nonlocal detected_cells_state
        try:
            path_text = v["input_csv"].get().strip()
            if not path_text:
                raise ValueError("Select an input CSV first.")
            path = Path(path_text)
            cells_found, mapping = detect_cells_in_paired_csv(path)
            detected_cells_state = cells_found
            v["detected_cells"].set("Detected cells: " + ", ".join(map(str, cells_found)))
            blank_combo.configure(values=[str(c) for c in cells_found])

            current_blank = v["blank_cell"].get().strip()
            if not current_blank or int(current_blank) not in cells_found:
                v["blank_cell"].set(str(cells_found[-1]))

            blank = int(v["blank_cell"].get())
            analysis_cells = [c for c in cells_found if c != blank]
            v["cells"].set(", ".join(map(str, analysis_cells)))

            df = pd.read_csv(path)
            cell_data_state.clear()
            scanned_path_state[0] = str(path.resolve())
            for c in cells_found:
                pair = mapping[c]
                T, A = clean_input_data(df, pair["temp"], pair["abs"])
                cell_data_state[c] = (T, A)
            build_range_previews()
            input_nb.select(rangetab)

            v["working_directory"].set(str(path.parent))
            if not v["experiment_name"].get().strip() or v["experiment_name"].get() == EXPERIMENT_NAME:
                v["experiment_name"].set(path.stem)

            messagebox.showinfo(
                "CSV scanned",
                f"Found {len(cells_found)} complete cell pair(s):\n" + ", ".join(f"Cell{c}" for c in cells_found),
            )
        except Exception as exc:
            messagebox.showerror("Could not read CSV", str(exc))

    def blank_changed(*_):
        if not detected_cells_state:
            return
        try:
            blank = int(v["blank_cell"].get())
        except Exception:
            return
        v["cells"].set(", ".join(str(c) for c in detected_cells_state if c != blank))

    v["blank_cell"].trace_add("write", blank_changed)

    # ========================================================
    # Outputs
    # ========================================================
    output = ttk.LabelFrame(page, text="Outputs", padding=6, height=540)
    output.grid(row=1, column=0, sticky="ew", pady=(0, 10))
    output.grid_propagate(False)
    output.rowconfigure(0, weight=1)
    output.columnconfigure(0, weight=1)

    output_nb = ttk.Notebook(output)
    output_nb.grid(row=0, column=0, sticky="nsew")
    logtab, sumtab, plottab, vantab = (ttk.Frame(output_nb) for _ in range(4))
    output_nb.add(logtab, text="Run log")
    output_nb.add(sumtab, text="Fit summary")
    output_nb.add(plottab, text="Fit plots")
    output_nb.add(vantab, text="van't Hoff")

    logtab.rowconfigure(0, weight=1); logtab.columnconfigure(0, weight=1)
    log = tk.Text(logtab, wrap="word", height=20)
    ls = ttk.Scrollbar(logtab, orient="vertical", command=log.yview)
    log.configure(yscrollcommand=ls.set)
    log.grid(row=0, column=0, sticky="nsew"); ls.grid(row=0, column=1, sticky="ns")

    # Embedded instructions: no external text file is needed in the executable.
    instructions_tab.columnconfigure(0, weight=1)
    instructions_tab.rowconfigure(1, weight=1)
    ttk.Label(instructions_tab,
              text="EvansPyMelt user guide — included with the application.",
              wraplength=850).grid(row=0, column=0, sticky="w", padx=8, pady=(5, 8))
    guide_frame = ttk.Frame(instructions_tab)
    guide_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
    guide_frame.columnconfigure(0, weight=1)
    guide_frame.rowconfigure(0, weight=1)
    guide_text = tk.Text(guide_frame, wrap="word", height=12, font=("TkDefaultFont", 10))
    guide_scroll = ttk.Scrollbar(guide_frame, orient="vertical", command=guide_text.yview)
    guide_text.configure(yscrollcommand=guide_scroll.set)
    guide_text.grid(row=0, column=0, sticky="nsew")
    guide_scroll.grid(row=0, column=1, sticky="ns")
    guide_content = "EVANSPYMELT — INSTRUCTIONS FOR USE\n================================================\n\nOVERVIEW\nEvansPyMelt analyzes optical melting curves from nucleic-acid samples. It imports raw optical melting data and allows each sample to have its own temperature range, and fits the data in that temperature range to a selected thermodynamic model. Review all settings and fitted curves before using reported values for scientific interpretation.\n\n1. START THE PROGRAM\nWhen running from Python, the program requires numpy, pandas, scipy, matplotlib, and tkinter. Packaged applications include the required runtime and libraries. The main window contains Inputs and Outputs sections. Inside Inputs, use General settings, Temperature ranges, and Instructions for Use.\n\n2. IMPORT MELTING DATA\nIn Inputs > General settings, click Browse beside Input CSV. Select a compatible .csv or .prn file; multiple individual .txt files can also be selected. .prn or .txt files are then converted into a standard CSV format. EvansPyMelt expects temperature and absorbance columns in pairs such as: Cell1Temp, Cell1Abs, Cell2Temp, Cell2Abs, etc. For an unlabeled legacy PRN, the importer attempts to recognize alternating temperature/absorbance columns or a shared temperature column. Verify the resulting cell assignments.\n\n3. SCAN CELLS AND CHOOSE TEMPERATURE RANGES\nClick Read cells from CSV to detect samples and display their plots in the temperature ranges tab. Each detected cell has an absorbance-versus-temperature plot and individual Start/End controls. Move the handles or type start and end temperatures; the dashed vertical lines indicate the boundaries. Only measurements inside the selected range are used for each sample fit. Check that both low- and high-temperature baseline regions remain sufficiently represented. The blank is used for subtraction and is not normally analyzed as a sample.\n\n4. ENTER BLANK CELL NUMBER, MODEL, AND SEQUENCE INFORMATION\nSelect hairpin, self_complementary, or nonself_complementary, and choose DNA or RNA. Enter Sequence 1. For a nonself_complementary duplex, also enter Sequence 2. Verify the optical path length. The calculations use thermodynamic parameters for the FORMATION direction; negative enthalpy and entropy values are normally expected for favorable folding/duplex formation under the implemented model. Check that the proposed blank cell is correct. The blank is typically the last detected cell by default; do not assume this is always correct. The Cells to analyze field lists the selected samples. Do not include the blank among the cells to analyze when blank subtraction is enabled.\n\n5. REVIEW INITIAL GUESSES\nUnder General settings, review the initial dH (kcal/mol) and initial dS (cal/mol/K). These are starting values for the optimizer, not fixed results. Some options are configured as code constants in the current version. Keep a record of your chosen model and concentration assumptions.\n\n6. RUN ANALYSIS\nBefore re-analysis, save and close previous result files in Excel, Numbers, or other applications. Confirm the overwrite warning. If a file cannot be updated, close it and rerun. Click Run Analysis. The software fits the selected samples and writes output files to the chosen output folder (or the program's default output folder when none is specified). A sample may fail while other samples continue; review the Run log for errors, numerical problems, and warnings.\n\n7. REVIEW RESULTS\nOutputs > Fit summary provides thermodynamic values for each sample, as well as a quick summary table for all of the thermodynamic parameters, as well as RMSE and R^2 values to show goodness of fit for the fitted curves. Outputs > Fit plots displays plots of the raw data (blue dots) and fit curve (red curve) to inspect the raw and fit curves, as well as the residual behavior. Outputs > van't Hoff displays a 1/Tm vs ln(Ct) plot for duplex systems to check for a 2-state system. Inspect residuals, fitted temperature ranges, and the reasonableness of parameters. A converged fit with RMSE greater than 0.001 absorbance units is flagged in the Fit status column. Its results and plots remain available, but it is excluded from aggregate statistics and van't Hoff analysis. RMSE equal to 0.001 passes this cutoff. Passing does not prove a valid two-state fit.\n\n8. FIND SAVED FILES\nThe output folder (named or selected in the input section) contains the combined fit summary, experiment-specific per-cell files and figures, and an analysis-inputs CSV. The input file records model choices, starting parameter guesses, bounds, and each cell's selected and actual fitted temperature limits. Imported data files do not replace the original instrument exports.\n\n9. TROUBLESHOOTING\n- No cells detected: Check that the imported table contains valid temperature/absorbance pairs and rerun Read cells from CSV.\n- A temperature column appears as a melt curve: Use the latest importer and verify that the source file has alternating or explicitly labeled temperature/absorbance columns.\n- Blank-range warning: Check whether the blank temperature range covers the sample adequately. Small endpoint mismatches are tolerated; larger mismatches must be corrected.\n- Fit fails: Review the selected temperature window, number of points, sequence/model choices, concentration assumptions, and initial parameter guesses.\n- Missing van't Hoff plot: This analysis only applies to duplex models. Hairpin models do not use the Van't Hoff analysis.\n- GUI appears too small: Resize the window or use the page and per-cell scrollbars. The opening dimensions are intentionally compact."
    guide_text.insert("1.0", guide_content)
    guide_text.configure(state="disabled")

    # One live graph and independent pair of sliders per cell.
    rangetab.rowconfigure(1, weight=1)
    rangetab.columnconfigure(0, weight=1)
    ttk.Label(rangetab, text="Move the two handles for each sample. Dashed vertical lines mark the fit window. "
              "Only points between those lines will be fitted.", wraplength=1000).grid(
                  row=0, column=0, sticky="w", padx=10, pady=8)
    range_canvas = tk.Canvas(rangetab, highlightthickness=0, height=315)
    range_scroll = ttk.Scrollbar(rangetab, orient="vertical", command=range_canvas.yview)
    range_contents = ttk.Frame(range_canvas)
    range_window = range_canvas.create_window((0, 0), window=range_contents, anchor="nw")
    range_canvas.configure(yscrollcommand=range_scroll.set)
    range_canvas.grid(row=1, column=0, sticky="nsew")
    range_scroll.grid(row=1, column=1, sticky="ns")
    range_contents.columnconfigure(0, weight=1)
    range_contents.bind("<Configure>", lambda e: range_canvas.configure(scrollregion=range_canvas.bbox("all")))
    range_canvas.bind("<Configure>", lambda e: range_canvas.itemconfigure(range_window, width=e.width))

    def build_range_previews():
        for child in range_contents.winfo_children():
            child.destroy()
        preview_canvases.clear()
        cell_ranges_state.clear()
        for row, cell in enumerate(sorted(cell_data_state)):
            T, A = cell_data_state[cell]
            if len(T) < 2 or T.min() >= T.max():
                continue
            lo_var = tk.StringVar(value=str(float(T.min())))
            hi_var = tk.StringVar(value=str(float(T.max())))
            cell_ranges_state[cell] = {"low": lo_var, "high": hi_var}
            frame = ttk.LabelFrame(range_contents, text=f"Cell {cell}", padding=5)
            frame.grid(row=row, column=0, sticky="ew", padx=8, pady=5)
            frame.columnconfigure(0, weight=1)
            fig = Figure(figsize=(8.0, 2.6), dpi=90)
            ax = fig.add_subplot(111)
            ax.plot(T, A, color="tab:blue", linewidth=1.3, label="Raw absorbance")
            ax.set_xlabel("Temperature (°C)")
            ax.set_ylabel("Absorbance")
            ax.set_xlim(float(T.min()), float(T.max()))
            line_low = ax.axvline(T.min(), color="tab:green", linestyle="--", linewidth=1.6)
            line_high = ax.axvline(T.max(), color="tab:red", linestyle="--", linewidth=1.6)
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.draw()
            canvas.get_tk_widget().grid(row=0, column=0, sticky="ew")
            preview_canvases.append(canvas)
            control = ttk.Frame(frame)
            control.grid(row=1, column=0, sticky="ew", padx=8, pady=3)
            control.columnconfigure(2, weight=1)
            ttk.Label(control, text="Start (°C)").grid(row=0, column=0)
            ttk.Entry(control, textvariable=lo_var, width=10).grid(row=0, column=1, padx=5)
            ttk.Label(control, text="End (°C)").grid(row=0, column=3, padx=(7, 0))
            ttk.Entry(control, textvariable=hi_var, width=10).grid(row=0, column=4, padx=5)

            def update_lines(low=lo_var, high=hi_var, low_line=line_low,
                             high_line=line_high, plot_canvas=canvas, axes=ax):
                try:
                    a, b = float(low.get()), float(high.get())
                    if np.isfinite(a) and np.isfinite(b):
                        low_line.set_xdata([a, a]); high_line.set_xdata([b, b])
                        plot_canvas.draw_idle()
                except ValueError:
                    pass  # Text entry may temporarily be empty while edited.

            slider = DualRangeSlider(control, lo_var, hi_var,
                                     minimum=T.min(), maximum=T.max(), on_change=update_lines)
            slider.grid(row=0, column=2, sticky="ew", padx=6)
            ttk.Button(control, text="Full range",
                       command=lambda low=lo_var, high=hi_var, t=T: (
                           low.set(str(float(t.min()))), high.set(str(float(t.max()))))).grid(
                               row=0, column=5, padx=5)

    # Fit summary table + quick summary
    sumtab.rowconfigure(0, weight=1); sumtab.rowconfigure(2, weight=2); sumtab.columnconfigure(0, weight=1)
    tree = ttk.Treeview(sumtab, show="headings")
    tv = ttk.Scrollbar(sumtab, orient="vertical", command=tree.yview)
    th = ttk.Scrollbar(sumtab, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=tv.set, xscrollcommand=th.set)
    tree.grid(row=0, column=0, sticky="nsew"); tv.grid(row=0, column=1, sticky="ns"); th.grid(row=1, column=0, sticky="ew")
    quick_summary_text = tk.Text(sumtab, height=11, wrap="word")
    quick_summary_text.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=(8, 5))

    # Fit plots gallery
    plottab.rowconfigure(0, weight=1); plottab.columnconfigure(0, weight=1)
    plot_canvas = tk.Canvas(plottab, highlightthickness=0)
    plot_scrollbar = ttk.Scrollbar(plottab, orient="vertical", command=plot_canvas.yview)
    plot_frame = ttk.Frame(plot_canvas)
    plot_window = plot_canvas.create_window((0, 0), window=plot_frame, anchor="nw")
    plot_canvas.configure(yscrollcommand=plot_scrollbar.set)
    plot_canvas.grid(row=0, column=0, sticky="nsew"); plot_scrollbar.grid(row=0, column=1, sticky="ns")
    plot_frame.columnconfigure(0, weight=1); plot_frame.columnconfigure(1, weight=1)
    plot_frame.bind("<Configure>", lambda e: plot_canvas.configure(scrollregion=plot_canvas.bbox("all")))
    plot_canvas.bind("<Configure>", lambda e: plot_canvas.itemconfigure(plot_window, width=e.width))

    # van't Hoff tab: summary, plot, and values table
    vantab.rowconfigure(1, weight=3); vantab.rowconfigure(2, weight=1); vantab.columnconfigure(0, weight=1)
    vant_info = ttk.Label(vantab, text="Run a duplex analysis to generate a van't Hoff plot.", justify="left")
    vant_info.grid(row=0, column=0, sticky="w", padx=10, pady=8)
    vant_plot_holder = ttk.Frame(vantab)
    vant_plot_holder.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
    vant_plot_holder.rowconfigure(0, weight=1); vant_plot_holder.columnconfigure(0, weight=1)
    vant_table_frame = ttk.LabelFrame(vantab, text="van't Hoff values", padding=6)
    vant_table_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 8))
    vant_table_frame.rowconfigure(0, weight=1); vant_table_frame.columnconfigure(0, weight=1)
    vant_tree = ttk.Treeview(vant_table_frame, show="headings")
    vant_y = ttk.Scrollbar(vant_table_frame, orient="vertical", command=vant_tree.yview)
    vant_x = ttk.Scrollbar(vant_table_frame, orient="horizontal", command=vant_tree.xview)
    vant_tree.configure(yscrollcommand=vant_y.set, xscrollcommand=vant_x.set)
    vant_tree.grid(row=0, column=0, sticky="nsew"); vant_y.grid(row=0, column=1, sticky="ns"); vant_x.grid(row=1, column=0, sticky="ew")

    # ========================================================
    # Apply GUI values to analysis globals
    # ========================================================
    def apply():
        global WORKING_DIRECTORY, INPUT_CSV, INPUT_FOLDER, OUTPUT_FOLDER, EXPERIMENT_NAME, CELLS_TO_ANALYZE
        global MODEL_TYPE, SEQUENCE_1, SEQUENCE_2, MOLECULE_TYPE, PATH_LENGTH_CM, REFERENCE_TM_CONCENTRATION_M
        global BASELINE_POINTS, FIT_TEMP_STEP_C, FIT_TEMP_MIN_C, FIT_TEMP_MAX_C, TRANSITION_TEMP_MIN_C, TRANSITION_TEMP_MAX_C
        global MAKE_FIT_PLOTS, MAKE_RESIDUAL_PLOTS, MAKE_BLANK_SUBTRACTION_PLOTS, COMBINED_SUMMARY_CSV
        global USE_END_ABSORBANCE_FOR_EACH_CELL, USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION, MANUAL_TOTAL_STRAND_CONCENTRATION_M
        global CONCENTRATION_REQUIRED, CALCULATE_CONCENTRATION_FROM_ABSORBANCE, USE_BLANK_SUBTRACTION, BLANK_CELL
        global INITIAL_DH_KCAL, INITIAL_DS_CAL, DH_LOWER_KCAL, DH_UPPER_KCAL, DS_LOWER_CAL, DS_UPPER_CAL
        global LOW_BASELINE_INTERCEPT_LOWER, LOW_BASELINE_INTERCEPT_UPPER, LOW_BASELINE_SLOPE_LOWER, LOW_BASELINE_SLOPE_UPPER
        global HIGH_BASELINE_INTERCEPT_LOWER, HIGH_BASELINE_INTERCEPT_UPPER, HIGH_BASELINE_SLOPE_LOWER, HIGH_BASELINE_SLOPE_UPPER
        global MAKE_VANT_HOFF_PLOT, VANT_HOFF_OUTPUT_CSV, VANT_HOFF_PLOT_PNG, VANT_HOFF_POINTS_CSV
        global CELL_FIT_RANGES

        input_path = Path(v["input_csv"].get().strip())
        if not input_path.is_file():
            raise ValueError(f"Input CSV does not exist: {input_path}")
        detected, _ = detect_cells_in_paired_csv(input_path)
        if scanned_path_state[0] != str(input_path.resolve()):
            raise ValueError("The input CSV has changed. Click 'Read cells from CSV' again.")

        INPUT_CSV = str(input_path.resolve())
        WORKING_DIRECTORY = str(input_path.parent.resolve())
        INPUT_FOLDER = WORKING_DIRECTORY

        output_text = v["output_folder"].get().strip() or "PublicDisplay"
        output_path = Path(output_text)
        if not output_path.is_absolute():
            output_path = input_path.parent / output_path
        OUTPUT_FOLDER = str(output_path.resolve())

        EXPERIMENT_NAME = v["experiment_name"].get().strip() or input_path.stem
        BLANK_CELL = int(v["blank_cell"].get()) if v["blank_cell"].get().strip() else detected[-1]
        USE_BLANK_SUBTRACTION = v["use_blank"].get()
        if USE_BLANK_SUBTRACTION and BLANK_CELL not in detected:
            raise ValueError(f"Blank cell {BLANK_CELL} is not one of the detected cells: {detected}")

        CELLS_TO_ANALYZE = cells_from_text(v["cells"].get())
        if USE_BLANK_SUBTRACTION:
            CELLS_TO_ANALYZE = [c for c in CELLS_TO_ANALYZE if c != BLANK_CELL]
        missing = [c for c in CELLS_TO_ANALYZE if c not in detected]
        if missing:
            raise ValueError(f"Requested cell(s) not present in CSV: {missing}")
        if not CELLS_TO_ANALYZE:
            raise ValueError("No sample cells remain to analyze after excluding the blank.")

        MODEL_TYPE = v["model_type"].get()
        SEQUENCE_1 = v["sequence_1"].get().strip()
        SEQUENCE_2 = v["sequence_2"].get().strip() or None
        MOLECULE_TYPE = v["molecule_type"].get()
        PATH_LENGTH_CM = float(v["path_length"].get())
        REFERENCE_TM_CONCENTRATION_M = float(v["reference_tm_conc"].get())
        BASELINE_POINTS = int(v["baseline_points"].get())
        FIT_TEMP_STEP_C = float(v["fit_temp_step"].get())
        if BASELINE_POINTS < 2 or FIT_TEMP_STEP_C <= 0 or PATH_LENGTH_CM <= 0:
            raise ValueError("Baseline points must be at least 2; temperature step and path length must be positive.")

        # The full-resolution vectors are trimmed separately in analyze_one_cell.
        FIT_TEMP_MIN_C = None
        FIT_TEMP_MAX_C = None
        if not cell_ranges_state:
            raise ValueError("Click 'Read cells from CSV' to configure cell-specific temperature ranges first.")
        CELL_FIT_RANGES = {}
        for c in CELLS_TO_ANALYZE:
            if c not in cell_ranges_state or c not in cell_data_state:
                raise ValueError(f"Temperature controls for cell {c} have not been loaded. Read CSV again.")
            lo = float(cell_ranges_state[c]["low"].get())
            hi = float(cell_ranges_state[c]["high"].get())
            T = cell_data_state[c][0]
            if not (np.isfinite(lo) and np.isfinite(hi) and
                    T.min() <= lo < hi <= T.max()):
                raise ValueError(f"Cell {c}: choose a valid range within {T.min():.3f}–{T.max():.3f} °C.")
            n = int(np.count_nonzero((T >= lo) & (T <= hi)))
            if n < max(12, 2 * BASELINE_POINTS):
                raise ValueError(f"Cell {c}: only {n} points in the selected range; "
                                 f"need at least {max(12, 2 * BASELINE_POINTS)}.")
            CELL_FIT_RANGES[c] = (lo, hi)

        TRANSITION_TEMP_MIN_C = optfloat(v["transition_min"].get())
        TRANSITION_TEMP_MAX_C = optfloat(v["transition_max"].get())
        MAKE_FIT_PLOTS = v["make_fit_plots"].get()
        MAKE_RESIDUAL_PLOTS = v["make_residual_plots"].get()
        MAKE_BLANK_SUBTRACTION_PLOTS = v["make_blank_plots"].get()
        COMBINED_SUMMARY_CSV = v["summary_csv"].get().strip()
        USE_END_ABSORBANCE_FOR_EACH_CELL = v["use_end_abs"].get()
        USE_BLANK_SUBTRACTED_ABS_FOR_CONCENTRATION = v["use_blank_abs_conc"].get()
        MANUAL_TOTAL_STRAND_CONCENTRATION_M = optfloat(v["manual_conc"].get())
        CONCENTRATION_REQUIRED = MODEL_TYPE.lower() in ["self_complementary", "nonself_complementary"]
        CALCULATE_CONCENTRATION_FROM_ABSORBANCE = CONCENTRATION_REQUIRED

        INITIAL_DH_KCAL = float(v["initial_dh"].get()); INITIAL_DS_CAL = float(v["initial_ds"].get())
        DH_LOWER_KCAL = float(v["dh_lower"].get()); DH_UPPER_KCAL = float(v["dh_upper"].get())
        DS_LOWER_CAL = float(v["ds_lower"].get()); DS_UPPER_CAL = float(v["ds_upper"].get())
        LOW_BASELINE_INTERCEPT_LOWER = float(v["low_i_lower"].get()); LOW_BASELINE_INTERCEPT_UPPER = float(v["low_i_upper"].get())
        LOW_BASELINE_SLOPE_LOWER = float(v["low_s_lower"].get()); LOW_BASELINE_SLOPE_UPPER = float(v["low_s_upper"].get())
        HIGH_BASELINE_INTERCEPT_LOWER = float(v["high_i_lower"].get()); HIGH_BASELINE_INTERCEPT_UPPER = float(v["high_i_upper"].get())
        HIGH_BASELINE_SLOPE_LOWER = float(v["high_s_lower"].get()); HIGH_BASELINE_SLOPE_UPPER = float(v["high_s_upper"].get())
        MAKE_VANT_HOFF_PLOT = MODEL_TYPE.lower() != "hairpin"
        VANT_HOFF_OUTPUT_CSV = v["vant_results"].get().strip()
        VANT_HOFF_PLOT_PNG = v["vant_plot"].get().strip()
        VANT_HOFF_POINTS_CSV = v["vant_points"].get().strip()

        print(f"Input CSV: {INPUT_CSV}")
        print(f"Detected cells: {detected}")
        print(f"Cells to analyze: {CELLS_TO_ANALYZE}")
        print(f"Blank cell: {BLANK_CELL if USE_BLANK_SUBTRACTION else 'none'}")
        print(f"Output folder: {OUTPUT_FOLDER}")
        for cell, (lo, hi) in CELL_FIT_RANGES.items():
            print(f"Cell {cell} fit temperature range: {lo:.3f} to {hi:.3f} °C")

    # ========================================================
    # Output population helpers
    # ========================================================
    def fill_fit_plots(df):
        for widget in plot_frame.winfo_children():
            widget.destroy()
        valid = df[df["status"].isin(["fit_success", RMSE_WARNING_STATUS])].copy()
        displayed = 0
        for _, result in valid.iterrows():
            plot_path = result.get("fit_plot_png", "")
            if not plot_path or not Path(plot_path).exists():
                continue
            holder = ttk.LabelFrame(plot_frame, text=str(result.get("cell_name", "cell")) + (" — high RMSE" if result["status"] == RMSE_WARNING_STATUS else ""), padding=5)
            holder.grid(row=displayed // 2, column=displayed % 2, sticky="nsew", padx=6, pady=6)
            holder.columnconfigure(0, weight=1)
            try:
                image = plt.imread(plot_path)
                fig = Figure(figsize=(5.0, 3.25), dpi=100)
                ax = fig.add_subplot(111); ax.imshow(image); ax.axis("off"); fig.tight_layout(pad=0)
                fc = FigureCanvasTkAgg(fig, master=holder); fc.draw()
                widget = fc.get_tk_widget(); widget.grid(row=0, column=0, sticky="nsew"); widget._figure_canvas = fc
            except Exception as exc:
                ttk.Label(holder, text=f"Could not display plot:\n{exc}").grid(row=0, column=0, padx=10, pady=10)
            displayed += 1
        if displayed == 0:
            ttk.Label(plot_frame, text="No curve-fit plots available.").grid(row=0, column=0, columnspan=2, padx=20, pady=30)
        plot_canvas.configure(scrollregion=plot_canvas.bbox("all"))

    def fill_vant_hoff(df):
        for widget in vant_plot_holder.winfo_children():
            widget.destroy()
        for item in vant_tree.get_children():
            vant_tree.delete(item)
        vant_tree["columns"] = ()

        if MODEL_TYPE.lower() == "hairpin":
            vant_info.configure(text="van't Hoff analysis is only used for duplex models.")
            return

        plot_path = Path(OUTPUT_FOLDER) / VANT_HOFF_PLOT_PNG
        results_path = Path(OUTPUT_FOLDER) / VANT_HOFF_OUTPUT_CSV
        points_path = Path(OUTPUT_FOLDER) / VANT_HOFF_POINTS_CSV
        info = [f"Model: {MODEL_TYPE}"]
        if results_path.exists():
            try:
                vh = pd.read_csv(results_path)
                if not vh.empty:
                    row = vh.iloc[0]
                    items = [
                        ("r_squared", "R²", ".4f", ""),
                        ("dH_from_vant_hoff_kcal_per_mol", "dH", ".4f", " kcal/mol"),
                        ("dS_from_vant_hoff_cal_per_mol_K", "dS", ".4f", " cal/mol/K"),
                        ("dG37_from_vant_hoff_kcal_per_mol", "dG37", ".4f", " kcal/mol"),
                    ]
                    for col, label, fmt, unit in items:
                        if col in vh.columns and pd.notna(row[col]):
                            info.append(f"{label} = {format(float(row[col]), fmt)}{unit}")
            except Exception as exc:
                print(f"Could not read van't Hoff results CSV: {exc}")
        vant_info.configure(text="   |   ".join(info))

        if plot_path.exists():
            try:
                image = plt.imread(plot_path)
                fig = Figure(figsize=(7.5, 5.0), dpi=100)
                ax = fig.add_subplot(111); ax.imshow(image); ax.axis("off"); fig.tight_layout(pad=0)
                fc = FigureCanvasTkAgg(fig, master=vant_plot_holder); fc.draw()
                widget = fc.get_tk_widget(); widget.grid(row=0, column=0, sticky="nsew"); widget._figure_canvas = fc
            except Exception as exc:
                ttk.Label(vant_plot_holder, text=f"Could not display van't Hoff plot:\n{exc}").grid(row=0, column=0)
        else:
            ttk.Label(vant_plot_holder, text="No van't Hoff plot was generated.").grid(row=0, column=0, padx=20, pady=30)

        if points_path.exists():
            try:
                points = pd.read_csv(points_path)
                desired = ["cell", "total_strand_concentration_M", "ln_Ct", "Tm_C", "Tm_K", "one_over_Tm_K"]
                cols = [c for c in desired if c in points.columns]
                vant_tree["columns"] = cols
                headings = {
                    "cell": "Cell", "total_strand_concentration_M": "Concentration (M)",
                    "ln_Ct": "ln(Ct)", "Tm_C": "Tm (°C)", "Tm_K": "Tm (K)", "one_over_Tm_K": "1 / Tm (K⁻¹)"
                }
                for c in cols:
                    vant_tree.heading(c, text=headings.get(c, c)); vant_tree.column(c, width=145, anchor="center")
                for _, r in points.iterrows():
                    vals = []
                    for c in cols:
                        val = r[c]
                        if pd.isna(val): vals.append("")
                        elif c == "cell": vals.append(str(int(val)))
                        elif c in ("total_strand_concentration_M", "one_over_Tm_K"): vals.append(f"{float(val):.6e}")
                        else: vals.append(f"{float(val):.6f}")
                    vant_tree.insert("", "end", values=vals)
            except Exception as exc:
                print(f"Could not display van't Hoff points table: {exc}")

    def fill(df):
        for x in tree.get_children(): tree.delete(x)
        cols = [c for c in [
            "total_strand_concentration_M", "cell", "status", "dH_kcal", "dS_cal_per_mol_K", "dG37_kcal",
            "Tm_C", "Tm_C_at_1e_minus_4_M", "RMSE_absorbance", "R_squared", "n_points"
        ] if c in df.columns]
        tree["columns"] = cols
        headings = {
            "total_strand_concentration_M": "Concentration (M)", "cell": "Cell", "status": "Fit status",
            "dH_kcal": "dH (kcal/mol)", "dS_cal_per_mol_K": "dS (cal/mol/K)", "dG37_kcal": "dG37 (kcal/mol)",
            "Tm_C": "Tm (°C)", "Tm_C_at_1e_minus_4_M": "Tm @ 1e-4 M (°C)",
            "RMSE_absorbance": "RMSE", "R_squared": "R²", "n_points": "N points"
        }
        for c in cols:
            tree.heading(c, text=headings.get(c, c)); tree.column(c, width=150 if c != "status" else 245, minwidth=95, anchor="center")

        def fmt(c, value):
            if pd.isna(value): return ""
            if c == "total_strand_concentration_M": return f"{float(value):.3e}"
            if c == "R_squared": return f"{float(value):.4f}"
            if isinstance(value, (float, np.floating)): return f"{float(value):.6g}"
            return str(value)

        tree.tag_configure("high_rmse", foreground="#b45309")
        for _, r in df.iterrows():
            tree.insert("", "end", values=[fmt(c, r[c]) for c in cols],
                        tags=("high_rmse",) if r.get("status") == RMSE_WARNING_STATUS else ())

        quick_summary_text.delete("1.0", "end")
        valid = df[df["status"] == "fit_success"].copy()
        if not valid.empty:

            quick_summary_df = pd.DataFrame({
                "Metric": [
                    "Mean dH (kcal/mol)",
                    "SD dH (kcal/mol)",
                    "Mean dS (cal/mol/K)",
                    "SD dS (cal/mol/K)",
                    "Mean dG37 (kcal/mol)",
                    "SD dG37 (kcal/mol)",
                    "Mean Tm at 1e-4 M (°C)",
                    "Mean RMSE",
                    "Median RMSE",
                    "Mean R squared",
                    "Number of successful fits"
                ],

                "Value": [
                    valid["dH_kcal"].mean(),
                    valid["dH_kcal"].std(ddof=1),
        
                    valid["dS_cal_per_mol_K"].mean(),
                    valid["dS_cal_per_mol_K"].std(ddof=1),
        
                    valid["dG37_kcal"].mean(),
                    valid["dG37_kcal"].std(ddof=1),
        
                    valid["Tm_C_at_1e_minus_4_M"].mean(),
        
                    valid["RMSE_absorbance"].mean(),
                    valid["RMSE_absorbance"].median(),
        
                    valid["R_squared"].mean(),
        
                    len(valid)
                ]
            })

            quick_summary_path = (
                Path(OUTPUT_FOLDER) /
                f"{EXPERIMENT_NAME}_quick_summary.csv"
            )

            quick_summary_df.to_csv(
                quick_summary_path,
                index=False
            )

            quick_summary = (
                f"QUICK SUMMARY\n\n"
                f"Mean dH = {valid['dH_kcal'].mean():.4f} kcal/mol\n"
                f"SD dH = {valid['dH_kcal'].std(ddof=1):.4f} kcal/mol\n"
                f"Mean dS = {valid['dS_cal_per_mol_K'].mean():.4f} cal/mol/K\n"
                f"SD dS = {valid['dS_cal_per_mol_K'].std(ddof=1):.4f} cal/mol/K\n"
                f"Mean dG37 = {valid['dG37_kcal'].mean():.4f} kcal/mol\n"
                f"SD dG37 = {valid['dG37_kcal'].std(ddof=1):.4f} kcal/mol\n"
                f"Tm at 1e-4 M = {valid['Tm_C_at_1e_minus_4_M'].mean():.2f} °C\n"
                f"Mean RMSE = {valid['RMSE_absorbance'].mean():.6g}\n"
                f"Median RMSE = {valid['RMSE_absorbance'].median():.6g}\n"
                f"Mean R² = {valid['R_squared'].mean():.4f}"
            )

            quick_summary_text.insert(
                "1.0",
                quick_summary
            )
        else:
            quick_summary_text.insert("1.0", "QUICK SUMMARY\n\nNo fits passed the cutoff.")
            pd.DataFrame({"Metric": ["Number of successful fits"], "Value": [0]}).to_csv(
                Path(OUTPUT_FOLDER) / f"{EXPERIMENT_NAME}_quick_summary.csv", index=False)

        flagged_count = int((df["status"] == RMSE_WARNING_STATUS).sum())
        quick_summary_text.insert("end", f"\n\nHigh-RMSE fits excluded: {flagged_count} (cutoff {RMSE_CUTOFF:g})")
        fill_fit_plots(df)
        fill_vant_hoff(df)

    # ========================================================
    # Background analysis / GUI-safe completion
    # ========================================================
    q = queue.Queue()

    class QWriter:
        def write(self, text):
            if text: q.put(("log", text))
        def flush(self): pass

    def worker():
        # Never read Tkinter variables from a worker thread.
        oldout, olderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QWriter()
        try:
            result = run_all_cells_general_model()
            q.put(("done", result))
        except PermissionError as exc:
            q.put(("error", f"Could not write results: {exc}\nClose open result files, check permissions, and rerun. Some outputs may have been updated."))
        except Exception:
            q.put(("error", traceback.format_exc()))
        finally:
            sys.stdout, sys.stderr = oldout, olderr

    def start():
        log.delete("1.0", "end")
        try:
            apply()  # Tkinter input access must happen on the main GUI thread.
        except Exception as exc:
            status.set("Invalid inputs")
            messagebox.showerror("Check analysis settings", str(exc))
            return
        try:
            existing = check_output_access()
        except (OSError, ValueError) as exc:
            status.set("Output unavailable")
            messagebox.showerror("Cannot update results", str(exc))
            return
        if existing and not messagebox.askokcancel(
            "Confirm re-analysis",
            f"Existing results may be overwritten in:\n{OUTPUT_FOLDER}\n\n"
            "Save and close all result files in Excel, Numbers, or other applications before continuing.\n\n"
            "Click OK to continue or Cancel to close files first."):
            status.set("Analysis cancelled")
            return
        status.set("Running…")
        run.configure(state="disabled")
        threading.Thread(target=worker, daemon=True).start()

    run.configure(command=start)

    def poll():
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "log":
                    log.insert("end", payload); log.see("end")
                elif kind == "done":
                    try:
                        fill(payload); status.set("Complete"); output_nb.select(sumtab)
                        update_page_scrollregion()
                    except Exception as exc:
                        status.set("Output error")
                        log.insert("end", f"\nERROR: {exc}\n")
                        messagebox.showerror("Could not display or save results", f"{exc}\nClose open result files, check permissions, and rerun if necessary.")
                    finally:
                        run.configure(state="normal")
                elif kind == "error":
                    status.set("Error"); run.configure(state="normal")
                    log.insert("end", f"\nERROR: {payload}\n"); messagebox.showerror("Analysis error", payload)
        except queue.Empty:
            pass
        root.after(100, poll)

    # Route wheel and trackpad events to the scrollable area under the pointer.
    wheel_targets = {
        page_canvas: page_canvas, page_scroll: page_canvas,
        range_canvas: range_canvas, range_scroll: range_canvas,
        plot_canvas: plot_canvas, plot_scrollbar: plot_canvas,
        log: log, ls: log,
        guide_text: guide_text, guide_scroll: guide_text,
        tree: tree, tv: tree, th: tree,
        quick_summary_text: quick_summary_text,
        vant_tree: vant_tree, vant_y: vant_tree, vant_x: vant_tree,
    }
    wheel_tag = "PyMeltWheel"
    window_system = root.tk.call("tk", "windowingsystem")
    wheel_remainder = {}

    def route_wheel(event):
        widget = root.winfo_containing(event.x_root, event.y_root)
        if widget is None or widget.winfo_toplevel() != root:
            return
        horizontal = bool(event.state & 0x0001) or event.num in (6, 7)
        axis = "x" if horizontal else "y"
        targets = []
        while widget is not None:
            target = wheel_targets.get(widget)
            if target is not None and target not in targets:
                targets.append(target)
            widget = getattr(widget, "master", None)
        if page_canvas not in targets:
            targets.append(page_canvas)
        if event.num in (4, 6):
            amount = -1.0
        elif event.num in (5, 7):
            amount = 1.0
        else:
            delta = getattr(event, "delta", 0)
            amount = -delta if window_system == "aqua" else -delta / 120.0
        if not amount:
            return "break"
        for target in targets:
            view = getattr(target, axis + "view", None)
            scroll = getattr(target, axis + "view_scroll", None)
            if view is None or scroll is None:
                continue
            first, last = view()
            if (amount < 0 and first <= 0.0) or (amount > 0 and last >= 1.0):
                continue
            key = (target, axis)
            remainder = wheel_remainder.get(key, 0.0)
            if remainder * amount < 0:
                remainder = 0.0
            total = remainder + amount
            steps = int(total)
            wheel_remainder[key] = total - steps
            if steps:
                scroll(steps, "units")
            return "break"
        return "break"

    def install_wheel_tag(widget):
        if widget.winfo_toplevel() != root:
            return
        tags = widget.bindtags()
        if wheel_tag not in tags:
            widget.bindtags((wheel_tag,) + tags)
        for child in widget.winfo_children():
            install_wheel_tag(child)

    for sequence in ("<MouseWheel>", "<Shift-MouseWheel>",
                     "<Button-4>", "<Button-5>",
                     "<Shift-Button-4>", "<Shift-Button-5>"):
        root.bind_class(wheel_tag, sequence, route_wheel)
    if window_system == "x11":
        for sequence in ("<Button-6>", "<Button-7>"):
            try:
                root.bind_class(wheel_tag, sequence, route_wheel)
            except tk.TclError:
                pass
    install_wheel_tag(root)
    root.bind("<Map>", lambda event: install_wheel_tag(event.widget), add="+")

    poll()
    root.mainloop()


if __name__ == "__main__":
    launch_gui()

'''PyMelt'''

# Optical melting and thermodynamic analysis of nucleic acids.
#
# Copyright (C) 2026 Alexander Evans
#
# SPDX-License-Identifier: GPL-3.0-only
#
# This program is free software distributed under the terms
# of the GNU General Public License version 3.
#
# This program is distributed WITHOUT ANY WARRANTY.
# See the LICENSE file for more details.
#
# https://www.gnu.org/licenses/gpl-3.0.html

"""
Created on 11:19:15 Wed Jun 3, 2026 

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
            result = set_app_id("EvansLab.PyMelt")
            if result != 0:
                print(f"PyMelt taskbar identity could not be set: {result:#x}")
        except (AttributeError, OSError) as exc:
            print(f"PyMelt taskbar identity could not be set: {exc}")

    root = tk.Tk()
    root.title("EvansPyMelt")
    # Embedded PyMelt window icon (no external image required).
    root._pymelt_icon = tk.PhotoImage(master=root, data=(
        'iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAANbElEQVR4nMVae1BUZRt/ztld2Ha533QEUUCgDUEc'
        'FTRmqBwrwpAMEihzQmKKGrtgTTNmJTleKppqxEQzJscoZwwvCJTEJR0kWEWC5RIgOxtxv8l1cTl7zvP98Xx7Zsea'
        '7+Mg4POHg+++l+f3vM/9PQwiwjwTIoqnMAzDMMwcbs7MHwBBEARBYFmWZVnrcUTkef6f47OjeQEgCAIAiPxxHDc0'
        'NGQymeRyuYuLywMPPPCv02ZHckmzZ4KW53m5XA4Aer0+Ly+voKCgvr5+ZGSEflWpVBqNJiYmJiEh4cEHHwQAs9ks'
        'k8msd5CkY9JuwHoywzDWmg1WEm1sbMzIyDh79iwABAUFhYeHBwYG2tvbT01NtbW1abXamzdvAsC2bdv2798fEBBw'
        'FwZpRoJSSLAi6/+SWtMfBw8eBABbW9u9e/e2trb+6z56vf7DDz+Uy+Usy+bk5CAix3HWu82cZg/Amnie53neZDJt'
        '27YNAJKTk/v6+mgJz/Mcx01biOM4nufpp46OjpiYGADYt2+fNYaFBkAsImJ8fDwAZGVl0WSO48xmM8/zZrNZBGA9'
        'QtPS09MB4LPPPhMxLDQA4v7jjz8GgCNHjiAiMUo//ZMhAiwIgtlsNpvNiPjSSy8BwJUrVwiDJJZm40atl5Cnb2lp'
        '0Wg0CQkJZ86cmZ6elsvlDMMIgkCmWV9fX1tbOzw87OLisnr16pCQEACgUEB2z3HcypUrWZbV6XQKhUJasLvHGyCB'
        'JSUl2dradnd3k1zpX0QsKioKDg6+68S1a9f+9ttvaFEY0qXCwkIA+O6776Rewj0BIHPs7+9XKBTJyckiT8T9oUOH'
        'AGDNmjXff/99c3PzDz/80NbWlpOT4+vrCwDZ2dmISGhpn4ceeig4OFiqHd8TABLVxYsXAaCkpIRGaPDChQsA8Mwz'
        'z1RXV9PaX3/9lf4oLy+Pi4sDgNLSUsJMl/Dpp58CQHt7OyKKnmp+AdDBGRkZDMP09vYiIjkZjuOWL1++atUqRKyo'
        'qNBqtTzPT0xM8Dzf2dlZVFSEiKtWrQoMDCSvSphv3LgBALm5uShFi+Ygneru7lar1U5OTmRRFIkNBsPu3bsBICIi'
        'IjQ0lGEYtVrNMIyTk9PDDz/M83xsbGxLS0tNTQ3LsogIAL6+vnK5vLGxUdLpcwBAqVSSHoPFQXV0dLAsOzQ0VFpa'
        '2tfXp1AoRIGp1WqO4y5duhQREcGyLOUURPb29o6Ojj09PSAlm5CWzP0r+fr6Go3GgYGBZcuWEQBnZ2dBEPz8/DQa'
        'jVqtFmdS+mRjY7Nly5aJiQlBEEwmkwh7dqXCPd0AZcLr1q0DgBs3bqAlPoSEhCiVynPnzi1ZsmRkZGRyctI6Z1Yq'
        'lX19fVqtFgC8vLzE8cnJydHR0cWLF8PM0t7/0qyNGC0JnMlkcnd3f+qpp8iIyf7eeustALh48eIvv/wyOTlJxk3z'
        'x8bGrl+/Hh0dLZPJenp6EJGcQW1tLQD8+OOPkoz4XgMZnb1v3z4AaGxspBGe50dGRnx8fOzs7MSszpp6enpsbW1T'
        'U1PRyo0ePnwYAP766y9cMDdKtisIwuDgoJOT02OPPUYMkfwaGhrc3d19fHx0Ot3Y2FhHR4fBYBgYGOjq6tJoNIsW'
        'LRoYGKDEju7Hx8dn/fr1krifAwBiOMvNzQWAw4cPIyKlzYTBx8cHAFJSUsrLy7Va7fHjx11dXVUqlVarRUQxLT11'
        '6hQAFBQU0OCCAhAx7Nq1CwBOnz5NGIizoaGh5557jmXZlJSUkydP2tnZ+fr61tbWopXB9PT0ODg40AVKEv+cASBN'
        'EAQhMTERLHkOz/NTU1O08M033ySf8cILLwwPD6OVpk1PT0dERNjb2xsMBsGSRy00AMFSlPE8n5qaCgDp6emidHfu'
        '3CmXy9etWyemQ6LhGo3GqKgoACgpKcH7VdDchQERP/nkEwCIior66quvVCqVWq3OysoymUwi6yTm5ubmoKAglmV/'
        '/vlnvI8l5V0YiFFqSQBAcnJyf38/rRWNGxGPHTvm4OAQEhLS0NCA972oF4lE29LSEhwc7OXlVVhYSAtFm0bE69ev'
        'r1+/ngL5o48+Ojo6ipbC4D4DICb+/vtvT0/PpUuXUmZvzbrBYNixYwcAhIaGarXayspKe3t7f39/iscihvsDgBwR'
        'x3Hh4eGurq6dnZ1oFRCMRuOBAwdcXFyWLVt26tQpkcumpiZnZ+fVq1dPTExQOLtvAEjMR44cAUupJXJfWVnp7e1N'
        'JhEdHU1qZjKZaAnVMdu3b0fLJdwHACS5O3fueHh4REdHo6UphIj5+flyufyJJ57o7OwsKSlxc3MLCAgg7RLD8NGj'
        'RwHg8uXLKL2tMpeRuLS0lPggMIIg6HQ6hmHCwsJ0Ol1TU1NbW1teXp6tra2Xl1dXVxeZDa1duXIlVfRSI/EcVGRg'
        'Sd/LysqUSuWGDRsYhpHJZAzDpKWleXt75+TkTE1NjY2NDQ4O+vv7l5eXj4+PU8wWO8Tvv/++TqerqqpiWZaKOwln'
        'z9UNJCUlLV++HC3ZWGtrKwBQ7/Yuoi7Q2bNnEZHixsjIiFKpfOedd1CiFs1BSSkSz/MKhQIABEGQyWR1dXUMw3Ac'
        'l5+fT304UWS2traLFi06ceJEfHw89eccHR2DgoKqqqpA4pPH3AAgNfD09CwuLhab/RzHAcCmTZuok3UXbd269aef'
        'fqLXEI7jWJZdsWJFdXU1AUDEGdbHc3kDYWFhX3zxhV6vDwgIAIDAwEBEvHz5cnh4+PT0tPiEwfO8jY3NyMgIIvI8'
        'L44rFApBEKQeOjdGTExs3LhRJpOdO3cOAMxmc0hIiI+Pz7Fjx9zd3V1dXV1dXd3c3Nzc3Nzd3T08PBoaGry9vW1s'
        'bHieJ2EPDAyIzaWFa+7eZcfPP/+8h4eHGKTOnz8PACdOnEDEwcHBgYGB/v7+8fHx+vp6AMjMzETE6elp8p6LFy+m'
        'cLZwzV1roiCq1+sBYO/evYhI1cx7770HAHFxccXFxeXl5WVlZefPn3d2dl6xYsX4+DjP8wSAIJ05cwbvS0lpfQmf'
        'f/45AFCKbzQa0dKziIyM1Ol0vb294eHhLi4udXV1aFVVpqSk2NnZjY2N0SkLDUB8RKIAvH37dgAoLi5GS8+nvr5+'
        'zZo1pLS+vr46nc6a+6amJgDYv38/LnwqQUnoP2e+9tprKpXq5MmTiNjR0fHll1/6+fmp1ep3332XrkXsppjN5rCw'
        'sODg4MnJSbGmWyAAIuu1tbV79uzZunVrTExMcnJyZmZmUVERVS3+/v62trYqlerVV19ta2uj+SR7UhW6rqNHjyKi'
        'yWSSpD8o9Y3MejLFoOHh4dTU1LKysg0bNoSGhgJAR0dHS0tLX1+fWq12dnb28/PbsmVLdHQ0dXnNZjM9nykUCpPJ'
        'lJiYmJ+f/8gjj1y5cuXSpUvR0dHWkWEe3Shpql6v9/T03Lx5s8FgoHRNnGk2m8WeChGV86KKV1ZWklJRP+Lxxx9X'
        'qVQdHR2CxIR0NgBIc9rb252dndPT0xGRYlBcXBzHcSaTSVQt8pImk8lkMlm/b7/++ut2dnZPP/00KZUgCLdv33Zy'
        'coqNjcX5bi2Sv+/s7HRzc9uzZw8ichxnNBp///13Ks+tjZsaveLymzdv7ty5kxI+lmUrKioQ8c6dO9ZlTXNzsyQM'
        'swHA8/ymTZteeeUVOt766wEi8dmLqLGx8dChQ/TeGhAQ8O233966devJJ58EgLy8PLQE47GxMaVSmZGRgfPXXidG'
        '+/r63N3dyRuKpNPphoaGBEtxjIhdXV0ZGRkajYZlWfJC+fn5YqMFEZOSkgDg2rVraKkKIiIiqEM682AszQuRn2ZZ'
        '9sUXX3RyckpLSzMajXq9vqKiwt3d/e2336ZszGg0fvDBB9nZ2W5ubgkJCYmJiaOjo97e3n5+fnq93sHBwcHBoa6u'
        'bmJi4sCBA83NzS0tLUqlUiaTpaSkVFVVNTU14czzOUk3INI333wDAEql8uWXX87Kyvrzzz9pfGho6Ouvv/b09AwI'
        'CCD1EK9Oq9WSmBGxt7e3vLyc3kFUKtVHH31E42lpaRqNBqVkE9JuoLGxsbq6Ojc3t729PTMzs7CwsLGxUaPRqFSq'
        'wcHBrq6u1tZWpVL5xhtv7N69WyaTIaLZbKbP46j8JdGSdHme7+3t3bVr17Vr1/R6vUqlevbZZ0dGRgjbDKOBhIIG'
        'EYlLg8Fw9epVb2/v+Pj4mpqaq1evGgyGJUuWrF27NiwsLDIyks6m0ow+PwMAQRBE1knAo6Ojer3+4MGDISEhNTU1'
        'kZGRf/zxR0JCAszTIx8Z1vHjx8n9Wbv2u4j80v9OXYlofmBgYHZ2dn9/P1heO2fuRiUbcXd399KlS0mcYPm2UpzA'
        'MAxpyww35DhOoVBERUVt3rz59u3beXl59fX1giDMvK6XVhOzLGvNPY3cy3eThNbNze3WrVt5eXmnT58GSfozi5rY'
        'mvt7J9rKbDZnZWXt2LFj48aNUpO52Wej906IyLIsx3Gurq6RkZEFBQWiy5r5JnPTlZgdkTgqKipiY2MvXLhAqi/1'
        'eufx2+n/SxQTRkdHHR0dQWo3xUL3E4BIaPlaZRZr57IzNzuaneBF+g9JNmIMJFCrOQAAAABJRU5ErkJggg=='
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
            '0pAYQMIjjf8H74hEmIoiv6oAAAAASUVORK5CYII='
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

    def on_mousewheel(event):
        # Only drive the page scrollbar when the pointer is not over a text/tree/canvas
        widget = root.winfo_containing(event.x_root, event.y_root)
        if isinstance(widget, (tk.Text, ttk.Treeview)):
            return
        page_canvas.yview_scroll(int(-event.delta / 120), "units")

    root.bind_all("<MouseWheel>", on_mousewheel)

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
    range_canvas.bind("<MouseWheel>", lambda e: (range_canvas.yview_scroll(int(-e.delta / 120), "units"), "break")[-1])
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

    poll()
    root.mainloop()


if __name__ == "__main__":
    launch_gui()

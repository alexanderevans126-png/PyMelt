<p align="center">
  <img src="PyMelt_logo_v2.png" alt="PyMelt logo" width="220">
</p>

# PyMelt

**Optical melting and thermodynamic analysis of nucleic acids**

PyMelt (EvansPyMelt) is a Python-based software package designed to simplify the analysis of DNA and RNA optical melting experiments. Its graphical user interface provides a modern alternative to traditional optical melting analysis programs, such as MeltWin, without requiring users to write code.

PyMelt uses nonlinear curve fitting to estimate thermodynamic parameters from temperature-dependent absorbance measurements for nucleic acid hairpins and duplexes.

A test data document (JWTH_TestData.prn) is available for first time use.

## Download and installation

Standalone applications are available on the [GitHub Releases page](../../releases).

| Operating system | Download | Compatibility |
| --- | --- | --- |
| Windows | `PyMelt.exe` | Windows 64-bit build |
| macOS | `PyMelt_macOS_ARM64.zip` | Apple Silicon (M-series) Macs |
| Linux | `PyMelt_Linux_x86_64.tar.gz` | Linux Ubuntu 22.04 |

**Windows:** Download the executable from the releases and double-click it to launch PyMelt.

**macOS:** Download and extract the ZIP archive, then open `PyMelt.app`. The ARM64 build is intended for Apple Silicon Macs, not Intel Macs.

**Linux (x86-64)** Download PyMelt_Linux_x86_64.tar.gz from the Releases page. Extract the archive: tar -xzf PyMelt_Linux_x86_64.tar.gz Make the application executable, if necessary: chmod +x PyMelt Launch PyMelt: ./PyMelt

A separate Python installation is not required. A compatible Linux distribution and graphical desktop environment are required.

Python, Spyder, and Anaconda are not required to run the standalone applications. Unsigned applications may trigger operating system security warnings. Only run software obtained from a trusted source.

## Features

- Graphical interface for configuring experiments and reviewing results.
- Import of optical melting data from compatible CSV, TXT, and PRN files.
- Support for DNA and RNA hairpins, self-complementary duplexes, and non-self-complementary duplexes.
- Interactive, independent temperature fitting ranges for each sample.
- Blank subtraction and automatic concentration estimation for duplex models.
- Nonlinear fitting of thermodynamic parameters and low- and high-temperature baselines.
- Calculation of melting temperature (Tm), enthalpy (ΔH), entropy (ΔS), and Gibbs free energy at 37 °C (ΔG°₃₇).
- Fit quality assessment using root mean square error (RMSE) and R², with a warning for RMSE greater than 0.001.
- Concentration-dependent van't Hoff analysis for duplex systems.
- Automated export of thermodynamic summaries, fitted data, figures, and analysis settings.
- Built-in Instructions for Use.

## Getting started

1. Launch PyMelt and open **Inputs → General settings**.
2. Browse for your optical melting data and select **Read cells from CSV**.
3. Select the appropriate nucleic acid type, thermodynamic model, sequences, blank cell, and samples to analyze.
4. Review the initial fitting parameters and optical path length.
5. Open **Temperature ranges** and adjust the fitting window for each sample.
6. Close any previously generated result files open in Excel or another application, then select **Run Analysis**.
7. Review the fit summary, fitted curves, run log, and van't Hoff results (for duplexes).

Detailed instructions are available in the **Instructions for Use** tab and in the `EvansPyMeltInstructions.txt` file. A PowerPoint tutorial is also available in the repository.

## Input data

PyMelt uses paired temperature and absorbance columns internally. A compatible CSV file may have the following structure:

```csv
Cell1Temp,Cell1Abs,Cell2Temp,Cell2Abs
20.0,0.125,20.0,0.150
20.1,0.126,20.1,0.151
20.2,0.126,20.2,0.152
```

Temperatures are expressed in degrees Celsius and absorbance in absorbance units. Compatible TXT and PRN files can be converted to this format by the importer. Because instrument export formats vary, verify the detected sample assignments before fitting.

## Analysis outputs

Results are saved in the selected output directory and may include:

- Individual sample thermodynamic parameters and combined fit summaries.
- Experimental and fitted absorbance data.
- Fit, residual, and blank-subtraction plots.
- van't Hoff plots and regression results for applicable duplex experiments.
- An analysis-inputs CSV documenting settings and temperature fitting limits.

Review both the numerical results and the fitted curves before interpreting an experiment.

## Running from source

The Python source code is provided for users who wish to run, inspect, or modify PyMelt.

Required packages: NumPy, Pandas, SciPy, Matplotlib, and Tkinter (with a working Tcl/Tk installation). Pillow is included in the installation command for image and packaging support.

Install the third-party dependencies:

```bash
python -m pip install numpy pandas scipy matplotlib pillow
```

Verify Tkinter:

```bash
python -m tkinter
```

Run the program from the repository directory:

```bash
python PyMelt_v7.py
```

On macOS, use `python3` instead of `python` if required by your Python installation.

## Scientific considerations

PyMelt reports thermodynamic parameters using the formation-direction convention. Negative enthalpy and entropy values are generally expected for favorable folding or duplex formation under the implemented models.

The fitted parameters depend on the selected thermodynamic model, concentration assumptions, blank subtraction, baseline coverage, and temperature fitting range. An RMSE greater than 0.001 is flagged for review. A low RMSE or high R² does not, by itself, demonstrate that a transition follows a two-state model or that the fitted parameters are physically meaningful.

Users should independently assess fit quality, residuals, experimental conditions, and the applicability of the model before using the reported parameters in scientific publications.

## Feedback and bug reports

Please use the [GitHub Issues page](../../issues) to report bugs, unexpected fitting behavior, or feature requests. When reporting a problem, include the PyMelt release version, operating system, steps to reproduce the issue, and any relevant error messages. Only share experimental data that you have permission to distribute.

## Citation

When reporting results obtained using PyMelt, please identify the software version used and provide a link to the corresponding GitHub release.

## License

PyMelt is free and open-source software licensed under the
GNU General Public License v3.0 (GPL-3.0).

Users are free to use, modify, and redistribute this software
in accordance with the terms of the license.

PyMelt is provided without warranty.

See the [LICENSE](LICENSE) file for the full license terms.

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
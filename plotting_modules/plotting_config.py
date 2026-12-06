# -*- coding: utf-8 -*-

"""

Plotting config and specifications.

"""


#### IMPORTS ####

from pathlib import Path


#### CONFIG CONSTANTS ####

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent

PLOTS_ROOT_DIR = PROJECT_ROOT_DIR / "generated_plots"
PLOTS_ROOT_DIR.mkdir(exist_ok=True)

PAPER_PLOTS_ROOT_DIR = PLOTS_ROOT_DIR / "paper_plots"
PAPER_PLOTS_ROOT_DIR.mkdir(exist_ok=True, parents=True)

TEXTWIDTH_IN = 6.5  # Text width of LaTeX document in inches
LATEX_FONT_SIZE = 10  # Font size of LaTeX document
FONT_SIZE = LATEX_FONT_SIZE - 1
TICK_FONT_SIZE = FONT_SIZE - 1


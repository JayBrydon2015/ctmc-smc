# -*- coding: utf-8 -*-

"""

Helper functions used in the plotting code.

"""


#### PLOTTING HELPER/EXTRA FUNCTIONS ####


def get_latex_rate_symbol(p, q):
    """ Returns the correct symbol for the corresponding (p, q).
        Returns symbol or expression as a LaTeX math expression.
        Also returns the name of the rate, L_p_q.
    """
    return fr"$\lambda^{{{p} \to {q}}}$", f"L_{p}_{q}"


def apply_font_sizes(fig, font_size, tick_font_size):
    """ Given fig, change (almost) all its font sizes according to
        font_size and tick_font_size.
    """
    for ax in fig.axes:
        ax.title.set_fontsize(font_size)
        ax.xaxis.label.set_fontsize(font_size)
        ax.yaxis.label.set_fontsize(font_size)
        ax.tick_params(axis="both", labelsize=tick_font_size)

        ax.xaxis.get_offset_text().set_fontsize(tick_font_size)
        ax.yaxis.get_offset_text().set_fontsize(tick_font_size)

        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(font_size)
            legend.get_title().set_fontsize(font_size)


"""Limits of what a chart can show. Both networks read them from here."""
MAX_COLOURS = 10           # hues that can still be told apart
MAX_FACET_ROWS = 60        # panels down the page: ten screens of six short panels
MAX_FACET_COLUMNS = 4      # panels side by side: more are not legible
OWN_NAMES = 0.6           # a column names the rows if it has 6 names or more for 10 rows
MAX_SHAPES = 6             # point shapes that can still be told apart
LONG_LEGEND = 12           # from here on a legend is set in two columns
DENSITY_BINS = 40          # cells along each side of a density chart
TABLE_ROWS = 15            # rows of a table that are shown
MATRIX_LABELS = 12         # columns of a cross table up to which each cell also says its value

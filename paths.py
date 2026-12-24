"""Locations of the data files shipped with the pipeline."""
import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

# complete Th and Ar list with intensities: Lovis & Pepe 2007, with the bright
# lines it lacks and the red from Redman et al. 2014 (Th) and NIST ASD (Ar)
THAR_ATLAS = os.path.join(PACKAGE_DIR, "thar_atlas.csv")

# wavelength surface and order positions that seed the arc solution
ARC_SEED = os.path.join(PACKAGE_DIR, "arc_seed.json")

# O2 A and B band lines from HITRAN
O2_LINES = os.path.join(PACKAGE_DIR, "o2_lines.csv")

# telluric water transmission, from the models of Moehler et al. 2014
WATER_TABLE = os.path.join(PACKAGE_DIR, "water_table.npz")

# example night bundled with the repository
DEFAULT_DATA_DIR = os.path.join(PACKAGE_DIR, "20240901")



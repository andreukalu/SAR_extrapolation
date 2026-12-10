fino_src_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/FINO1"
fino_dst_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/FINO1_PROCESSED/FINO1_2016_2020_processed.pkl"

sar_src_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/SAR_PROCESSED"
sar_dst_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/SAR_POSTPROCESSED_PSD"
sar_statistics_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/SAR_STATISTICS"

db_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/DB/DB_bode_full_ol_075.pkl"


images_path = "/mnt/csl/datasets/ARS-NEPTUNE/BBDD/SAR/Images/analysis"

# SET FINO1 latitude and longitude
lat = 54.0148
lon = 6.5876

# Set target tile dimensions
width = 4096
height = 4096

# Imports
import numpy as np

# Generate analysis bins dict
theta_15 = np.deg2rad(np.arange(0, 181, 15))
theta_30 = np.deg2rad(np.arange(0, 181, 30))
theta_45 = np.deg2rad(np.arange(0, 181, 45))

bins_dict_list = []
f_edges = np.arange(1e-4, 5e-3 + 1e-12, 1e-4)

for i, (f_lo, f_hi) in enumerate(zip(f_edges[:-1], f_edges[1:])):
    if   f_hi <= 2e-4: theta = theta_45
    elif f_hi <= 4e-4: theta = theta_30
    else:              theta = theta_15
    bins_dict_list.append({'f': np.array([f_lo, f_hi]), 'theta': theta})

f_bins = np.arange(1e-4, 5e-3, 1e-4)
theta_bins = np.deg2rad(np.arange(0, 181, 15))
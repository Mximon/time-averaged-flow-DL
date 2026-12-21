import os
import re

import numpy as np
import torch
from load_case_fields import load_case_fields
from sample import sample
from utils import (
    create_ohe_region_tensor,
    create_region_tensor,
    mask,
    sdf_axis_aligned_rectangle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "rawData2"))
nu = 1.5e-5

case_dirs = []
pattern = re.compile(r"^data_U_(\d+\.?\d*)$")

for d in os.listdir(DATA_DIR):
    match = pattern.match(d)
    if match:
        case_path = os.path.join(DATA_DIR, d)
        if os.path.isdir(case_path):
            u_val = float(match.group(1))
            case_dirs.append((u_val, case_path))

# Tri par vitesse croissante
case_dirs.sort(key=lambda x: x[0])

# select only sub-domain of total openFOAM mesh that we want
nx, ny = 512, 128
dx, dy = 0.0005, 0.0005
x_min, y_min = (
    0.06 + dx / 2,
    0.0 + dy / 2,
)  # cell centers are dx/2 (0.25mm) from cell boundaries
x_max = x_min + nx * dx
y_max = y_min + ny * dy

new_x_max = x_max - x_min + dx / 2
new_x_min = dx / 2

x_pin_min = np.round(0.085 - x_min + dx, decimals=5)  # correct machine imprecision
x_pin_max = x_pin_min + 0.017 - dx
y_pin_min = dy / 2
y_pin_max = y_pin_min + 0.01 - dy

x_coords = np.arange(new_x_min, new_x_max, dx)
y_coords = np.arange(y_min, y_max, dy)
W, H = len(x_coords), len(y_coords)
meshing = np.array(np.meshgrid(x_coords, y_coords))

pin_mask = mask(
    x_coords, y_coords, x_pin_min, x_pin_max, y_pin_min, y_pin_max
).unsqueeze(0)

sdf = sdf_axis_aligned_rectangle(
    meshing,
    x_pin_min,
    x_pin_max,
    y_pin_min,
    y_pin_max,
)

meshing = torch.tensor(2 * (meshing / new_x_max) - 1, dtype=torch.float32)
norm_sdf = (2 * (sdf / new_x_max)).unsqueeze(0)

regions = create_region_tensor()
regions_ohe = create_ohe_region_tensor()

#####################################

processed_data = []
reynolds = []

for inlet_u, case_path in case_dirs:
    internal_mesh = load_case_fields(case_path)

    U, V, p, uu, vv, uv = sample(internal_mesh, nx, ny, dx, dy, x_min, y_min)

    U = torch.tensor(U, dtype=torch.float32)
    V = torch.tensor(V, dtype=torch.float32)
    p = torch.tensor(p, dtype=torch.float32)

    U_norm = U / inlet_u
    V_norm = V / inlet_u
    p_norm = p / inlet_u**2

    Re = (0.01 * inlet_u) / nu
    reynolds.append(Re)

    # Stack into 3 channels: [Ux, Uy, p] -> (3, 128, 512)
    target = torch.stack([U_norm, V_norm, p_norm], dim=0)
    inlet_u = torch.tensor(inlet_u, dtype=torch.float32)
    Re = torch.tensor(Re, dtype=torch.float32)

    synthetic_u = pin_mask * inlet_u

    snapshot = {
        "x": synthetic_u,  # Synthetic masked u_tensor
        "Re": Re,
        "inlet_u": inlet_u,
        "y": target,  # Target ground truth: (3, 128, 512)
    }

    processed_data.append(snapshot)


# 1. Define the deterministic splits
ood_test_re = [50.0, 57.5, 65.0, 2250.0, 2275.0, 2300.0]
id_test_re = [90.0, 150.0, 280.0, 777.5, 1100.0, 1750]
val_re = [115.0, 200.0, 550.0, 785.0, 925.0, 1325.0, 1535.0, 1925.0]

train_re = [
    x for x in reynolds if x not in (set(ood_test_re) | set(id_test_re) | set(val_re))
]

# 2. Partition processed_data
train_data = []
val_data = []
ood_test_data = []
id_test_data = []

for snapshot in processed_data:
    re_val = round(float(snapshot["Re"]), 1)

    if re_val in ood_test_re:
        ood_test_data.append(snapshot)
    elif re_val in id_test_re:
        id_test_data.append(snapshot)
    elif re_val in val_re:
        val_data.append(snapshot)
    else:
        train_data.append(snapshot)

norm_min = round(nu * min(train_re) / 0.01, 5)
norm_max = round(nu * max(train_re) / 0.01, 5)

train_dict = {
    "Data": train_data,
    "Mask": pin_mask,
    "SDF": norm_sdf,
    "Spatial_W": sdf,
    "Regions": regions,
    "RegionsOHE": regions_ohe,
    "Coords": meshing,
    "Norm": [norm_min, norm_max],
    "Metadata": f"Train dataset, {len(train_data)} openFOAM simulations of 2D brake plate, 128x512. Objects: Data, pin/fluid Mask, SDF grid, coordinates grid.",
}

val_dict = {
    "Data": val_data,
    "Mask": pin_mask,
    "SDF": norm_sdf,
    "Spatial_W": sdf,
    "Regions": regions,
    "RegionsOHE": regions_ohe,
    "Coords": meshing,
    "Norm": [norm_min, norm_max],
    "Metadata": f"Val dataset, {len(val_data)} openFOAM simulations of 2D brake plate, 128x512. Re = [{min(val_re)}, {max(val_re)}]. Objects: Data, pin/fluid Mask, SDF grid, coordinates grid.",
}

ood_test_dict = {
    "Data": ood_test_data,
    "Mask": pin_mask,
    "SDF": norm_sdf,
    "Spatial_W": sdf,
    "Regions": regions,
    "RegionsOHE": regions_ohe,
    "Coords": meshing,
    "Norm": [norm_min, norm_max],
    "Metadata": f"Training dataset, {len(ood_test_data)} openFOAM simulations of 2D brake plate, 128x512. Re = [{min(ood_test_re)}, {max(ood_test_re)}]. Objects: Data, pin/fluid Mask, SDF grid, coordinates grid.",
}

id_test_dict = {
    "Data": id_test_data,
    "Mask": pin_mask,
    "SDF": norm_sdf,
    "Spatial_W": sdf,
    "Regions": regions,
    "RegionsOHE": regions_ohe,
    "Coords": meshing,
    "Norm": [norm_min, norm_max],
    "Metadata": f"Training dataset, {len(id_test_data)} openFOAM simulations of 2D brake plate, 128x512. Re = [{min(id_test_re)}, {max(id_test_re)}]. Objects: Data, pin/fluid Mask, SDF grid, coordinates grid.",
}


torch.save(train_dict, "train_dataset.pt")
torch.save(val_dict, "val_dataset.pt")
torch.save(ood_test_dict, "ood_test_dataset.pt")
torch.save(id_test_dict, "id_test_dataset.pt")


# /***********************************

print(f"Successfully processed and saved    {len(processed_data)} samples.")
print(f"Synthetic inlet_u tensor shape:     {processed_data[0]['x'].shape}")
print(f"Inlet U scalar shape:               {processed_data[0]['inlet_u'].shape}")
print(f"Re scalar shape:                    {processed_data[0]['Re'].shape}")
print(f"Target tensor 'y' shape:            {processed_data[0]['y'].shape}")
print(f"Mask tensor shape:                  {pin_mask.shape}")
print(f"SDF tensor shape:                   {norm_sdf.shape}")
print(f"Spatial weights tensor shape:       {sdf.shape}")
print(f"Regions tensor shape:               {regions.shape}")
print(f"Regions OHE tensor shape:           {regions_ohe.shape}")
print(f"Coordinates tensor shape:           {meshing.shape}")
print(f"U Normalisation values:             {norm_min} | {norm_max}")
print(f"Length of dataset:                  {len(processed_data)}")
print(f"Length of train data set:           {len(train_data)}")
print(f"Length of val data set:             {len(val_data)}")
print(f"Length of OOD test data set:        {len(ood_test_data)}")
print(f"Length of ID test data set:         {len(id_test_data)}")

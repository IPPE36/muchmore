import os

import numpy as np

from source.field import mesh_field


if __name__ == "__main__":

    rho_pp = 0.95  # g/cm³
    rho_ps = 1.07  # g/cm³
    out_size = 130.0 * 1e-3  # microns RVE box size
    spacing = 0.001015625  # mm
    out_shape = 128  # voxels rve size
    out_dim = 3

    name_phase_a = "PHASE-PS"
    name_phase_b = "PHASE-PP"

    field = np.load(os.path.join("data", "microstructures", "reconstructions", "laura.npy"))

    mesh_field(
        field=field,
        element_order=1,
        h=0.02,
        name_model="laura",
        spacing=spacing,
        load_case="Tensile-X",
        strain=0.50,
        name_phase_a=name_phase_a,
        name_phase_b=name_phase_b,
        tie_constraint=False,
        static_solver=False,
        linear_mat=False,
    )

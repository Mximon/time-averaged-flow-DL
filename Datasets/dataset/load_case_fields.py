import os

import pyvista as pv


def load_case_fields(case_path):

    abs_case_path = os.path.abspath(case_path)
    foam_file = os.path.join(abs_case_path, "case.foam")
    poly_symlink = os.path.join(abs_case_path, "constant")

    parent_dir = os.path.dirname(abs_case_path)
    actual_constant_dir = os.path.join(parent_dir, "constant")

    symlink_created = False
    if not os.path.exists(poly_symlink) and os.path.exists(actual_constant_dir):
        os.symlink(actual_constant_dir, poly_symlink)
        symlink_created = True

    # Création du fichier leurre .foam
    if not os.path.exists(foam_file):
        with open(foam_file, "w") as f:
            f.write("")

    try:
        reader = pv.POpenFOAMReader(foam_file)
        reader.enable_all_cell_arrays()

        time_values = reader.time_values
        if not time_values:
            return None

        reader.set_active_time_value(time_values[-1])
        data = reader.read()

        return data

    finally:
        # Nettoyage du lien temporaire
        if symlink_created and os.path.islink(poly_symlink):
            os.unlink(poly_symlink)

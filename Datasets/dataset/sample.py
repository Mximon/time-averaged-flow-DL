import pyvista as pv


def sample(internal_mesh, nx, ny, dx, dy, x_min, y_min):
    # pv.ImageData generates a perfect rectilinear grid and handles the memory ordering natively.
    ml_grid = pv.ImageData(
        dimensions=(nx, ny, 1), spacing=(dx, dy, 1.0), origin=(x_min, y_min, 0.0005)
    )

    # 3. Interpolate OpenFOAM data onto the ML Grid
    resampled_data = ml_grid.sample(internal_mesh)

    U = resampled_data.point_data["UMean"]
    p = resampled_data.point_data["pMean"]
    R = resampled_data.point_data["UPrime2Mean"]

    # Reshape into 256 (Height) x 512 (Width) grids (transpose handles meshgrid indexing)
    U_grid = U[:, 0].reshape(ny, nx)
    V_grid = U[:, 1].reshape(ny, nx)
    P_grid = p.reshape(ny, nx)
    uu_grid = R[:, 0].reshape(ny, nx)
    vv_grid = R[:, 1].reshape(ny, nx)
    uv_grid = R[:, 3].reshape(ny, nx)

    return U_grid, V_grid, P_grid, uu_grid, uv_grid, vv_grid

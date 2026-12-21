import torch

# Exact obstacle grid indices from cell-center coordinates:
# Solid occupies y-indices [0..19] (20 cells = 10 mm) and x-indices [50..83] (34 cells = 17 mm)
J_TOP_SOLID = 20
I_LEFT_SOLID = 50
I_RIGHT_SOLID = 84

DX = 0.0005
DY = 0.0005
D_HEIGHT = 0.010
L_LENGTH = 0.017


def compute_exact_pin_forces_and_cf(
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    inlet_u: float,
    Re: float,
    dx: float = DX,
    dy: float = DY,
    j_top_solid: int = J_TOP_SOLID,
    i_left_solid: int = I_LEFT_SOLID,
    i_right_solid: int = I_RIGHT_SOLID,
):
    """
    Computes local Skin Friction Coefficient (Cf) along each of the 3 exposed faces
    of the 10mm x 17mm rectangular obstacle, the global (length-weighted) Cf, plus
    Drag Coefficient (Cd) and Lift Coefficient (Cl).

    Uses 2nd-order one-sided finite differences from the no-slip wall (u_wall = v_wall = 0)
    with cell centers at 0.5*dx and 1.5*dx: du/dn = (9 * u_1 - u_2) / (3 * dx).
    """
    nu = 1.5e-5
    q_inf = 0.5 * (inlet_u**2) + 1e-12

    # 1. Front face
    p_front = p[0:j_top_solid, i_left_solid - 1]
    v_front_1 = v[0:j_top_solid, i_left_solid - 1]
    v_front_2 = v[0:j_top_solid, i_left_solid - 2]
    wss_front = nu * (9.0 * v_front_1 - v_front_2) / (3.0 * dx)
    cf_front = wss_front / q_inf

    # 2. Top face
    p_top = p[j_top_solid, i_left_solid:i_right_solid]
    u_top_1 = u[j_top_solid, i_left_solid:i_right_solid]
    u_top_2 = u[j_top_solid + 1, i_left_solid:i_right_solid]
    wss_top = nu * (9.0 * u_top_1 - u_top_2) / (3.0 * dy)
    cf_top = wss_top / q_inf

    # 3. Rear face
    p_rear = p[0:j_top_solid, i_right_solid]
    v_rear_1 = v[0:j_top_solid, i_right_solid]
    v_rear_2 = v[0:j_top_solid, i_right_solid + 1]
    wss_rear = nu * (9.0 * v_rear_1 - v_rear_2) / (3.0 * dx)
    cf_rear = wss_rear / q_inf

    total_length = 2.0 * D_HEIGHT + L_LENGTH
    cf_global = (
        (
            torch.sum(torch.abs(cf_front)) * dy
            + torch.sum(torch.abs(cf_top)) * dx
            + torch.sum(torch.abs(cf_rear)) * dy
        )
        / total_length
    ).item()

    F_drag = torch.sum(p_front - p_rear) * dy + torch.sum(wss_top) * dx
    F_lift = -torch.sum(p_top) * dx + torch.sum(wss_front + wss_rear) * dy

    dyn_head = q_inf * D_HEIGHT
    Cd = (F_drag / dyn_head).item()
    Cl = (F_lift / dyn_head).item()

    return cf_front, cf_top, cf_rear, cf_global, Cd, Cl

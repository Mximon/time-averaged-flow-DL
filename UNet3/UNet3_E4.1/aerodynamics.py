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
):
    """
    Computes exact local Skin Friction Coefficient (Cf) along each of the 3 exposed faces
    of the 10mm x 17mm rectangular obstacle, the global (length-weighted) Cf, plus
    Drag Coefficient (Cd) and Lift Coefficient (Cl).

    Uses 2nd-order one-sided finite differences from the no-slip wall (u_wall = v_wall = 0)
    with cell centers at 0.5*dx and 1.5*dx: du/dn = (9 * u_1 - u_2) / (3 * dx).
    """
    # Kinematic viscosity nu = U_inlet * D / Re (m^2/s)
    nu = (inlet_u * D_HEIGHT) / max(Re, 1e-6)

    # Kinematic dynamic pressure: 0.5 * U_inlet^2 (rho = 1 convention)
    q_inf = 0.5 * (inlet_u**2) + 1e-12

    # --- 1. FRONT FACE (x = 25.0 mm, i_fluid = 49, j = 0:20, normal = (-1, 0)) ---
    p_front = p[0:J_TOP_SOLID, I_LEFT_SOLID - 1]  # (20,)
    v_front_1 = v[0:J_TOP_SOLID, I_LEFT_SOLID - 1]
    v_front_2 = v[0:J_TOP_SOLID, I_LEFT_SOLID - 2]
    # Outward normal is -x, so dv/dn = (9 * v_1 - v_2) / (3 * DX)
    wss_front = nu * (9.0 * v_front_1 - v_front_2) / (3.0 * DX)  # (20,) upward shear
    cf_front = wss_front / q_inf  # (20,)

    # --- 2. TOP FACE (y = 10.0 mm, j_fluid = 20, i = 50:84, normal = (0, +1)) ---
    p_top = p[J_TOP_SOLID, I_LEFT_SOLID:I_RIGHT_SOLID]  # (34,)
    u_top_1 = u[J_TOP_SOLID, I_LEFT_SOLID:I_RIGHT_SOLID]
    u_top_2 = u[J_TOP_SOLID + 1, I_LEFT_SOLID:I_RIGHT_SOLID]
    # Outward normal is +y, so du/dy_wall = (9 * u_1 - u_2) / (3 * DY)
    wss_top = nu * (9.0 * u_top_1 - u_top_2) / (3.0 * DY)  # (34,) streamwise shear
    cf_top = wss_top / q_inf  # (34,)

    # --- 3. REAR FACE (x = 42.0 mm, i_fluid = 84, j = 0:20, normal = (+1, 0)) ---
    p_rear = p[0:J_TOP_SOLID, I_RIGHT_SOLID]  # (20,)
    v_rear_1 = v[0:J_TOP_SOLID, I_RIGHT_SOLID]
    v_rear_2 = v[0:J_TOP_SOLID, I_RIGHT_SOLID + 1]
    # Outward normal is +x, so dv/dx_wall = (9 * v_1 - v_2) / (3 * DX)
    wss_rear = nu * (9.0 * v_rear_1 - v_rear_2) / (3.0 * DX)  # (20,) upward shear
    cf_rear = wss_rear / q_inf  # (20,)

    # Global Cf: length-weighted average over all 3 exposed faces (wetted perimeter = 2*D + L)
    total_length = 2.0 * D_HEIGHT + L_LENGTH
    cf_global = (
        (
            torch.sum(torch.abs(cf_front)) * DY
            + torch.sum(torch.abs(cf_top)) * DX
            + torch.sum(torch.abs(cf_rear)) * DY
        )
        / total_length
    ).item()

    # --- 4. INTEGRATE DRAG (X-FORCE) & LIFT (Y-FORCE) ---
    # Drag = Pressure drag (Front - Rear) + Viscous skin friction on Top wall
    F_drag_pressure = torch.sum(p_front - p_rear) * DY
    F_drag_viscous = torch.sum(wss_top) * DX
    F_drag = F_drag_pressure + F_drag_viscous

    # Lift = Pressure lift on Top wall (-p_top) + Viscous vertical shear on Front & Rear walls
    # (Note: Reference bottom pressure p_ref taken as mean of front/rear base or 0 gauge)
    F_lift_pressure = -torch.sum(p_top) * DX
    F_lift_viscous = torch.sum(wss_front + wss_rear) * DY
    F_lift = F_lift_pressure + F_lift_viscous

    # Normalize by dynamic pressure head * obstacle height D: 0.5 * U_inlet^2 * D
    dyn_head = q_inf * D_HEIGHT
    Cd = (F_drag / dyn_head).item()
    Cl = (F_lift / dyn_head).item()

    return cf_front, cf_top, cf_rear, cf_global, Cd, Cl

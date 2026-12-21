import os
import shutil
import subprocess
import queue
import argparse
import multiprocessing
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

"""
Runs concurrent OpenFOAM simulations, designed for google colab but can be adapted quickly for local runs
Requires the desired inlet velocities to be stored in a csv file in the same folder as this script
"""


# ==============================================================================
# CONFIGURATION
# ==============================================================================
L_OBS = 0.017
X_UP = 5.0 * L_OBS  # length upstream
X_DOWN = 15.0 * L_OBS  # length downstream
DOMAIN_LENGTH = X_UP + L_OBS + X_DOWN

CSV_PATH = "inlet_velocities.csv"
DRIVE_PROJECT_DIR = os.getcwd()
LOCAL_SCRATCH_DIR = "/content/scratch"  # local ssd drive from colab

df = pd.read_csv(os.path.join(DRIVE_PROJECT_DIR, CSV_PATH), sep=",", decimal=".")
inlet_velocities = df["U_inlet"].dropna().tolist()


# ==============================================================================
# Utils
# ==============================================================================
def get_latest_time_dir(worker_dir):
    """gets latest time folder in sim folder"""
    time_dirs = []
    for item in os.listdir(worker_dir):
        item_path = os.path.join(worker_dir, item)
        if os.path.isdir(item_path):
            try:
                val = float(item)
                if val > 0:
                    time_dirs.append((val, item))
            except ValueError:
                continue
    if time_dirs:
        time_dirs.sort(key=lambda x: x[0])
        return time_dirs[-1][1]
    return None


def clean_worker(worker_dir):
    """clean files from previous sim"""
    for item in os.listdir(worker_dir):
        item_path = os.path.join(worker_dir, item)
        if os.path.isdir(item_path):
            try:
                val = float(item)
                if val > 0:
                    shutil.rmtree(item_path)
            except ValueError:
                pass

    pp_dir = os.path.join(worker_dir, "postProcessing")
    if os.path.exists(pp_dir):
        shutil.rmtree(pp_dir)


def setup_worker_directories(worker_dirs):
    """create the worker folders"""
    print(
        f">>> Initialisation of {len(worker_dirs)} workspaces in {LOCAL_SCRATCH_DIR} ..."
    )
    os.makedirs(LOCAL_SCRATCH_DIR, exist_ok=True)
    subprocess.run(["chown", "-R", "foamuser:foamuser", LOCAL_SCRATCH_DIR], check=True)

    for worker_path in worker_dirs:
        if os.path.exists(worker_path):
            shutil.rmtree(worker_path)
        os.makedirs(worker_path)

        for folder in ["0", "constant", "system"]:
            src = os.path.join(DRIVE_PROJECT_DIR, folder)
            dst = os.path.join(worker_path, folder)
            if os.path.exists(src):
                shutil.copytree(src, dst)
    print(">>> Initialisation terminée.\n")


# ==============================================================================
# SIMULATION ROUTINE
# ==============================================================================
def run_simulation(u, worker_dir):
    u_tag = f"{u:.4f}"
    dest_dir = os.path.join(DRIVE_PROJECT_DIR, f"data_U_{u_tag}")
    worker_name = os.path.basename(worker_dir)

    # Verification : checks if the sim already exists
    if os.path.exists(dest_dir):
        print(f"[SKIP] Result already present for U = {u} m/s in {dest_dir}")
        return

    print(f"\n[START] Starting U = {u} m/s sur {worker_name}\n")

    clean_worker(worker_dir)

    template_u = os.path.join(worker_dir, "0/U.template")
    target_u = os.path.join(worker_dir, "0/U")
    if not os.path.exists(template_u):
        print(f"[ERROR] '{template_u}' introuvable.")
        return

    with open(template_u, "r") as f:
        u_content = f.read().replace("#INLET_VELOCITY#", str(u))

    with open(target_u, "w") as f:
        f.write(u_content)

    # Sim times
    nu = 1.5e-05
    H_obs = 0.010
    Re = (u * H_obs) / nu
    t_ft = DOMAIN_LENGTH / float(u)

    if Re < 80:
        n_stabilize, n_average = 4.0, 2.0
    elif Re < 500:
        n_stabilize, n_average = 8.0, 12.0
    else:
        n_stabilize, n_average = 10.0, 15.0

    start_averaging = round(n_stabilize * t_ft, 4)
    end_time = round((n_stabilize + n_average) * t_ft, 4)

    # updates control dict in worker dir with simulation specific values
    template_cd = os.path.join(worker_dir, "system/controlDict.template")
    target_cd = os.path.join(worker_dir, "system/controlDict")

    with open(template_cd, "r") as f:
        cd_content = (
            f.read()
            .replace("#START_AVERAGING#", str(start_averaging))
            .replace("#END_TIME#", str(end_time))
            .replace("#INLET_VELOCITY#", str(u))
        )

    with open(target_cd, "w") as f:
        f.write(cd_content)

    # Makes sure foamuser has rights
    subprocess.run(["chown", "-R", "foamuser:foamuser", worker_dir], check=True)
    subprocess.run(["chmod", "-R", "777", worker_dir], check=True)

    # run pimpleFoam
    log_path = os.path.join(worker_dir, "log.pimpleFoam")
    foam_cmd = (
        f"su - foamuser -c 'source /usr/lib/openfoam/openfoam2512/etc/bashrc && "
        f'cd "{worker_dir}" && pimpleFoam\''
    )

    try:
        with open(log_path, "w") as log_file:
            subprocess.run(
                ["bash", "-c", foam_cmd],
                cwd=worker_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print(f"\n[SUCCESS] pimpleFoam achevé pour U = {u} m/s")
    except subprocess.CalledProcessError:
        print(f"\n[ERROR] Échec du calcul U = {u} m/s. Consultez {log_path}")
        return

    # saves files in main drive
    latest_time = get_latest_time_dir(worker_dir)
    if not latest_time:
        print(f"[WARN] Aucun pas de temps exploitable pour U = {u} m/s")
        return

    os.makedirs(dest_dir, exist_ok=True)

    # final timestep
    src_latest = os.path.join(worker_dir, latest_time)
    dst_latest = os.path.join(dest_dir, latest_time)
    if os.path.exists(dst_latest):
        shutil.rmtree(dst_latest)
    shutil.copytree(src_latest, dst_latest)

    # postProcessing
    src_pp = os.path.join(worker_dir, "postProcessing")
    dst_pp = os.path.join(dest_dir, "postProcessing")
    if os.path.exists(src_pp):
        if os.path.exists(dst_pp):
            shutil.rmtree(dst_pp)
        shutil.copytree(src_pp, dst_pp)

    # log
    if os.path.exists(log_path):
        shutil.copy2(log_path, os.path.join(dest_dir, "log.pimpleFoam"))

    print(f"[SAVED] Résultats sauvegardés sur Drive : {dest_dir}")


def worker_task(u, dir_queue):
    worker_dir = dir_queue.get()
    try:
        run_simulation(u, worker_dir)
    finally:
        dir_queue.put(worker_dir)
        dir_queue.task_done()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cores", type=int, default=3, help="Nombre de simulations parallèles"
    )
    args = parser.parse_args()

    # Détection automatique du CPU disponible sur la machine Colab
    available_cpus = multiprocessing.cpu_count()
    n_workers = min(args.cores, available_cpus)
    print(f">>> Coeurs détectés : {available_cpus} | Workers alloués : {n_workers}")

    worker_dirs = [
        os.path.join(LOCAL_SCRATCH_DIR, f"run_worker_{i+1}") for i in range(n_workers)
    ]
    setup_worker_directories(worker_dirs)

    dir_queue = queue.Queue()
    for d in worker_dirs:
        dir_queue.put(d)

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(worker_task, u, dir_queue) for u in inlet_velocities]
        for future in futures:
            future.result()

    print(">>> All simulations finished.")

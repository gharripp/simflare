import numpy as np
import os
import importlib.util
import traceback # Import traceback for detailed error printing

# --- Check for simsopt installation ---
simsopt_spec = importlib.util.find_spec("simsopt")
if simsopt_spec is None:
    print("Error: The 'simsopt' library is required but not found.")
    exit()
else:
    from simsopt import load as simsopt_load

# --- Check for pyvista installation ---
pyvista_spec = importlib.util.find_spec("pyvista")
if pyvista_spec is None:
    print("Error: The 'pyvista' library is required for STL surface export but not found.")
    print("Please install it in your environment: 'conda install -c conda-forge pyvista'")
    exit()
else:
    import pyvista

def get_numpy_grid_from_simsopt_surface(surface_obj, num_phi, num_theta):
    """
    Gets a grid of points as a NumPy array from a simsopt Surface object.
    This version calls gamma() without arguments, as required by the error message.
    """
    try:
        print("  Calling gamma() without arguments...")
        gamma_xyz = surface_obj.gamma()

        if gamma_xyz is None or gamma_xyz.size == 0:
            print(f"  Error: {type(surface_obj).__name__}.gamma() returned None or empty array.")
            return None

        actual_num_phi = gamma_xyz.shape[0]
        actual_num_theta = gamma_xyz.shape[1]
        print(f"  gamma() returned array with shape: ({actual_num_phi}, {actual_num_theta}, 3)")

        if len(gamma_xyz.shape) != 3 or gamma_xyz.shape[2] != 3:
             print(f"  Error: Unexpected shape from gamma(): {gamma_xyz.shape}.")
             return None

        return gamma_xyz
    except Exception as e:
        print(f"Error evaluating simsopt surface {getattr(surface_obj, 'name', 'Unnamed')}: {e}")
        traceback.print_exc()
        return None


# --- Main Script ---
json_filepath = 'designA_surfaces_08082025.json'
output_dir = 'stl_files'

# --- RESOLUTION PARAMETERS ---
num_eval_points_surf_phi = 128
num_eval_points_surf_theta = 256

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# 1. Load the list of surface objects from the JSON file
print(f"Loading simsopt objects from: {json_filepath}")
surface_list = []
try:
    loaded_data = simsopt_load(json_filepath)
    if isinstance(loaded_data, list):
         surface_list = loaded_data
         print(f"Successfully loaded {len(surface_list)} surface objects.")
    else:
        print("Loaded a single object. Assuming it's a surface and wrapping it in a list.")
        surface_list = [loaded_data]

except FileNotFoundError:
    print(f"Error: File not found at {json_filepath}")
    exit()
except Exception as e:
    print(f"Error loading file with simsopt.load: {e}")
    traceback.print_exc()
    exit()

# --- Process Surfaces (Export as STL using PyVista) ---
if not surface_list:
    print("\nNo surfaces found or loaded.")
else:
    for i, surface_obj in enumerate(surface_list):
        if not hasattr(surface_obj, 'gamma'):
            print(f"\nSkipping item {i} as it does not appear to be a surface object.")
            continue

        surface_name = getattr(surface_obj, 'name', f'surface_{i}')
        print(f"\nProcessing Surface: {surface_name} for STL export...")

        points_xyz = get_numpy_grid_from_simsopt_surface(
            surface_obj,
            num_phi=num_eval_points_surf_phi,
            num_theta=num_eval_points_surf_theta
        )

        if points_xyz is not None:
            try:
                grid = pyvista.StructuredGrid()
                grid.points = points_xyz.reshape(-1, 3, order='F')
                grid.dimensions = (points_xyz.shape[1], points_xyz.shape[0], 1)

                surface_mesh = grid.extract_geometry().triangulate()
                
                if surface_mesh is None or surface_mesh.n_points == 0:
                    print("Error: Failed to extract surface mesh from the grid.")
                    continue

                # MODIFIED: Changed .n_faces to .n_cells
                print(f"  Generated mesh with {surface_mesh.n_points} points and {surface_mesh.n_cells} cells (faces).")
                
                output_filename_stl = os.path.join(output_dir, f"{surface_name}.stl")
                
                surface_mesh.save(output_filename_stl, binary=True)
                print(f"  Successfully exported to {output_filename_stl}")

            except Exception as e:
                print(f"  Error exporting surface {surface_name} with PyVista:")
                traceback.print_exc()
        else:
            print(f"Could not generate points for surface {surface_name}.")

print(f"\n✅ Processing finished. Output files are in the '{output_dir}' directory.")
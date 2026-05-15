import json
import numpy as np
import cadquery as cq
import os
import importlib.util
import traceback # Import traceback for detailed error printing

# --- Check for simsopt installation ---
simsopt_spec = importlib.util.find_spec("simsopt")
if simsopt_spec is None:
    print("Error: The 'simsopt' library is required but not found.")
    print("Please install it, e.g., using 'pip install simsopt'")
    exit()
else:
    # Corrected import for modern simsopt
    from simsopt import load as simsopt_load

# --- Check for cadquery installation ---
cq_spec = importlib.util.find_spec("cadquery")
if cq_spec is None:
    print("Error: The 'cadquery' library is required but not found.")
    print("Please install it in your conda environment using:")
    print("conda install -c conda-forge cadquery")
    exit()

def get_points_from_simsopt_curve(curve_obj):
    """
    Gets points from a simsopt Curve object using its internal quadpoints.
    """
    try:
        # The .gamma() method provides the coordinates
        gamma_xyz = curve_obj.gamma()
        if gamma_xyz is None or gamma_xyz.size == 0:
            print(f"  Error: {type(curve_obj).__name__}.gamma() returned None or empty array.")
            return None
            
        cq_points = [cq.Vector(p[0], p[1], p[2]) for p in gamma_xyz]
        
        # A closed spline in CadQuery is created by providing a list of points
        # where the start and end points are not the same. CadQuery handles the closure.
        return cq_points
        
    except Exception as e:
        print(f"Error evaluating simsopt curve {getattr(curve_obj, 'name', 'Unnamed')}: {e}")
        traceback.print_exc()
        return None

# --- Main Script ---
# MODIFIED: Point to the new JSON file
json_filepath = 'designA_surfaces_08082025.json'
output_dir = 'step_files'

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# 1. Load the list of coil configurations from the JSON file
print(f"Loading simsopt objects from: {json_filepath}")
all_coil_configs = []
try:
    # The JSON directly contains the list of coil configurations
    loaded_data = simsopt_load(json_filepath)
    if isinstance(loaded_data, list):
         all_coil_configs = loaded_data
         print(f"Successfully loaded {len(all_coil_configs)} coil configurations.")
    else:
        print(f"Error: Expected a list of configurations from simsopt.load(), but got {type(loaded_data)}.")
        exit()
except FileNotFoundError:
    print(f"Error: File not found at {json_filepath}")
    exit()
except Exception as e:
    print(f"Error loading file with simsopt.load: {e}")
    traceback.print_exc()
    exit()


# --- Process Coils (Export as STEP using CadQuery) ---
if not all_coil_configs:
    print("\nNo coil configurations found or loaded.")
else:
    # MODIFIED: Loop over each configuration
    for config_idx, coil_list in enumerate(all_coil_configs):
        print(f"\n--- Processing Configuration {config_idx} ---")
        
        for coil_obj in coil_list:
            coil_name = getattr(coil_obj, 'name', f'Config{config_idx}_Coil_unnamed')
            print(f"  Processing Coil: {coil_name} for STEP export...")
            
            if not hasattr(coil_obj, 'curve'):
                print(f"  Error: Coil object {coil_name} does not have a 'curve' attribute.")
                continue
                
            curve_obj = coil_obj.curve
            points = get_points_from_simsopt_curve(curve_obj)

            if points:
                if len(points) < 2:
                    print(f"  Error: Not enough points ({len(points)}) to create spline for {coil_name}")
                    continue

                try:
                    print(f"  Generating CadQuery wire for {coil_name} from {len(points)} points...")
                    # For a closed spline, provide the points without duplicating the endpoint
                    wire = cq.Workplane("XY").spline(points).close().wire()

                    if not wire:
                        print(f"  Error: Failed to create wire for {coil_name}.")
                        continue

                    # MODIFIED: Include configuration index in the filename for clarity
                    output_filename = os.path.join(output_dir, f"config_{config_idx}_{coil_name}.step")
                    cq.exporters.export(wire, output_filename)
                    print(f"  Successfully exported to {output_filename}")

                except Exception as e:
                    print(f"  Error exporting {coil_name} with CadQuery:")
                    traceback.print_exc()
            else:
                print(f"  Could not generate points for curve of {coil_name}.")

print(f"\n✅ Processing finished. Output files are in the '{output_dir}' directory.")

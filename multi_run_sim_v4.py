import json
import os
import multiprocessing
import numpy as np  # Required for safe type serialization to JSON
from functools import partial
from blobsimv4 import Simulation

# Prevents pygame from trying to open display windows in headless background processes
os.environ["SDL_VIDEODRIVER"] = "dummy" 

NUM_RUNS = 30
MAX_DAYS = 60
BATCH_SIZE = multiprocessing.cpu_count() - 1

BASE_PARAMS = {
    'day_length_ticks': 300,
    'daily_apple_count': 200,
    'starting_blobs': 40,
    'num_trees': 20,
    'sight_food': 100.0,
    'sight_blob': 120.0,
}

PERCENTAGES_TO_TEST = [5, 10, 25, 50, 75, 100]


class NumpyEncoder(json.JSONEncoder):
    """Custom encoder to handle NumPy data types during JSON serialization."""
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def run_single_species_trajectory(run_id, species_type, current_params):
    """Simulates a single species over the horizon of MAX_DAYS."""
    local_params = current_params.copy()
    local_params['species'] = species_type
    
    sim = Simulation(params=local_params, seed=run_id, headless=True)
    history_snapshots = []
    
    for day in range(1, MAX_DAYS + 1):
        sim.tick = 0 
        while sim.tick < sim.day_length_ticks:
            sim.manage_apple_spawns()
            
            for b in sim.blobs:
                action = b.choose_action()
                b.move(action, sim.apples, sim.blobs, sim.base_tick_cost)
                
            sim.handle_collisions()
            sim.tick += 1
            
        sim.history.record(sim.day, sim.blobs)
        
        latest_snapshot = sim.history.active_species_history[-1]
        history_snapshots.append(latest_snapshot)
        
        sim.end_of_day()

        if not any(b.energy > 0 for b in sim.blobs):
            break
            
    return history_snapshots


def run_single_simulation_pair(run_id, current_params):
    """
    Runs a synchronous pair (implicit & explicit separately)
    """
    print(f"Starting Run Pair {run_id} (Pool Size: {current_params['selection_pressure_pct']}%)...")
    
    imp_history = run_single_species_trajectory(run_id, 'implicit', current_params)
    exp_history = run_single_species_trajectory(run_id, 'explicit', current_params)
    
    combined_run_history = []
    total_days = max(len(imp_history), len(exp_history))
    
    for d_idx in range(total_days):
        day_data = {'day': d_idx}
        
        if d_idx < len(imp_history):
            day_data['imp_all'] = imp_history[d_idx]
        else:
            day_data['imp_all'] = None
            
        if d_idx < len(exp_history):
            day_data['exp_all'] = exp_history[d_idx]
        else:
            day_data['exp_all'] = None
            
        combined_run_history.append(day_data)
        
    return combined_run_history


def run_batch_experiment():
    print(f"================================================================")
    print(f"STARTING MULTI-BATCH EXPERIMENT USING {BATCH_SIZE} CORES")
    print(f"================================================================")
    
    for pct in PERCENTAGES_TO_TEST:
        
        current_params = BASE_PARAMS.copy()
        current_params['selection_pressure_pct'] = pct
        
        worker_function = partial(run_single_simulation_pair, current_params=current_params)
        
        with multiprocessing.Pool(processes=BATCH_SIZE) as pool:
            results = pool.map(worker_function, range(NUM_RUNS))

        output_filename = f'experiment_results_v2_{pct}.json'
        
        with open(output_filename, 'w') as f:
            json.dump(results, f, cls=NumpyEncoder, indent=4)
            
        print(f"Data successfully written to '{output_filename}'")
        
    print(f"\n================================================================")
    print(f"ALL EXPERIMENTS COMPLETE! All JSON reports generated successfully.")
    print(f"================================================================")


if __name__ == "__main__":
    run_batch_experiment()
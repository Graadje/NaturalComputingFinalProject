import json
import os
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

PERCENTAGES_TO_PLOT = [5, 10, 25, 50, 75, 100]
OUTPUT_PREFIX = 'extinction_analysis'

GROUPS = ['imp_all', 'exp_all']

STYLE_MAP = {
    'imp_all': {'color': '#1f77b4', 'ls': '-', 'lw': 2.0, 'label': 'blIbs (Implicit Survival)'},
    'exp_all': {'color': '#ff7f0e', 'ls': '-', 'lw': 2.0, 'label': 'BlEbs (Explicit Optimization)'}
}

GENE_KEYS = ['speed', 'appetite_threshold', 'p_food', 'p_random', 'p_rest', 'p_toward_blobs', 'p_away_blobs']
GENE_LABELS = {
    'speed': 'Speed',
    'appetite_threshold': 'Appetite Threshold',
    'p_food': 'P(food)',
    'p_random': 'P(random)',
    'p_rest': 'P(rest)',
    'p_toward_blobs': 'P(toward blobs)',
    'p_away_blobs': 'P(away blobs)',
}

def plot_clean_groups(ax, data_source, key, ylabel, title, max_days, days, is_variance=False):
    ax.set_facecolor('#fdfdfd')
    ax.grid(True, ls='--', alpha=0.4, color='#cccccc')
    
    with np.errstate(divide='ignore', invalid='ignore'):
        for g in GROUPS:
            cfg = STYLE_MAP[g]
            matrix = data_source[g] if is_variance else data_source[g][key]
            
            mu = np.fromiter((np.nanmean(matrix[:, col]) if not np.all(np.isnan(matrix[:, col])) else np.nan 
                              for col in range(max_days)), dtype=float)
            
            ax.plot(days, mu, color=cfg['color'], ls=cfg['ls'], lw=cfg['lw'], marker='o', markersize=3, label=cfg['label'])
            
            if not is_variance:
                sd = np.fromiter((np.nanstd(matrix[:, col]) if not np.all(np.isnan(matrix[:, col])) else np.nan 
                                   for col in range(max_days)), dtype=float)
                ax.fill_between(days, np.maximum(0, mu - sd), mu + sd, color=cfg['color'], alpha=0.1)

    ax.set_ylabel(ylabel, fontsize=9, fontweight='bold')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.tick_params(labelsize=8)
    ax.set_xlim(1, max_days)


def process_batch(pct):
    """Parses individual JSON simulation files and generates comparative plots in dedicated subdirectories."""
    input_file = f'experiment_results_v2_{pct}.json'
    output_dir = f'results_v2_{pct}'
    
    if not os.path.exists(input_file):
        print(f"Skipping {pct}%: Target file '{input_file}' not found.")
        return

    print(f"\nProcessing Batch {pct}% from '{input_file}'...")
    
    os.makedirs(output_dir, exist_ok=True)

    with open(input_file, 'r') as f:
        data = json.load(f)

    num_runs = len(data)
    max_days = max(len(run) for run in data) if data else 0

    if max_days == 0:
        print(f"Warning: File '{input_file}' contains no valid data.")
        return

    def extract(group_key, stat, key, fill_extinct=np.nan):
        arr = np.full((num_runs, max_days), fill_extinct)
        for ri, run in enumerate(data):
            for di, day in enumerate(run):
                if group_key in day and day[group_key] is not None:
                    snap = day[group_key]
                    if stat in snap and key in snap[stat]:
                        arr[ri, di] = snap[stat][key]
        return arr

    populations = {g: extract(g, 'mean', 'population', fill_extinct=0) for g in GROUPS}
    genes_mean = {g: {k: extract(g, 'mean', k, fill_extinct=np.nan) for k in GENE_KEYS} for g in GROUPS}
    genes_var = {g: {k: extract(g, 'var', k, fill_extinct=np.nan) for k in GENE_KEYS} for g in GROUPS}

    imp_extinct_runs = 0
    exp_extinct_runs = 0
    imp_extinction_days = []
    exp_extinction_days = []

    for ri in range(num_runs):
        imp_pop_history = populations['imp_all'][ri, :]
        exp_pop_history = populations['exp_all'][ri, :]
        
        if imp_pop_history[-1] == 0:
            imp_extinct_runs += 1
            zero_indices = np.where(imp_pop_history == 0)[0]
            if len(zero_indices) > 0:
                imp_extinction_days.append(zero_indices[0] + 1)
                
        if exp_pop_history[-1] == 0:
            exp_extinct_runs += 1
            zero_indices = np.where(exp_pop_history == 0)[0]
            if len(zero_indices) > 0:
                exp_extinction_days.append(zero_indices[0] + 1)

    imp_extinct_pct = (imp_extinct_runs / num_runs) * 100.0
    exp_extinct_pct = (exp_extinct_runs / num_runs) * 100.0

    days = np.arange(1, max_days + 1)

    # 1. Population Profile
    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    plot_clean_groups(ax1, populations, 'population', 'N Count', f'Population Density Trajectories ({num_runs} Runs Aggregate) - Pool {pct}%', max_days, days, is_variance=True)

    fitness_data_exp = extract('exp_all', 'mean', 'fitness', fill_extinct=np.nan)
    fitness_data_imp = extract('imp_all', 'mean', 'fitness', fill_extinct=np.nan)

    # 1. Population Profile
    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    plot_clean_groups(ax1, populations, 'population', 'N Count', f'Population Density Trajectories ({num_runs} Runs Aggregate) - Pool {pct}%', max_days, days, is_variance=True)

    stats_text = (
        f"STABILITY ANALYSIS ({num_runs} Total Runs):\n"
        f"-----------------------------------------\n"
        f"blIbs (Implicit) Extinct: {imp_extinct_runs}/{num_runs} ({imp_extinct_pct:.1f}%)\n"
        f"  -> Avg Extinction Day: {np.mean(imp_extinction_days) if imp_extinction_days else 0:.1f}\n\n"
        f"BlEbs (Explicit) Extinct: {exp_extinct_runs}/{num_runs} ({exp_extinct_pct:.1f}%)\n"
        f"  -> Avg Extinction Day: {np.mean(exp_extinction_days) if exp_extinction_days else 0:.1f}"
    )
    ax1.text(0.02, 0.05, stats_text, transform=ax1.transAxes, fontsize=8.5,
             verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffffff', alpha=0.85, edgecolor='#aaaaaa'))

    ax1.set_xlabel('Day', fontsize=10, fontweight='bold')
    
  
    if pct == 50:
        ax2 = ax1.twinx()
        

        mu_fit_exp = np.fromiter((np.nanmean(fitness_data_exp[:, col]) if not np.all(np.isnan(fitness_data_exp[:, col])) else np.nan 
                                  for col in range(max_days)), dtype=float)
        mu_fit_imp = np.fromiter((np.nanmean(fitness_data_imp[:, col]) if not np.all(np.isnan(fitness_data_imp[:, col])) else np.nan 
                                  for col in range(max_days)), dtype=float)
        
   
        ax2.plot(days, mu_fit_exp, color='#2ca02c', ls='--', lw=2.5, label='Avg Fitness (Explicit)')
        ax2.plot(days, mu_fit_imp, color='#9467bd', ls='--', lw=2.5, label='Avg Fitness (Implicit)')
        
        ax2.set_ylabel('Average Fitness Score', fontsize=9, fontweight='bold', color='#333333')
        ax2.tick_params(axis='y', colors='#333333')
        

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, fontsize=9, loc='center right')
    else:
        ax1.legend(fontsize=9, loc='center right')
    # ---------------------------------------------------------------------------------

    fig1.tight_layout()
    fig1.savefig(os.path.join(output_dir, f'{OUTPUT_PREFIX}_1_population.png'), dpi=120, transparent=False, facecolor='white')
    plt.close(fig1)
    
    
    # 2. Gene Mean Trajectories
    fig2, axes2 = plt.subplots(len(GENE_KEYS), 1, figsize=(10, 2.2 * len(GENE_KEYS)), sharex=True)
    fig2.suptitle(f'Phenotypic Attribute Mean Profiles - Pool {pct}%', fontsize=13, fontweight='bold', y=0.99)
    for i, key in enumerate(GENE_KEYS):
        plot_clean_groups(axes2[i], genes_mean, key, GENE_LABELS[key], f'Mean Trajectory: {GENE_LABELS[key]}', max_days, days)
        if i == 0: axes2[i].legend(fontsize=8, loc='upper right')
    axes2[-1].set_xlabel('Day', fontsize=10, fontweight='bold')
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, f'{OUTPUT_PREFIX}_2_genes_mean.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # 3. Genetic Variance Profiles
    fig3, axes3 = plt.subplots(len(GENE_KEYS), 1, figsize=(10, 2.2 * len(GENE_KEYS)), sharex=True)
    fig3.suptitle(f'Genetic Variance / Diversity Stability Intercepts - Pool {pct}%', fontsize=13, fontweight='bold', y=0.99)
    for i, key in enumerate(GENE_KEYS):
        plot_clean_groups(axes3[i], {g: genes_var[g][key] for g in GROUPS}, key, f'Var({GENE_LABELS[key]})', f'Diversity Vector: {GENE_LABELS[key]}', max_days, days, is_variance=True)
        if i == 0: axes3[i].legend(fontsize=8, loc='upper right')
    axes3[-1].set_xlabel('Day', fontsize=10, fontweight='bold')
    fig3.tight_layout()
    fig3.savefig(os.path.join(output_dir, f'{OUTPUT_PREFIX}_3_genes_variance.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)

    print(f"Successfully generated all charts inside folder: '{output_dir}/'")


def run_all_plots():
    print("================================================================")
    print("STARTING AUTOMATED BATCH VISUALIZATION ENGINE")
    print("================================================================")
    
    for pct in PERCENTAGES_TO_PLOT:
        process_batch(pct)
        
    print("\n================================================================")
    print("ALL VISUALIZATIONS COMPLETED SUCCESSFULLY")
    print("================================================================")


if __name__ == "__main__":
    run_all_plots()
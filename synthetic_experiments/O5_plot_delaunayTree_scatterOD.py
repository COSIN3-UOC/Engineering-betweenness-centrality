import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

sampleSensors = 'BWPref'
#sampleSensors = 'random'

files = [
    (f'./synthetic_results/correlation_OD_DelaunayTree_fracZeroEntries0_seed20_sampleSensors_{sampleSensors}_num_sensors10errorParam0.20408.csv',  'Num. Sensors=10\nNoise Prior=0.2'),
    (f'./synthetic_results/correlation_OD_DelaunayTree_fracZeroEntries0_seed20_sampleSensors_{sampleSensors}_num_sensors100errorParam2.0408.csv',   'Num. Sensors=150\nNoise Prior=2.0')
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=False)
axes = axes.flatten()

xlabels = [0, 0.2, 0.4, 0.6]
#ylabels = [0, 200, 400, 600, 800, 1000]

for i, (fname, label) in enumerate(files):
    df = pd.read_csv(fname)

    x = df['GroundTruth_OD']
    y = df['Estimated_OD']

    # Compute R²
    r_matrix = np.corrcoef(x, y)
    R2 = r_matrix[0, 1] ** 2 if not np.isnan(r_matrix[0, 1]) else np.nan
    
    ax = axes[i]
    ax.scatter(x,y,alpha=0.5,s=30,color='tab:gray',edgecolor='black',linewidths=0.5)

    displayTolerance = 1.1       
    min_val = min(x.min(), y.min())*displayTolerance
    max_val = max(x.max(), y.max())*displayTolerance
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)
# Set local limits
    ax.set_xlim(x.min()*displayTolerance, x.max()*displayTolerance)
    ax.set_ylim(y.min()*displayTolerance, y.max()*displayTolerance)

    # Set tick label font size
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)


    # Put title inside plot (upper-left corner)
    ax.text(
        0.05, 0.92, label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left',
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
    )

    # Bottom-right: R² value
    ax.text(
        0.05, 0.75, fr"$R^2 = {R2:.3f}$",
        transform=ax.transAxes,
        fontsize=14,
        va='top',
        ha='left',
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
    )

    ax.grid(True, linestyle='--', alpha=0.5)

    #if i % 2 == 0:
    ax.set_ylabel('Estimated OD', fontsize=14)
    #if i >= 2:
    ax.set_xlabel('Ground Truth OD', fontsize=14)

    # Axis labels and ticks
    ax.set_xticks(xlabels)
    ax.set_xticklabels([f"{v}" for v in xlabels], ha='right', fontsize=12)
    #ax.set_yticks(xlabels)
    #ax.set_yticklabels([f"{v}" for v in xlabels], ha='right', fontsize=12)            

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'./synthetic_results_figs/scatterPlot_OD_delaunayTree_sampleSensors_{sampleSensors}.png', dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()
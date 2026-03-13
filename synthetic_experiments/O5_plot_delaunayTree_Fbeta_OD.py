import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import python_aux_functions.utils as utils
import matplotlib.ticker as ticker
import seaborn as sns
import networkx as nx


# Path to your CSV file
rand_seed=20
sampleSensors = 'BWPref'
#sampleSensors = 'random'
fraction_zero_entries_noise = 0

results_file_path = f'./synthetic_results/results_DelaunayTree_fracZeroEntries{fraction_zero_entries_noise}_seed{rand_seed}_sampleSensors_{sampleSensors}_global.csv'

network_nodes = pd.read_csv(f'./synthetic_data/DelaunayTree_network_withPhantom_nodes_seed{rand_seed}.csv')
network_nodes = network_nodes.set_index("node")
#network_edges = pd.read_csv(f'./synthetic_data/DelaunayTree_network_withPhantom_edges_seed{rand_seed}.csv')
#transport_network = nx.from_pandas_edgelist(network_edges, source='u', target='v', edge_attr=True,create_using=nx.Graph())
#nx.set_node_attributes(transport_network, network_nodes.to_dict(orient='index'))
numberOfPhantomNodes = sum(network_nodes['phantom'] == 1)

# Read the CSV into a DataFrame
df = pd.read_csv(results_file_path)
df = df[df['noise_param']<=2.1]

df['F_beta1'] = df.apply(lambda row: utils.fbeta_score(row['R2_OD'], row['fill_ratio'], beta=1.0), axis=1)
df['frac_sensors'] = df['num_sensors']/numberOfPhantomNodes

# Pivot the table so that rows = noise_param, columns = num_sensors, values = R2_OD
pivot = df.pivot_table(
    index='noise_param', 
    columns='frac_sensors', 
    values='F_beta1'
)

# Sort for clean plotting
pivot = pivot.sort_index(axis=0).sort_index(axis=1)

# Create the heatmap
plt.figure(figsize=(7, 5))
im = plt.imshow(
    pivot, 
    origin='lower', 
    aspect='auto', 
    cmap='cividis', 
    interpolation='nearest'
)

# --- Add contour lines on top ---
# Get numeric x and y coordinate arrays for the grid
x = np.arange(pivot.shape[1])
y = np.arange(pivot.shape[0])
X, Y = np.meshgrid(x, y)

# Add contour lines (using the same data)
cs = plt.contour(
    X, Y, pivot.values,
    levels=[0.2, 0.5, 0.7, 0.9],   # specify your contour levels here
    colors='white',
    linewidths=0.8
)

x_vals = np.array([10, 150]) / numberOfPhantomNodes
y_vals = [0.2, 2]
x_indices = [utils.closest_index(pivot.columns, x) for x in x_vals]
y_indices = [utils.closest_index(pivot.index, y) for y in y_vals]
plt.scatter(x_indices, y_indices, color='white', s=50, edgecolor='k',linewidths=0.7)  # s = marker size

# Label contour lines with their values
plt.clabel(
    cs, 
    inline=True,          # place labels inside the contours
    fontsize=10,          # label font size
    fmt='%0.2f',          # format (2 decimal places)
    colors='white'        # label text color
)

step = 2
ylabels = np.arange(0,len(pivot.index),step)
xlabels = np.arange(0,len(pivot.columns),step)

# Axis labels and ticks
plt.xticks(ticks=xlabels, labels=[f"{v:.3f}" for v in pivot.columns[::step]],rotation=45,ha='right',fontsize=10)
plt.yticks(ticks=ylabels, labels=[f"{v:.1f}" for v in pivot.index[::step]],fontsize=10)
plt.xlabel('Number of Sensors',fontsize=12)
plt.ylabel('Noise Parameter',fontsize=12)

cbar = plt.colorbar(im, label=r'$F_\beta$')
cbar.ax.set_ylabel(r'$F_\beta$', fontsize=12)
cbar.set_ticks(np.linspace(0.05, 0.99, 11))  # 11 ticks between 0 and 1
cbar.set_ticklabels([f"{v:.1f}" for v in np.linspace(0, 1, 11)])
cbar.ax.tick_params(labelsize=10) 
plt.title('OD Estimation Performance')

plt.tight_layout()
plt.savefig(f'./synthetic_results_figs/Synthetic_delaunayTree_OD_phaseDiagram_seed{rand_seed}_sampleSensors{sampleSensors}.png', dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()
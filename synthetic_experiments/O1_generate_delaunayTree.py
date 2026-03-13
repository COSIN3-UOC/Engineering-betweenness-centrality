import networkx as nx
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from shapely.geometry import LineString
import python_aux_functions.utils as utils
from scipy.spatial import KDTree
import random
import matplotlib as mpl
# import scipy.io as sio  # keep if you really need MATLAB export
# import image2net as i2n # unused here

# -------------------------------------------------------------------
# input params
# -------------------------------------------------------------------
seed=utils.get_seed()

# -------------------------------------------------------------------
# Parameters
# -------------------------------------------------------------------
np.random.seed(seed)
max_dist_edge = 400
min_dist_edge = 0
max_degree = 9
num_nodes = 300
#m = round(n * 1.6)
#p = 10
#q = 2 * p
road_speed_central_cluster = 8
road_speed_tree = 2*road_speed_central_cluster

# -------------------------------------------------------------------
# Build central cluster network
# -------------------------------------------------------------------

#generate the random points
xn = np.round(np.random.normal(loc=2000, scale=500, size=num_nodes), 0)
yn = np.round(np.random.normal(loc=2000, scale=500, size=num_nodes), 0)

central_cluster_node_uids = np.arange(len(xn))
central_cluster_nodes_df = pd.DataFrame({'uid':central_cluster_node_uids, 'x': xn, 'y': yn})

#Do the delaunay only for the random points
points = np.vstack((xn, yn)).T
tri = Delaunay(points)

edges, lengths = utils.delaunay2edges(tri)
central_cluster_edges = pd.DataFrame({'i': central_cluster_nodes_df.uid[edges[:, 0]].astype(int).tolist(), 
                                      'j': central_cluster_nodes_df.uid[edges[:, 1]].astype(int).tolist(), 
                                      'len': lengths.tolist()})

# filter & sample edges
central_cluster_edges = central_cluster_edges.loc[(central_cluster_edges.len > min_dist_edge) & (central_cluster_edges.len <= max_dist_edge)]

# -------------------------------------------------------------------
# Construct the root tree
# -------------------------------------------------------------------
transport_network = nx.from_pandas_edgelist(central_cluster_edges, source='i', target='j', edge_attr=True,create_using=nx.Graph())
nx.set_node_attributes(transport_network, central_cluster_nodes_df.to_dict(orient='index'))
edge_bet_centrality = nx.edge_betweenness_centrality(transport_network,weight='len')
nx.set_edge_attributes(transport_network, edge_bet_centrality, name='betweenness')
nx.set_edge_attributes(transport_network, road_speed_central_cluster, 'speed')

spanning_tree = nx.maximum_spanning_tree(transport_network, weight='betweenness')
for u, v, w in spanning_tree.edges(data=True):
    transport_network[u][v]['speed'] = road_speed_tree

pos = {n: (transport_network.nodes[n]['x'], transport_network.nodes[n]['y']) for n in transport_network.nodes()}

# --- Compute node distance to geometric center ---
center = np.mean(np.array(list(pos.values())), axis=0)
for n, (x, y) in pos.items():
    dist = np.linalg.norm(np.array([x, y]) - center)
    transport_network.nodes[n]['dist_to_center'] = dist

# Normalize distances to [0,1]
dists = [transport_network.nodes[n]['dist_to_center'] for n in transport_network.nodes()]
d_min, d_max = min(dists), max(dists)
for n in transport_network.nodes():
    transport_network.nodes[n]['dist_norm'] = (transport_network.nodes[n]['dist_to_center'] - d_min) / (d_max - d_min + 1e-9)

# Remove edges with exponentially decaying probability
alpha = 7.0  # strength of decay
edges_to_remove = []
for u, v in transport_network.edges():
    if transport_network[u][v]['speed'] == road_speed_central_cluster:
        d_avg = (transport_network.nodes[u]['dist_norm'] + transport_network.nodes[v]['dist_norm']) / 2
        p_remove = 1 - np.exp(-alpha * d_avg)
        if random.random() < p_remove:
            edges_to_remove.append((u, v))
transport_network.remove_edges_from(edges_to_remove)
alpha = 5.0  # strength of decay
for u, v in transport_network.edges():
    if transport_network[u][v]['speed'] == road_speed_tree:
        d_avg = (transport_network.nodes[u]['dist_norm'] + transport_network.nodes[v]['dist_norm']) / 2
        p_remove = np.exp(-alpha * d_avg)
        if random.random() < p_remove:
            transport_network[u][v]['speed'] = road_speed_central_cluster    


# -------------------------------------------------------------------
# Export data to csv's
# -------------------------------------------------------------------
edges_df = nx.to_pandas_edgelist(transport_network)
edges_df.drop(columns=['betweenness'], inplace=True)
edges_df = edges_df.rename(columns={'source': 'i'})
edges_df = edges_df.rename(columns={'target': 'j'})
edges_df.to_csv(f'./synthetic_data/DelaunayTree_network_edges_seed{seed}.csv',index=False)

nodes_df = pd.DataFrame.from_dict(dict(transport_network.nodes(data=True)), orient='index')
nodes_df.drop(columns=['dist_to_center','dist_norm'], inplace=True)
nodes_df.reset_index(inplace=True)
nodes_df.rename(columns={'index': 'node'}, inplace=True)
nodes_df.to_csv(f'./synthetic_data/DelaunayTree_network_nodes_seed{seed}.csv',index=False)
# -------------------------------------------------------------------
# Plot graph
# -------------------------------------------------------------------
# edge_values = [d['speed'] for _, _, d in transport_network.edges(data=True)]
# color_map = {road_speed_central_cluster: '#77aca2', road_speed_tree: '#031926'}
# edge_colors = [color_map[val] for val in edge_values]
# nx.draw(transport_network, pos, with_labels=False,
#         node_size=5,
#         node_color='#f4e9cd',
#         edgecolors='#000000',     # border color
#         linewidths=0.8,         # border thickness
#         edge_color=edge_colors,
#         width=1.5)
# plt.show()

delaunay_edges = [(u, v) for u, v, d in transport_network.edges(data=True) if d['speed'] == road_speed_central_cluster]
tree_edges = [(u, v) for u, v, d in transport_network.edges(data=True) if d['speed'] == road_speed_tree]

pos = {n: (transport_network.nodes[n]['x'], transport_network.nodes[n]['y']) for n in transport_network.nodes()}

#edge_values = [d['speed'] for _, _, d in G_giant.edges(data=True)]
#color_map = {road_speed_central_cluster: '#77aca2', road_speed_lattice: '#031926'}
#edge_colors = [color_map[val] for val in edge_values]

for u, v, data in transport_network.edges(data=True):
    if data.get('speed', 0):                     # avoid division by zero
        data['time'] = data['len'] / data['speed']
    else:
        data['time'] = None
# Extract time values
edge_times = [d['time'] for _, _, d in transport_network.edges(data=True)]

# Normalize the range (needed for color mapping)
vmin, vmax = min(edge_times), max(edge_times)
norm = plt.Normalize(vmin=vmin, vmax=vmax)
cmap = plt.cm.viridis_r   # or 'viridis', 'inferno', 'cividis', etc.
# Map time → color
edge_colors = [cmap(norm(t)) for t in edge_times]

fig, ax = plt.subplots(figsize=(8, 6))

nx.draw(transport_network, pos, with_labels=False,
        node_size=10,
        node_color='#AAAAAA',
        edgecolors='#000000',     # border color
        linewidths=0.8,         # border thickness
        edge_color='white',
        width=1.5)

# Draw fast edges (solid)
nx.draw_networkx_edges(
    transport_network, pos,
    edgelist=delaunay_edges,
    edge_color=[d['time'] for u, v, d in transport_network.edges(data=True) if d['speed'] == road_speed_central_cluster],
    edge_cmap=cmap,
    edge_vmin=min(edge_times),
    edge_vmax=max(edge_times),
    width=1.5,
    style='dashed',
    ax=ax
)

nx.draw_networkx_edges(
    transport_network, pos,
    edgelist=tree_edges,
    edge_color=[d['time'] for u, v, d in transport_network.edges(data=True) if d['speed'] == road_speed_tree],
    edge_cmap=cmap,
    edge_vmin=min(edge_times),
    edge_vmax=max(edge_times),
    width=1.5,
    style='solid',
    ax=ax
)


# Create ScalarMappable for colorbar
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# Add colorbar linked to the same axes
cbar = fig.colorbar(sm, ax=ax)
cbar.set_label('Travel Time', fontsize=12)
plt.axis('on')
plt.tight_layout()
#plt.show()
plt.savefig('./synthetic_results_figs/Synthetic_delaunayTree.png', dpi=300, bbox_inches='tight', facecolor='white')
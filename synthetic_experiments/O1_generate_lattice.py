#!/usr/bin/env python3
import argparse
import sys

import networkx as nx
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from shapely.geometry import LineString
import python_aux_functions.utils as utils
from scipy.spatial import KDTree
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
max_dist_edge = 300
min_dist_edge = 20
max_degree = 8
n = 300
m = round(n * 1.6)
p = 10
q = 2 * p
road_speed_central_cluster = 8
road_speed_lattice = road_speed_central_cluster

# -------------------------------------------------------------------
# Generate underlying lattice graph
# -------------------------------------------------------------------

#Generate the lattice graph
ha = np.full(p, 675)
hb = np.full(p, 1325)
xda = np.linspace(0, 2000, p)
yda = np.linspace(0, 2000, p)

#x = np.concatenate([xda, xda, ha, hb, xn])
#y = np.concatenate([ha, hb, xda, xda, yn])
node_sets = [np.column_stack((xda, ha)),
             np.column_stack((xda, hb)),
             np.column_stack((ha, xda)),
             np.column_stack((hb, xda))]

lattice_nodes_df = pd.DataFrame(columns=['uid','x','y'])
lattice_edge_list = pd.DataFrame(columns=['i','j','dist'])

curr_index = 0
for node_set in node_sets:

    #append new points
    node_uids = np.arange(len(node_set)) + curr_index
    xs = [point[0] for point in node_set]
    ys = [point[1] for point in node_set]
    new_rows = {'uid':node_uids, 'x': xs, 'y': ys}
    if len(lattice_nodes_df) == 0:
        lattice_nodes_df = pd.DataFrame(new_rows)
    else:
        lattice_nodes_df = pd.concat([lattice_nodes_df, pd.DataFrame(new_rows)], ignore_index=True)

    #set edges
    #compute distances
    dx = np.diff(xs)
    dy = np.diff(ys)
    distances = np.sqrt(dx**2 + dy**2)

    # build edge list
    new_edges = {'i': node_uids[:-1],'j': node_uids[1:],'len': distances, 'speed': road_speed_lattice}
    if len(lattice_edge_list) == 0:
        lattice_edge_list = pd.DataFrame(new_edges)
    else:
        lattice_edge_list = pd.concat([lattice_edge_list, pd.DataFrame(new_edges)], ignore_index=True)

    #set new curr index
    curr_index = max(lattice_nodes_df.uid) + 1

edge_stubs = pd.concat([lattice_edge_list.i, lattice_edge_list.j])
degree_lattice = edge_stubs.astype(int).value_counts().rename('degree')
degree_lattice = degree_lattice.reset_index().rename(columns={'index': 'uid'})

#check duplicates if necessary: lattice_nodes_df[lattice_nodes_df['uid'].duplicated()]
#ax = utils.plot_graph(lattice_nodes_df, lattice_edge_list, ax=None)
#plt.show()

# -------------------------------------------------------------------
# Build central cluster network
# -------------------------------------------------------------------

#generate the random points
xn = np.round(np.random.normal(loc=1000, scale=290, size=n - q), 0)
yn = np.round(np.random.normal(loc=1000, scale=290, size=n - q), 0)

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
#central_cluster_edges = central_cluster_edges.sample(m, weights=central_cluster_edges['len'])

# remove zero degree nodes
edge_stubs = pd.concat([central_cluster_edges.i, central_cluster_edges.j])
degree_central_cluster = edge_stubs.astype(int).value_counts().rename('degree')
degree_central_cluster = degree_central_cluster.reset_index().rename(columns={'index': 'uid'})
nodes_with_empty_degree = central_cluster_nodes_df[~central_cluster_nodes_df.uid.isin(degree_central_cluster.uid)].uid
new_rows = {'uid':nodes_with_empty_degree,'degree':np.zeros(len(nodes_with_empty_degree)).tolist()}
degree_central_cluster = pd.concat([degree_central_cluster,pd.DataFrame(new_rows)],ignore_index=True)

#remove nodes with too much degree
bad_nodes = degree_central_cluster[degree_central_cluster.degree > max_degree].uid.astype(int).to_list()
central_cluster_edges = central_cluster_edges.loc[~(central_cluster_edges.i.isin(bad_nodes)) & ~(central_cluster_edges.j.isin(bad_nodes))]
central_cluster_edges = central_cluster_edges.assign(speed=road_speed_central_cluster)  # m/s
central_cluster_edges = central_cluster_edges.reset_index(drop=True)

#check duplicates if necessary: degree_central_cluster[degree_central_cluster['uid'].duplicated()]

# -------------------------------------------------------------------
# Joint the underlying lattice
# -------------------------------------------------------------------
#this will be the final netowork
join_network_edges = central_cluster_edges.copy(deep=True)
join_network_nodes = central_cluster_nodes_df.copy(deep=True)

max_node_id = max(central_cluster_nodes_df.uid)
#combine info from both networks
lattice_nodes_df.uid = lattice_nodes_df.uid + (max_node_id+1)
lattice_edge_list.i = lattice_edge_list.i + (max_node_id+1)
lattice_edge_list.j = lattice_edge_list.j + (max_node_id+1)
degree_lattice_corrected = degree_lattice.copy(deep=True)
degree_lattice_corrected.uid = degree_lattice_corrected.uid + (max_node_id+1)

lattice_point_set = np.column_stack((lattice_nodes_df.x, lattice_nodes_df.y)) 

#set a metric tree for queries, this facilitates the operation without loops
nodes_locations = np.column_stack((central_cluster_nodes_df.x, central_cluster_nodes_df.y)) 
tree = KDTree(nodes_locations)
distances, indices = tree.query(lattice_point_set)

#add the corresponding edges to the edge list and nodes to the nodes list
for qi, (d, idx) in enumerate(zip(distances, indices)):
    # query point
    lattice_x, lattice_y = lattice_nodes_df.iloc[qi].x, lattice_nodes_df.iloc[qi].y
    lattice_uid = lattice_nodes_df.iloc[qi].uid.astype(int)
    # matched point from your dataset
    px_i, py_i = central_cluster_nodes_df.iloc[idx].x, central_cluster_nodes_df.iloc[idx].y
    central_cluster_uid = central_cluster_nodes_df.iloc[idx].uid.astype(int)

    new_degree_central_cluster = (degree_central_cluster[degree_central_cluster.uid == central_cluster_uid].degree + 1).tolist()[0]
    new_degree_lattice = (degree_lattice_corrected[degree_lattice_corrected.uid == lattice_uid].degree + 1).tolist()[0]

    if bool(d>=min_dist_edge) & bool(d<=max_dist_edge) & (new_degree_central_cluster<=max_degree) & (new_degree_lattice <=max_degree):
        new_edge = {'i': lattice_uid, 'j': central_cluster_uid, 'len': d, 'speed': road_speed_central_cluster}
        join_network_edges = pd.concat([join_network_edges,pd.DataFrame([new_edge])],ignore_index=True)
        
join_network_nodes = pd.concat([join_network_nodes,lattice_nodes_df],ignore_index=True)
join_network_edges = pd.concat([join_network_edges,lattice_edge_list],ignore_index=True)

#check duplicates: join_network_nodes[join_network_nodes['uid'].duplicated()]
#check duplicates: lattice_nodes_df[lattice_nodes_df['uid'].duplicated()]

#a = pd.concat([join_network_nodes,lattice_nodes_df],ignore_index=True)
#a[a['uid'].duplicated()]

# -------------------------------------------------------------------
# Put that into a graph with attributes to compute the giant conn. component
# -------------------------------------------------------------------
# Ensure node IDs match edge endpoints

join_network_nodes_df = join_network_nodes.copy(deep=True)
join_network_nodes_df['index'] = join_network_nodes_df['uid']
join_network_nodes_df.set_index('index')

# Build graph
transport_network = nx.from_pandas_edgelist(
    join_network_edges,
    source='i',
    target='j',
    edge_attr=True,
    create_using=nx.Graph()
)

# Add node attributes (x, y, etc.)
nx.set_node_attributes(transport_network, join_network_nodes_df.to_dict(orient='index'))

G_giant = transport_network.subgraph(max(nx.connected_components(transport_network), key=len)).copy()

# -------------------------------------------------------------------
# Export data to csv's
# -------------------------------------------------------------------
edges_df = nx.to_pandas_edgelist(G_giant)
edges_df = edges_df.rename(columns={'source': 'i'})
edges_df = edges_df.rename(columns={'target': 'j'})

nodes_df = pd.DataFrame.from_dict(dict(G_giant.nodes(data=True)), orient='index')
nodes_df.reset_index(inplace=True)
nodes_df.drop(columns=['level_0','index'], inplace=True)

nodes_df.to_csv(f'./synthetic_data/Lattice_network_nodes_seed{seed}.csv',index=False)
edges_df.to_csv(f'./synthetic_data/Lattice_network_edges_seed{seed}.csv',index=False)

# -------------------------------------------------------------------
# Plot graph
# -------------------------------------------------------------------
pos = {n: (G_giant.nodes[n]['x'], G_giant.nodes[n]['y']) for n in G_giant.nodes()}

#edge_values = [d['speed'] for _, _, d in G_giant.edges(data=True)]
#color_map = {road_speed_central_cluster: '#77aca2', road_speed_lattice: '#031926'}
#edge_colors = [color_map[val] for val in edge_values]

for u, v, data in G_giant.edges(data=True):
    if data.get('speed', 0):                     # avoid division by zero
        data['time'] = data['len'] / data['speed']
    else:
        data['time'] = None
# Extract time values
edge_times = [d['time'] for _, _, d in G_giant.edges(data=True)]

# Normalize the range (needed for color mapping)
vmin, vmax = min(edge_times), max(edge_times)
norm = plt.Normalize(vmin=vmin, vmax=vmax)
cmap = plt.cm.viridis_r   # or 'viridis', 'inferno', 'cividis', etc.
# Map time → color
edge_colors = [cmap(norm(t)) for t in edge_times]

fig, ax = plt.subplots(figsize=(8, 6))

nx.draw(G_giant, pos, with_labels=False,
        node_size=10,
        node_color='#AAAAAA',
        edgecolors='#000000',     # border color
        linewidths=0.8,         # border thickness
        edge_color=edge_colors,
        width=1.5)

# Create ScalarMappable for colorbar
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# Add colorbar linked to the same axes
cbar = fig.colorbar(sm, ax=ax)
cbar.set_label('Travel Time', fontsize=12)
plt.axis('on')
plt.tight_layout()
#plt.show()
plt.savefig('./synthetic_results_figs/Synthetic_lattice.png', dpi=300, bbox_inches='tight', facecolor='white')

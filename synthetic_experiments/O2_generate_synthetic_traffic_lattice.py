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

# -------------------------------------------------------------------
# input params
# -------------------------------------------------------------------
seed=utils.get_seed()

# -------------------------------------------------------------------
# Parameters
# -------------------------------------------------------------------
np.random.seed(seed)

# -------------------------------------------------------------------
# load network data from files
# -------------------------------------------------------------------
network_nodes = pd.read_csv(f'./synthetic_data/Lattice_network_nodes_seed{seed}.csv')
network_nodes = network_nodes.set_index("uid")
network_edges = pd.read_csv(f'./synthetic_data/Lattice_network_edges_seed{seed}.csv')

#Construct networkx network
transport_network = nx.from_pandas_edgelist(network_edges, source='i', target='j', edge_attr=True,create_using=nx.Graph())
nx.set_node_attributes(transport_network, network_nodes.to_dict(orient='index'))
nx.set_node_attributes(transport_network, 0, 'population')
nx.set_node_attributes(transport_network, 0, 'poi')
nx.set_node_attributes(transport_network, False, "phantom")

# -------------------------------------------------------------------
# add time to all edges
# -------------------------------------------------------------------
for u, v, data in transport_network.edges(data=True):    
    data['time'] = data['len'] / data['speed']

#reduce to largest connected component
components = nx.connected_components(transport_network)
largest_cc_nodes = max(components, key=len)
transport_network = transport_network.subgraph(largest_cc_nodes).copy()
#n_synth = S.number_of_nodes()
#m_synth = S.number_of_edges()
#synth_net = nx.to_pandas_edgelist(S, source='i', target='j')
#synth_nodelist = list(S.nodes)

# #create nodes dataframe
# nodes = pd.DataFrame(points, columns=['x','y'])
# nodes = nodes.loc[synth_nodelist]
# nodes['uid']=[x+1 for x in range(len(synth_nodelist))]
# nodelist = pd.concat([synth_net.i, synth_net.j])
# degree = nodelist.astype(int).value_counts().rename('degree')
# nodes=nodes.merge(degree,left_index=True,right_index=True)
# nbw=pd.Series(nx.betweenness_centrality(S,normalized=False, endpoints=True, weight='time'),name='nbw')
# nodes=nodes.merge(nbw,left_index=True,right_index=True)

# -------------------------------------------------------------------
# Generate phantom nodes
# -------------------------------------------------------------------
ph_nodes_list=[]
to_edge_list=[]
curr_node_id = max(transport_network.nodes()) + 1
list_of_edges = list(transport_network.edges())
for e in list_of_edges:
    #print(f'edge {e[0]},{e[1]}')
    x_new = (transport_network.nodes[e[0]]['x'] + transport_network.nodes[e[1]]['x'])/2
    y_new = (transport_network.nodes[e[0]]['y'] + transport_network.nodes[e[1]]['y'])/2

    #add the new node with the data
    ph_node={'x':x_new,'y':y_new,'population':0,'phantom':True,'poi':0}
    transport_network.add_node(curr_node_id, **ph_node)

    #add an edge to each side
    new_lenght = transport_network.get_edge_data(e[0],e[1])['len']/2
    new_speed = transport_network.get_edge_data(e[0],e[1])['speed']
    new_time = transport_network.get_edge_data(e[0],e[1])['time']
    transport_network.add_edge(e[0], curr_node_id, len=new_lenght, speed=new_speed,time=new_time)
    transport_network.add_edge(curr_node_id, e[1], len=new_lenght, speed=new_speed,time=new_time)

    curr_node_id +=1

#remove edges where we have put a phantom node in the middle
transport_network.remove_edges_from(list_of_edges)

phantoms = [n for n, attrs in transport_network.nodes(data=True) if attrs.get("phantom") is True]
#print(phantoms)

# -------------------------------------------------------------------
# Add population and pois 
# -------------------------------------------------------------------
for node, data in transport_network.nodes(data=True):
    if (data['phantom']==False):
        population_value = np.random.randint(0, 100)
        if(population_value>0):
            transport_network.nodes[node]['population'] = population_value
        
        poi_value = np.random.randint(0, 20)
        if(poi_value>0):
            transport_network.nodes[node]['poi'] = poi_value

transport_network_relabelled = utils.relabel_graph_sequential(transport_network)
utils.save_nodes(transport_network_relabelled, f'./synthetic_data/Lattice_network_withPhantom_nodes_seed{seed}.csv')
utils.save_edges(transport_network_relabelled, f'./synthetic_data/Lattice_network_withPhantom_edges_seed{seed}.csv')

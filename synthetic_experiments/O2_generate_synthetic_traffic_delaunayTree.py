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
network_nodes = pd.read_csv(f'./synthetic_data/DelaunayTree_network_nodes_seed{seed}.csv')
network_nodes = network_nodes.set_index("uid")
network_edges = pd.read_csv(f'./synthetic_data/DelaunayTree_network_edges_seed{seed}.csv')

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

# -------------------------------------------------------------------
# add graph center attribute
# -------------------------------------------------------------------
xs = np.array([d['x'] for _, d in transport_network.nodes(data=True)])
ys = np.array([d['y'] for _, d in transport_network.nodes(data=True)])
center_x, center_y = xs.mean(), ys.mean()
for n, d in transport_network.nodes(data=True):
    dx = d['x'] - center_x
    dy = d['y'] - center_y
    transport_network.nodes[n]['dist_center'] = np.sqrt(dx**2 + dy**2)

#reduce to largest connected component
components = nx.connected_components(transport_network)
largest_cc_nodes = max(components, key=len)
transport_network = transport_network.subgraph(largest_cc_nodes).copy()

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

    dx = x_new - center_x
    dy = y_new - center_y
    dist_center = np.sqrt(dx**2 + dy**2)

    #add the new node with the data
    ph_node={'node':curr_node_id,'x':x_new,'y':y_new,'population':0,'phantom':True,'poi':0,'dist_center':dist_center}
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
#phantoms = [n for n, attrs in transport_network.nodes(data=True) if attrs.get("phantom") is True]
#print(phantoms)

# -------------------------------------------------------------------
# Add population and pois 
# -------------------------------------------------------------------
max_dist = max(d[1]['dist_center'] for d in transport_network.nodes(data=True))
poi_decay = -3
for node, data in transport_network.nodes(data=True):
    if (data['phantom']==False):
       # Normalize distance (0 at center → 1 at periphery)
        r = data['dist_center'] / max_dist if max_dist > 0 else 0

        # ---- POPULATION: higher at periphery ----
        # e.g. linearly or exponentially increasing with distance
        pop_mean = 50 + 50 * r             # linear model (center=50, edge=100)
        population_value = int(np.random.normal(pop_mean, 10))  # add some noise
        population_value = max(population_value, 0)              # no negatives
        transport_network.nodes[node]['population'] = population_value

        # ---- POI: denser near center ----
        # e.g. exponential decay with distance
        poi_lambda = 20 * np.exp(poi_decay * r)   # ~20 near center, ~1 at periphery
        poi_value = np.random.poisson(poi_lambda)
        transport_network.nodes[node]['poi'] = poi_value

transport_network_relabelled = utils.relabel_graph_sequential(transport_network)
for n in transport_network_relabelled.nodes:
    transport_network_relabelled.nodes[n].pop('dist_center', None)
    transport_network_relabelled.nodes[n].pop('node', None)

utils.save_nodes(transport_network_relabelled, f'./synthetic_data/DelaunayTree_network_withPhantom_nodes_seed{seed}.csv')
utils.save_edges(transport_network_relabelled, f'./synthetic_data/DelaunayTree_network_withPhantom_edges_seed{seed}.csv')

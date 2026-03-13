
function O3_Gravity_model_delaunayTree(rand_seed)
    % -------------------------------------------------------------------
    % Parameters
    % -------------------------------------------------------------------
    if ~exist('rand_seed', 'var')
        error('MissingVariable:rand_seed', ...
            'The variable "rand_seed" is not defined. Please define it before running this script.');
    else
        fprintf('Rand_seed is defined: %d\n', rand_seed);
    end


    % -------------------------------------------------------------------
    % Parameters
    % -------------------------------------------------------------------
    addpath('./matlab_aux_functions');
    addpath('./matlab_aux_functions_optimization');
    
    num_nodes_with_population = 68;
    num_nodes_with_pois = 68;
    ntrips = 10000;
    sigma_gv = 1800; %scaling paramter of the gravity model
    rng(rand_seed, 'twister');
    max_distance_pedestrian=200;
    
    % -------------------------------------------------------------------
    % Generate ground truth demand 
    % -------------------------------------------------------------------
    nodes = readtable(strcat('./synthetic_data/DelaunayTree_network_withPhantom_nodes_seed',int2str(rand_seed),'.csv'));
    edges = readtable(strcat('./synthetic_data/DelaunayTree_network_withPhantom_edges_seed',int2str(rand_seed),'.csv'));
    phantom_nodes = find(nodes.phantom == 1);
    numNodes = max(nodes.node);
    
    popzeros=nodes.population;
    popzeros(randsample(phantom_nodes, length(phantom_nodes) - num_nodes_with_population)) = 0; %put some population nodes to zero
    
    poizeros=nodes.poi;
    poizeros(randsample(phantom_nodes, length(phantom_nodes) - num_nodes_with_pois)) = 0; 
    
    % -------------------------------------------------------------------
    % Compute distances for the gravity model
    % -------------------------------------------------------------------
    A = sparse(edges.u,edges.v,edges.time,numNodes,numNodes);
    A=A+A'; %matlab does not consider undirected graphs!
    G=digraph(A);
    d = distances(G);
    
    % -------------------------------------------------------------------
    % Compute the gravity model: W.*W'.*exp(-d.^2./(2*sigma^2));
    % -------------------------------------------------------------------
    od_gravity = double(popzeros.*poizeros').*exp(-d.^2./(2*sigma_gv^2));%popzeros %poizeros
    od_gravity = od_gravity+od_gravity'; %go and go back
    od_gravity(1:1+size(od_gravity,1):end) = 0; %set the diagonal to zero
    od_gravity(d>max_distance_pedestrian) = 0;
    sumtrips = sum(od_gravity(:));
    od_gravity = (od_gravity/sumtrips)*ntrips; %set the total amount of trips
    
    % -------------------------------------------------------------------
    % save OD to file
    % -------------------------------------------------------------------
    save(strcat('./synthetic_data/Ground_truth_OD_DelaunayTree_seed',int2str(rand_seed),'.mat'),'od_gravity','-v7.3')
    
    % -----------------------------------------------------------------------------
    % Generate noisy version of the prior: multiplicative noise: gtb & gtc & gtd
    % -----------------------------------------------------------------------------
    %V ORIGINAL
    % average_odpair = mean(od_gravity(od_gravity>0));
    % noisy_prior = od_gravity;
    % nnz_positions = find(od_gravity(:)>0);
    % noise = (0.3*average_odpair)*randn(length(nnz_positions),1);
    % noisy_prior(nnz_positions) = noisy_prior(nnz_positions) + noise;
    % rmse_od = rmse(od_gravity(noisy_prior>0), noisy_prior(noisy_prior>0),'all')/mean(noisy_prior(noisy_prior>0));
    % fprintf('error between gravity od and prior is %f\n',rmse_od)
    
    % %V ORIGINAL
    % param = 10;
    % sigma = param * mean(od_gravity(:));
    % noise = sigma * randn(size(od_gravity));
    % noisy_prior = od_gravity + noise;
    % % clip negative flows to 0
    % noisy_prior = max(noisy_prior, 0);
    % 
    % rmse_od = rmse(od_gravity(noisy_prior>0), noisy_prior(noisy_prior>0),'all')/mean(noisy_prior(noisy_prior>0));
    % fprintf('error between gravity od and prior is %f\n',rmse_od)
    %save(strcat('./synthetic_data/OD_noise_prior_synth_net_seed',int2str(rand_seed),'.mat'),'noisy_prior','-v7.3')
    
    % -------------------------------------------------------------------
    % Compute the expected flow for each edge
    % -------------------------------------------------------------------
    [nodeBW,edgeBW]=get_ebw_make_od_full(A,numNodes,1,full(od_gravity));
    ground_truth_flow_table = table(nodes.node, nodeBW,'VariableNames', {'node_uid','betweenness'});
    writetable(ground_truth_flow_table, strcat('./synthetic_data/Ground_truth_Flow_DelaunayTree_seed',int2str(rand_seed),'.csv')); % tab-delimited
    %[u,v,betweeness]=find(edgeBW);
    %writematrix([u,v,betweeness], ...
    %            strcat('./synthetic_data/ground_truth_bw_synth_net_seed',int2str(rand_seed),'.csv'), ...
    %            'WriteMode','append');  % append data

end
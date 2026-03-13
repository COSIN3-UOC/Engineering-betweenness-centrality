% -------------------------------------------------------------------
% Parameters
% -------------------------------------------------------------------
% General code for experiments
addpath('../matlab_aux_functions');
fraction_zero_entries_noise_values = 0;
num_rep = 50; %number of repetitions for each experiment
max_distance_pedestrian=200;
rand_seed = 20;
rng(rand_seed, 'twister');
noise_type = 'additivegaussian';
num_sensor_xvalidation = 100;

% -------------------------------------------------------------------
% Generate parameter combinaitons
% -------------------------------------------------------------------
% Define possible parameter values
noise_prior_values_list = [0.20408, 2.0408];               % numeric values
sampleSensors_list = {'BWPref', 'random'};                 % cell array of strings
num_sensors_experiment_values_list = [10, 100];            % numeric values

% Generate all combinations using ndgrid
[a, b, c] = ndgrid(noise_prior_values_list, 1:numel(sampleSensors_list), num_sensors_experiment_values_list);

% Convert grid indices into a structured list
combinations = [];
for i = 1:numel(a)
    combinations(end+1).noise_prior = a(i);
    combinations(end).sampleSensor = sampleSensors_list{b(i)};
    combinations(end).num_sensors = c(i);
end

% Display results
combinations = struct2table(combinations);

for i = 1:height(combinations)

    noise_prior_values = combinations.noise_prior(i);
    sampleSensors = combinations.sampleSensor{i};
    num_sensors_experiment_values = combinations.num_sensors(i);

    % -------------------------------------------------------------------
    % Read data
    % -------------------------------------------------------------------
    nodes_file = strcat('./synthetic_data/DelaunayTree_network_withPhantom_nodes_seed',int2str(rand_seed),'.csv');
    edges_file = strcat('./synthetic_data/DelaunayTree_network_withPhantom_edges_seed',int2str(rand_seed),'.csv');
    
    ground_truth_file = strcat('./synthetic_data/Ground_truth_OD_DelaunayTree_seed',int2str(rand_seed),'.mat');
    ground_truth_flow_table = readtable(strcat('./synthetic_data/Ground_truth_Flow_DelaunayTree_seed',int2str(rand_seed),'.csv'));
    
    
    [A,nodes,numNodes] = load_data(nodes_file,edges_file);
    phantom_nodes = nodes.node(nodes.phantom == 1); %those are the ones that are considered sensors, 
                                                    %from those we will
                                                    %estimate the OD and flow
                                                    %and do the cross
                                                    %validation
    non_phantom_nodes = nodes.node(nodes.phantom == 0);
    
    nodes = outerjoin(nodes,ground_truth_flow_table,'LeftKeys','node','RightKeys','node_uid');
    nodes.node_uid = []; 
    
    
    % -------------------------------------------------------------------
    % Vars to store the results
    % -------------------------------------------------------------------
    varNames = {'num_sensors','noise_type','noise_param','frac_zero_entries','RMSE_OD_FULL','MAPE_OD_FULL','R2_OD_FULL','RMSE_OD','MAPE_OD','R2_OD','MAPE_PRIOR','RMSE_PRIOR','R2_PRIOR'...
                                                         'RMSE_NBW','MAPE_NBW','R2_NBW','GEH_LE_5_NBW',...
                                                         'fill_ratio'};
    varTypes ={'double','string','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double'};          
    
    XV = table('Size',[num_rep*length(num_sensors_experiment_values)*length(noise_prior_values)*length(fraction_zero_entries_noise_values),18],'VariableTypes',varTypes,'VariableNames',varNames);
    
    % -------------------------------------------------------------------
    % run the experiments
    % -------------------------------------------------------------------        
    nx=1;
    fraction_zero_entries_noise = fraction_zero_entries_noise_values(1);
    
    od_orig=load(ground_truth_file);
    od_orig = od_orig.od_gravity;
    
    xval_sensors = phantom_nodes(randperm(length(phantom_nodes),num_sensor_xvalidation));
    num_sensors = num_sensors_experiment_values(1);
    
    curr_noise = noise_prior_values;
    
    % -------------------------------------------------------------------
    % File to load noisy prior
    % -------------------------------------------------------------------    
    od_prior_file = strcat('./synthetic_data/OD_prior_DelaunayTree_noise_',noise_type,'_param_',num2str(curr_noise),'_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'.mat');        
    
    % -------------------------------------------------------------------
    % Construct the experiment
    % -------------------------------------------------------------------        
    [sensorIndex,sensorCounts,od_prior,ground_truth] = build_scenario(A,nodes,xval_sensors,num_sensors,max_distance_pedestrian,ground_truth_file,od_prior_file,sampleSensors);             
    %[nodeBW,edgeBW]=get_ebw_make_od_full(A,numNodes,1,ground_truth); %use this if needs to check all data is correct           
    
    %Aeq_nnz: will contain all od pairs (our variables) that contribute
    %         to the sensors we are considering at this moment
    %Aeq_dim: will contain how each od pair path contributes to the
    %         sensor we are considering
    %t_dim:   filtered od prior considering only the variables (od
    %         pairs) that contribute to sensors
    [Aeq_nnz, Aeq_dim, t_dim] = compute_aeq_dim(A,numNodes,sensorIndex,max_distance_pedestrian,od_prior); 
    [Aeq_year_nnz,t_year_nnz,Aeq_nzt,t_nzt,beq] = filter_aeq(Aeq_dim, t_dim, sensorCounts);
    [S,Aeq_cc,t_cc,spcc,bcc]=compute_cc(Aeq_nzt, t_nzt);
    
    % -------------------------------------------------------------------
    % Run optimization and reshape results
    % -------------------------------------------------------------------                
    X=run_optim(S,Aeq_cc,t_cc,bcc,beq);
    [T,Tfill] = reshape_results(X, S, numNodes, t_year_nnz, Aeq_year_nnz, Aeq_nnz, od_prior, spcc);
    Test=T+Tfill;
    %scatter(T(Aeq_nnz),ground_truth(Aeq_nnz)); %matrix positions
    %that could be filled, some shortes path pass by a sensor
    
    % -------------------------------------------------------------------
    % Check we have agreemen between the sensor we consider to estimate
    % flows and the optimization results. These are equality
    % restrictions so they must completelly agree
    % -------------------------------------------------------------------                        
    %check=Aeq_dim*T(Aeq_nnz)';
    %disp(['Does the computed OD matrix match with sensor counts? ' num2str(all(abs(check(nodeCounts>0)-nodeCounts(nodeCounts>0))<1e-10))])
    
    % -------------------------------------------------------------------
    % Compute "accuracy" results
    % -------------------------------------------------------------------                
    estimation = Test(non_phantom_nodes,non_phantom_nodes);
    estimation_nofill = T(non_phantom_nodes,non_phantom_nodes);
    original = ground_truth(non_phantom_nodes,non_phantom_nodes);
    % values = abs((estimation(:) - original(:)) ./ original(:));
    % mape_od_full = mean(values(~isnan(values)));           
    % %rmse_od=rmse(T(non_phantom_nodes,non_phantom_nodes),ground_truth(non_phantom_nodes,non_phantom_nodes),'all')/mean(ground_truth(ground_truth>0));        
    % rmse_val = sqrt(mean((estimation(:) - original(:)).^2));
    % rmse_od_full = rmse_val / mean(original(original>0));
    % R = corrcoef(estimation, original);
    % R2_od_full = R(1,2)^2;
    [mape_od_full, rmse_od_full, R2_od_full] = evaluate_od(estimation(:), original(:));                        
    [mape_od, rmse_od, R2_od] = evaluate_od(T(Aeq_nnz), ground_truth(Aeq_nnz));
    
    [nodeBW,edgeBW]=get_ebw_make_od_full(A, numNodes, 1, full(Test));
    nodeBW = nodeBW + sum(T,1)' + sum(T,2);
    
    flows_estimado = nodeBW(xval_sensors);
    flows_real = nodes.betweenness(xval_sensors);
    %rmse_nbw = rmse(flows_estimado,flows_real,'all')/mean(flows_real);    
    statistics_flows = evaluar_flows(flows_real, flows_estimado);
    
    % -------------------------------------------------------------------
    % Compute "accuracy" results
    % -------------------------------------------------------------------              
    results_filename_OD = strcat('./synthetic_results/correlation_OD_DelaunayTree_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'_num_sensors',num2str(num_sensors_experiment_values),'errorParam',num2str(noise_prior_values),'.csv');
    estimatedOD = T(Aeq_nnz);
    realOD = ground_truth(Aeq_nnz);
    tbl = table(estimatedOD(:), realOD(:), 'VariableNames', {'Estimated_OD', 'GroundTruth_OD'});
    writetable(tbl, results_filename_OD);
    
    results_filename_Flows = strcat('./synthetic_results/correlation_Flows_DelaunayTree_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'_num_sensors',num2str(num_sensors_experiment_values),'errorParam',num2str(noise_prior_values),'.csv');
    tbl = table(flows_estimado, flows_real, 'VariableNames', {'Estimated_Flows', 'GroundTruth_Flows'});
    writetable(tbl, results_filename_Flows);

end
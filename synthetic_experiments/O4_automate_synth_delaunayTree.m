%tmux new -d -s delaunayTreeRandom "matlab -nodisplay -nosplash -r \"pythonPath='python3'; createSyntheticData=true; rand_seed=20; sampleSensors='random'; parpool(24); O4_automate_synth_delaunayTree; exit\" > delaunayTree_run_random.log 2>&1"
%tmux new -d -s delaunayTreeBWPref "matlab -nodisplay -nosplash -r \"pythonPath='python3'; rand_seed=20; sampleSensors='BWPref'; parpool(24); O4_automate_synth_delaunayTree; exit\" > delaunayTree_run_BWPref.log 2>&1"

addpath('../matlab_aux_functions');
addpath('../matlab_aux_functions_optimization');

if ~exist('pythonPath', 'var')
    pythonPath = '/opt/anaconda3/bin/python3';
    fprintf('* default python path is defined: %s\n', pythonPath);
else
    fprintf('* python path is defined as: %s\n', pythonPath);
end

if ~exist('rand_seed', 'var')
    rand_seed = 20;
    fprintf('* default rand_seed is defined: %d\n', rand_seed);
else
    fprintf('* rand_seed is defined as: %i\n', rand_seed);
end

%sampleSensors = 'BWPref';
%sampleSensors = 'random';
if ~exist('sampleSensors', 'var')
    sampleSensors = 'random';
    fprintf('* default sampling of sensors is defined: %s\n', sampleSensors);
else
    fprintf('* sampling of sensors is defined as: %s\n', sampleSensors);    
end

% -------------------------------------------------------------------
% Generate the networks and data for simulations
% -------------------------------------------------------------------
if exist('createSyntheticData', 'var')
    if(createSyntheticData == true)
        fprintf('* Creating synthetic dataset\n');    

        %Generate the lattice with a seed
        cmd = sprintf('%s O1_generate_delaunayTree.py --seed %d', pythonPath, rand_seed);
        system(cmd);
        
        %add phantom nodes
        cmd = sprintf('%s O2_generate_synthetic_traffic_delaunayTree.py --seed %d', pythonPath, rand_seed);
        system(cmd);
        
        %generate gravity data
        O3_Gravity_model_delaunayTree(rand_seed)
    else
        fprintf('* Using default synthetic dataset\n');        
    end
else
    fprintf('* Using default synthetic dataset\n');
end

% -------------------------------------------------------------------
% Parameters
% -------------------------------------------------------------------
noise_prior_values = linspace(0,5,50);
fraction_zero_entries_noise_values = 0;
num_rep = 50; %number of repetitions for each experiment
max_distance_pedestrian=200;
num_cross_validation_sensors = 30;
rng(rand_seed, 'twister');
noise_type = 'additivegaussian';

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

%obtain the number of experiments that we can do with the available sensors
num_sensor_experiments = 30;
%num_sensors_experiment_values = round(linspace(1,length(phantom_nodes)-num_cross_validation_sensors,num_sensor_experiments));
%instead select exponantial increments to generate exponential scale
M = length(phantom_nodes) - num_cross_validation_sensors;
N = num_sensor_experiments-1;
% Step 1. Generate log-growing increments
d = logspace(0, 1.5, N);   % geometric increase (can adjust exponents)
% Step 2. Normalize so total increase = M - 1
d = d / sum(d) * (M - 1);
% Step 3. Cumulative sum to get sensor counts
num_sensors_experiment_values = round(1 + cumsum(d));
% Step 4. Ensure unique (in rare cases rounding may duplicate)
num_sensors_experiment_values = unique(num_sensors_experiment_values, 'stable');
num_sensors_experiment_values = [1 unique(num_sensors_experiment_values, 'stable')];

         
% -------------------------------------------------------------------
% Vars to store the results
% -------------------------------------------------------------------
varNames = {'num_sensors','noise_type','noise_param','frac_zero_entries','RMSE_OD_FULL','MAPE_OD_FULL','R2_OD_FULL','RMSE_OD','MAPE_OD','R2_OD','MAPE_PRIOR','RMSE_PRIOR','R2_PRIOR'...
                                                     'RMSE_NBW','MAPE_NBW','R2_NBW','GEH_LE_5_NBW',...
                                                     'fill_ratio'};
varTypes ={'double','string','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double'};          

% -------------------------------------------------------------------
% run the experiments
% -------------------------------------------------------------------        
nx=1;
fraction_zero_entries_noise = fraction_zero_entries_noise_values(1);

od_orig=load(ground_truth_file);
od_orig = od_orig.od_gravity;
%noise_in_prior = 1;
parfor noise_in_prior = 1:length(noise_prior_values)

    nx=1;    
    XV = table('Size',[num_rep*length(num_sensors_experiment_values)*length(fraction_zero_entries_noise_values),18],'VariableTypes',varTypes,'VariableNames',varNames);

    for nr = 1:num_rep
        %choose the sensors that will be used in evaluating the estimation
        xval_sensors = phantom_nodes(randperm(length(phantom_nodes),30));
    
        for num_sensors_index = 1:length(num_sensors_experiment_values)        
            num_sensors = num_sensors_experiment_values(num_sensors_index);
    
            curr_noise = noise_prior_values(noise_in_prior);
    
            noisy_prior = generate_noisy_prior(od_orig, non_phantom_nodes, fraction_zero_entries_noise, noise_type, curr_noise);
            noisy_prior_red = noisy_prior(non_phantom_nodes,non_phantom_nodes);            
            od_prior_file = strcat('./synthetic_data/OD_prior_DelaunayTree_noise_',noise_type,'_param_',num2str(curr_noise),'_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'.mat');        
            saveVarParallel(od_prior_file, noisy_prior) %save(od_prior_file,'noisy_prior','-v7.3')
            S = assess_od_noise(od_orig, noisy_prior, non_phantom_nodes);
            fprintf('***********Run experiment %i with %i sensors, noise %f\n',nr,num_sensors,curr_noise);
    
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
            [mape_prior, rmse_prior, R2_prior] = evaluate_od(noisy_prior_red(:),original(:));
            

            [nodeBW,edgeBW]=get_ebw_make_od_full(A, numNodes, 1, full(Test));
            nodeBW = nodeBW + sum(T,1)' + sum(T,2);
            
            flows_estimado = nodeBW(xval_sensors);
            flows_real = nodes.betweenness(xval_sensors);
            %rmse_nbw = rmse(flows_estimado,flows_real,'all')/mean(flows_real);    
            statistics_flows = evaluar_flows(flows_real, flows_estimado);

            % -------------------------------------------------------------------
            % store results to plot
            % -------------------------------------------------------------------                        
            XV.num_sensors(nx)=num_sensors;
            XV.frac_zero_entries(nx) = fraction_zero_entries_noise;
            XV.noise_type(nx)=noise_type;
            XV.noise_param(nx)=curr_noise;

            XV.MAPE_PRIOR(nx)=mape_prior;            
            XV.RMSE_PRIOR(nx)=rmse_prior;
            XV.R2_PRIOR(nx)=R2_prior;


            XV.RMSE_OD_FULL(nx)=rmse_od_full;
            XV.MAPE_OD_FULL(nx)=mape_od_full;
            XV.R2_OD_FULL(nx)=R2_od_full;
            XV.RMSE_OD(nx)=rmse_od;
            XV.MAPE_OD(nx)=mape_od;
            XV.R2_OD(nx)=R2_od;

            XV.RMSE_NBW(nx)=statistics_flows.nRMSE;
            XV.MAPE_NBW(nx)=statistics_flows.MAPE;
            XV.R2_NBW(nx)=statistics_flows.R2;
            XV.GEH_LE_5_NBW(nx)=statistics_flows.GEH_ok;            
            XV.fill_ratio(nx)=nnz(T)/nnz(ground_truth);
            nx=nx+1;
        end
        % end
    end
    writetable(XV,strcat('./synthetic_results/results_delaunayTree_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'_noiseIndex',int2str(noise_in_prior),'.csv'));    
end

%%
sampleSensors = 'random';
rand_seed=20;
%sampleSensors = 'BWPref';
XV_total = [];
for noise_in_prior = 1:length(noise_prior_values)
    filename = strcat('./synthetic_results/results_delaunayTree_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'_noiseIndex',int2str(noise_in_prior),'.csv');
    fprintf('Reading file %s\n',filename)
    XV_aux = readtable(filename);
    if(isempty(XV_total))
        XV_total = XV_aux;
    else
        XV_total = [XV_total; XV_aux];
    end
end
finalfilename = strcat('./synthetic_results/results_delaunayTree_fracZeroEntries',num2str(fraction_zero_entries_noise),'_seed',int2str(rand_seed),'_sampleSensors_',sampleSensors,'_global.csv');
writetable(XV_total,finalfilename);    

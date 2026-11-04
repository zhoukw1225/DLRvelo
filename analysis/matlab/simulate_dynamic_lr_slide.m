function result = simulate_dynamic_lr_slide(coords, ages, cfg, save_path)
%SIMULATE_DYNAMIC_LR_SLIDE Generate one deterministic dynamic LR slide.

coords = double(coords);
ages = double(ages(:));
num_cells = size(coords, 1);
if size(coords, 2) ~= 2 || numel(ages) ~= num_cells
    error('Coordinates must be N-by-2 and ages must contain N values.');
end
if any(~isfinite(coords), 'all') || any(~isfinite(ages)) || ...
        any(ages < 0) || any(ages > 1)
    error('Coordinates and ages must be finite; ages must lie in [0, 1].');
end
if size(unique(coords, 'rows'), 1) ~= num_cells
    error('Cell coordinates must be unique before dynamic simulation.');
end

if ~exist(save_path, 'dir')
    mkdir(save_path);
end

params = sample_dynamic_lr_parameters(cfg);
ligand_expression = repmat(params.ligand_level, num_cells, 1);
receptor_expression = [ages + 0.1 .* rand(num_cells, 1), ...
    1 - ages + 0.1 .* rand(num_cells, 1)];
q_expression = 0.5 + 0.1 .* rand(num_cells, cfg.num_tfs);

coord_norm2 = sum(coords .^ 2, 2);
distance_squared = max(0, coord_norm2 + coord_norm2' - 2 .* (coords * coords'));
distance = sqrt(distance_squared);
distance(1:num_cells + 1:end) = Inf;
minimum_distance = min(distance(:));
if isempty(cfg.r0)
    r0 = minimum_distance ./ 2;
else
    r0 = cfg.r0;
end
if ~isfinite(r0) || r0 <= 0 || r0 > minimum_distance ./ 2 .* (1 + 1e-12)
    error(['r0 is the cell radius in grid units and must be positive and ' ...
        'no larger than half the minimum nonself centre distance.']);
end

r_hat = max(distance ./ r0 - 1, 1);
weight_by_ligand = cell(cfg.num_ligands, 1);
for ligand = 1:cfg.num_ligands
    weight = exp(-params.lambda_diff(ligand) .* (r_hat - 1)) ./ r_hat;
    weight(~isfinite(weight)) = 0;
    weight(weight < cfg.spatial_weight_tolerance) = 0;
    weight(1:num_cells + 1:end) = 0;
    weight_by_ligand{ligand} = sparse(weight);
end
clear distance distance_squared r_hat weight

ligand_concentration = zeros(num_cells, cfg.num_ligands);
for ligand = 1:cfg.num_ligands
    ligand_concentration(:, ligand) = weight_by_ligand{ligand}' ...
        * ligand_expression(:, ligand);
end

u_raw = zeros(num_cells, 10);
for lr = find(cfg.active_lr_mask(:))'
    ligand = cfg.lr_ligand_index(lr);
    receptor = cfg.lr_receptor_index(lr);
    u_raw(:, lr) = receptor_expression(:, receptor) .* ...
        ligand_concentration(:, ligand);
end

y_state = zeros(num_cells, 3);
z_state = zeros(num_cells, 4);
y_observed = zeros(num_cells, 3);
z_observed = zeros(num_cells, 4);
x_lr = zeros(num_cells, 10);
dx_dt_lr = zeros(num_cells, 10);
dy_dt = zeros(num_cells, 3);
dz_dt = zeros(num_cells, 4);
cle_clip_count = 0;

trajectory_count = min(cfg.trajectory_cell_count, num_cells);
trajectory_cell_index = unique(round(linspace(1, num_cells, trajectory_count)))';
trajectory_time = cell(numel(trajectory_cell_index), 1);
trajectory_x = cell(numel(trajectory_cell_index), 1);
trajectory_yz = cell(numel(trajectory_cell_index), 1);
trajectory_lookup = zeros(num_cells, 1);
trajectory_lookup(trajectory_cell_index) = 1:numel(trajectory_cell_index);

initial_state = [cfg.initial_y(:); cfg.initial_z(:)];
ode_options = odeset('RelTol', cfg.ode.RelTol, 'AbsTol', cfg.ode.AbsTol, ...
    'MaxStep', cfg.ode.MaxStep);

for receiver = 1:num_cells
    receiver_age = ages(receiver);
    trajectory_slot = trajectory_lookup(receiver);

    % Use the occupancy `TC(i,j) ~= 0` rule exactly: a sampled
    % zero-age cell is not integrated and remains at the preallocated zero
    % state. Positive-age cells still start from cfg.initial_y/initial_z.
    if receiver_age == 0
        if trajectory_slot > 0
            trajectory_time{trajectory_slot} = 0;
            trajectory_yz{trajectory_slot} = zeros(1, 7);
            trajectory_x{trajectory_slot} = zeros(1, 10);
        end
        continue;
    end

    receiver_data = build_receiver_data(receiver, ages, ligand_expression, ...
        receptor_expression, weight_by_ligand, cfg);
    receiver_data.q = q_expression(receiver, :)';

    if trajectory_slot > 0
        time_grid = linspace(0, receiver_age, cfg.trajectory_time_points);
        [time_solution, state_solution] = ode45( ...
            @(s, state) dynamic_lr_rhs(s, state, receiver_data, params), ...
            time_grid, initial_state, ode_options);
        final_state = state_solution(end, :)';
        x_path = zeros(numel(time_solution), 10);
        for time_index = 1:numel(time_solution)
            x_path(time_index, :) = evaluate_dynamic_lr_state( ...
                time_solution(time_index), receiver_data, params)';
        end
        trajectory_time{trajectory_slot} = time_solution;
        trajectory_yz{trajectory_slot} = state_solution;
        trajectory_x{trajectory_slot} = x_path;
    else
        [~, state_solution] = ode45( ...
            @(s, state) dynamic_lr_rhs(s, state, receiver_data, params), ...
            [0, receiver_age], initial_state, ode_options);
        final_state = state_solution(end, :)';
    end

    y_state(receiver, :) = final_state(1:3)';
    z_state(receiver, :) = final_state(4:7)';
    if cfg.noise.enabled
        [observed_state, receiver_clip_count] = simulate_cle_observation( ...
            receiver_age, initial_state, receiver_data, params, cfg.noise);
        cle_clip_count = cle_clip_count + receiver_clip_count;
    else
        observed_state = final_state;
    end
    y_observed(receiver, :) = observed_state(1:3)';
    z_observed(receiver, :) = observed_state(4:7)';
    [final_drift, final_x, final_dx] = dynamic_lr_rhs( ...
        receiver_age, final_state, receiver_data, params);
    x_lr(receiver, :) = final_x';
    dx_dt_lr(receiver, :) = final_dx';
    dy_dt(receiver, :) = final_drift(1:3)';
    dz_dt(receiver, :) = final_drift(4:7)';
end

all_state = [x_lr, y_state, z_state];
all_drift = [dx_dt_lr, dy_dt, dz_dt];
validation = struct();
validation.all_finite = all(isfinite([all_state, all_drift]), 'all');
validation.minimum_x = min(x_lr, [], 'all');
validation.minimum_y = min(y_state, [], 'all');
validation.minimum_z = min(z_state, [], 'all');
validation.maximum_x = max(x_lr, [], 'all');
validation.maximum_y = max(y_state, [], 'all');
validation.maximum_z = max(z_state, [], 'all');
validation.nonnegative_states = validation.minimum_x >= -cfg.validation_nonnegative_tolerance ...
    && validation.minimum_y >= -cfg.validation_nonnegative_tolerance ...
    && validation.minimum_z >= -cfg.validation_nonnegative_tolerance;
validation.inactive_lr_exactly_zero = all(x_lr(:, ~cfg.active_lr_mask) == 0, 'all') ...
    && all(dx_dt_lr(:, ~cfg.active_lr_mask) == 0, 'all');
validation.minimum_observed_y = min(y_observed, [], 'all');
validation.minimum_observed_z = min(z_observed, [], 'all');
validation.cle_clip_count = cle_clip_count;

validation_indices = unique(round(linspace( ...
    1, num_cells, min(cfg.validation_cell_count, num_cells))));
tight_options = odeset( ...
    'RelTol', cfg.ode.RelTol .* cfg.validation_tightening_factor, ...
    'AbsTol', cfg.ode.AbsTol .* cfg.validation_tightening_factor, ...
    'MaxStep', cfg.ode.MaxStep .* cfg.validation_tightening_factor);
tolerance_max_abs_difference = 0;
for receiver = validation_indices
    if ages(receiver) == 0
        continue;
    end
    receiver_data = build_receiver_data(receiver, ages, ligand_expression, ...
        receptor_expression, weight_by_ligand, cfg);
    receiver_data.q = q_expression(receiver, :)';
    [~, tight_solution] = ode45( ...
        @(s, state) dynamic_lr_rhs(s, state, receiver_data, params), ...
        [0, ages(receiver)], initial_state, tight_options);
    default_final = [y_state(receiver, :), z_state(receiver, :)];
    tolerance_max_abs_difference = max(tolerance_max_abs_difference, ...
        max(abs(tight_solution(end, :) - default_final)));
end
validation.tolerance_check_cell_indices = validation_indices;
validation.tolerance_max_abs_difference = tolerance_max_abs_difference;
validation.tolerance_check_passed = ...
    tolerance_max_abs_difference <= cfg.validation_max_abs_tolerance;

lr_k_ratios = [];
for tf = 1:cfg.num_tfs
    connected_lr = find(cfg.tf_lr_mask(:, tf));
    for lr = connected_lr'
        lr_k_ratios = [lr_k_ratios; x_lr(:, lr) ./ params.K1(lr, tf)]; %#ok<AGROW>
    end
end
tf_k_ratios = [];
for tg = 1:cfg.num_tgs
    connected_tf = find(params.tf_tg_mask(:, tg));
    for tf = connected_tf'
        tf_k_ratios = [tf_k_ratios; y_state(:, tf) ./ params.K2(tf, tg)]; %#ok<AGROW>
    end
end
validation.lr_over_k1_median = median(lr_k_ratios);
validation.lr_over_k1_fraction_below_0_1 = mean(lr_k_ratios < 0.1);
validation.lr_over_k1_fraction_above_10 = mean(lr_k_ratios > 10);
validation.tf_over_k2_median = median(tf_k_ratios);
validation.tf_over_k2_fraction_below_0_1 = mean(tf_k_ratios < 0.1);
validation.tf_over_k2_fraction_above_10 = mean(tf_k_ratios > 10);
if ~validation.all_finite
    error('Dynamic LR simulation produced nonfinite states or drifts.');
end
if ~validation.nonnegative_states
    error('Dynamic LR simulation produced a negative state (min x/y/z = %.3g/%.3g/%.3g).', ...
        validation.minimum_x, validation.minimum_y, validation.minimum_z);
end
if ~validation.tolerance_check_passed
    error('Tightened ODE tolerance changed a checked state by %.3g.', ...
        tolerance_max_abs_difference);
end

cell_ids = compose('Cell_%d', (1:num_cells)');
if cfg.noise.enabled
    y_for_em = y_observed;
    z_for_em = z_observed;
else
    y_for_em = y_state;
    z_for_em = z_state;
end
EM = [ligand_expression'; receptor_expression'; q_expression'; ...
    z_for_em'; y_for_em'; ages'];
paraM1 = [params.V1; params.K1; params.beta'];
paraM2 = [params.V2; params.K2; params.gamma'];

save(fullfile(save_path, 'EM.mat'), 'EM', '-v7.3');
save(fullfile(save_path, 'Cell_xy.mat'), 'coords', 'cell_ids');
save(fullfile(save_path, 'paraM1.mat'), 'paraM1');
save(fullfile(save_path, 'paraM2.mat'), 'paraM2');
save(fullfile(save_path, 'parameters_dynamic_lr.mat'), ...
    'params', 'cfg', 'r0', 'minimum_distance', '-v7.3');
save(fullfile(save_path, 'dynamic_lr_truth.mat'), ...
    'cell_ids', 'coords', 'ages', 'ligand_expression', ...
    'ligand_concentration', 'receptor_expression', 'q_expression', ...
    'u_raw', 'x_lr', ...
    'dx_dt_lr', 'y_state', 'dy_dt', 'z_state', 'dz_dt', ...
    'y_observed', 'z_observed', 'cle_clip_count', ...
    'trajectory_cell_index', 'trajectory_time', 'trajectory_x', ...
    'trajectory_yz', 'validation', '-v7.3');

if cfg.write_excel
    writematrix(EM, fullfile(save_path, 'ExpressionMatrix.xlsx'));
    writematrix(coords, fullfile(save_path, 'SpatialCoordinates.xlsx'));
    writematrix(paraM1, fullfile(save_path, 'LR-TF_parameters.xlsx'));
    writematrix(paraM2, fullfile(save_path, 'TF-TG_parameters.xlsx'));
end

pair_table = table(string(cfg.lr_pair_names(:)), cfg.lr_ligand_index, ...
    cfg.lr_receptor_index, cfg.active_lr_mask, ...
    'VariableNames', {'pair_name', 'ligand_index', 'receptor_index', 'active'});
writetable(pair_table, fullfile(save_path, 'LR_pairs.csv'));

if cfg.write_csv_truth
    write_cell_matrix(fullfile(save_path, 'Ligand_concentration.csv'), ...
        cell_ids, ligand_concentration, ...
        {'Lig1', 'Lig2', 'Lig3', 'Lig4', 'Lig5'});
    write_cell_matrix(fullfile(save_path, 'LR_state_groundtruth.csv'), ...
        cell_ids, x_lr, cellstr(cfg.lr_pair_names));
    write_cell_matrix(fullfile(save_path, 'LR_velocity_groundtruth.csv'), ...
        cell_ids, dx_dt_lr, cellstr(cfg.lr_pair_names));
    write_cell_matrix(fullfile(save_path, 'LR_input_raw.csv'), ...
        cell_ids, u_raw, cellstr(cfg.lr_pair_names));
    write_cell_matrix(fullfile(save_path, 'LR_input_eta.csv'), ...
        cell_ids, params.eta .* u_raw, cellstr(cfg.lr_pair_names));
    write_cell_matrix(fullfile(save_path, 'TF_velocity_groundtruth.csv'), ...
        cell_ids, dy_dt, {'TF1', 'TF2', 'TF3'});
    write_cell_matrix(fullfile(save_path, 'TG_velocity_groundtruth.csv'), ...
        cell_ids, dz_dt, {'TG1', 'TG2', 'TG3', 'TG4'});
    write_cell_matrix(fullfile(save_path, 'TF_state_deterministic.csv'), ...
        cell_ids, y_state, {'TF1', 'TF2', 'TF3'});
    write_cell_matrix(fullfile(save_path, 'TG_state_deterministic.csv'), ...
        cell_ids, z_state, {'TG1', 'TG2', 'TG3', 'TG4'});
    write_cell_matrix(fullfile(save_path, 'TF_state_observed.csv'), ...
        cell_ids, y_observed, {'TF1', 'TF2', 'TF3'});
    write_cell_matrix(fullfile(save_path, 'TG_state_observed.csv'), ...
        cell_ids, z_observed, {'TG1', 'TG2', 'TG3', 'TG4'});
end

if cfg.plot.enabled
    write_diagnostic_plots(save_path, coords, ages, z_for_em, cfg.plot);
end

metadata = struct();
metadata.generator = 'dynamic_lr_matlab';
metadata.geometry = cfg.geometry;
metadata.seed = cfg.seed;
metadata.cell_count = num_cells;
metadata.cell_time_interpretation = 'cell_age_at_shared_observation';
metadata.zero_age_output_rule = ...
    'Zero-age behavior: age==0 cells remain at zero state and zero drift';
metadata.sender_start_rule = 'a_lp=max(0,T_receiver-T_sender)';
metadata.elapsed_rule = 'tau_lp(s)=max(0,s-a_lp)';
metadata.endpoint_rule = 'tau_lp(T_receiver)=min(T_sender,T_receiver)';
metadata.derivative_convention = ...
    'left-limit at LR activation; zero-age sender excluded at endpoint';
metadata.distance_kernel = ...
    'r_hat=max(distance_grid/r0_grid-1,1); exp(-lambda_diff*(r_hat-1))/r_hat';
metadata.self_interaction = false;
metadata.r0 = r0;
metadata.r0_unit = 'dimensionless_grid_unit';
metadata.minimum_nonself_distance = minimum_distance;
metadata.spatial_weight_tolerance = cfg.spatial_weight_tolerance;
metadata.lr_pair_names = cellstr(cfg.lr_pair_names);
metadata.active_lr_indices_matlab = find(cfg.active_lr_mask)';
metadata.ode = cfg.ode;
metadata.noise = cfg.noise;
metadata.noise.cle_clip_count = cle_clip_count;
metadata.em_state_layer = ternary(cfg.noise.enabled, ...
    'chemical_langevin_observation', 'deterministic_ode45');
metadata.plot = cfg.plot;
metadata.validation = validation;
write_json(fullfile(save_path, 'metadata_dynamic_lr.json'), metadata);

result = struct('EM', EM, 'coords', coords, 'ages', ages, ...
    'ligand_concentration', ligand_concentration, ...
    'x_lr', x_lr, 'dx_dt_lr', dx_dt_lr, 'y_state', y_state, ...
    'dy_dt', dy_dt, 'z_state', z_state, 'dz_dt', dz_dt, ...
    'y_observed', y_observed, 'z_observed', z_observed, ...
    'u_raw', u_raw, 'params', params, 'validation', validation, ...
    'r0', r0);
end

function [state, clip_count] = simulate_cle_observation( ...
        receiver_age, initial_state, receiver_data, params, noise)
state = initial_state(:);
clip_count = 0;
current_time = 0;
while current_time < receiver_age
    step = min(noise.step, receiver_age - current_time);
    drift = dynamic_lr_rhs(current_time, state, receiver_data, params);
    gaussian = noise.gaussian_scale .* randn(size(state));
    diffusion = noise.strength .* sqrt(max(state, 0)) .* gaussian;
    proposal = state + step .* drift + sqrt(step) .* diffusion;
    negative = proposal < 0;
    clip_count = clip_count + nnz(negative);
    proposal(negative) = 0;
    state = proposal;
    current_time = current_time + step;
end
end

function write_diagnostic_plots(save_path, coords, ages, z_values, plot_cfg)
fig = figure('Visible', plot_cfg.visible, 'Color', 'w');
scatter(coords(:, 1), coords(:, 2), 10, ages, 'filled');
axis equal tight;
box on;
colorbar;
xlabel('X');
ylabel('Y');
title('Cell distribution and age');
saveas(fig, fullfile(save_path, 'spatial_distribution.png'));
close(fig);

fig = figure('Visible', plot_cfg.visible, 'Color', 'w', ...
    'Position', [100, 100, 1100, 800]);
for tg = 1:4
    subplot(2, 2, tg);
    scatter(ages, z_values(:, tg), 7, 'filled');
    xlabel('Cell age');
    ylabel(sprintf('TG%d', tg));
    title(sprintf('TG%d versus cell age', tg));
    box on;
end
saveas(fig, fullfile(save_path, 'FourGenes_expression_with_latent_time.png'));
close(fig);

fig = figure('Visible', plot_cfg.visible, 'Color', 'w', ...
    'Position', [100, 100, 1100, 800]);
for tg = 1:4
    subplot(2, 2, tg);
    scatter(coords(:, 1), coords(:, 2), 10, z_values(:, tg), 'filled');
    axis equal tight;
    colorbar;
    xlabel('X');
    ylabel('Y');
    title(sprintf('Spatial expression of TG%d', tg));
end
saveas(fig, fullfile(save_path, 'FourGenes_Spatial_expression.png'));
close(fig);
end

function value = ternary(condition, true_value, false_value)
if condition
    value = true_value;
else
    value = false_value;
end
end

function receiver_data = build_receiver_data(receiver, ages, ligand_expression, ...
        receptor_expression, weight_by_ligand, cfg)
receiver_data.u_raw_by_lr = cell(10, 1);
receiver_data.start_time_by_lr = cell(10, 1);
receiver_age = ages(receiver);
for lr = find(cfg.active_lr_mask(:))'
    ligand = cfg.lr_ligand_index(lr);
    receptor = cfg.lr_receptor_index(lr);
    [sender_index, ~, spatial_weight] = find(weight_by_ligand{ligand}(:, receiver));
    receiver_data.u_raw_by_lr{lr} = ligand_expression(sender_index, ligand) .* ...
        receptor_expression(receiver, receptor) .* spatial_weight;
    receiver_data.start_time_by_lr{lr} = max(0, receiver_age - ages(sender_index));
end
end

function write_cell_matrix(path, cell_ids, values, variable_names)
values_table = array2table(values, 'VariableNames', variable_names);
values_table = addvars(values_table, string(cell_ids), 'Before', 1, ...
    'NewVariableNames', 'cell_id');
writetable(values_table, path);
end

function write_json(path, value)
try
    json_text = jsonencode(value, 'PrettyPrint', true);
catch
    json_text = jsonencode(value);
end
file_id = fopen(path, 'w');
if file_id < 0
    error('Could not open metadata file for writing: %s', path);
end
cleanup = onCleanup(@() fclose(file_id));
fwrite(file_id, json_text, 'char');
end

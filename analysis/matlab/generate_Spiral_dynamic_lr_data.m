function generate_Spiral_dynamic_lr_data(num_simulations, enable_noise, write_plots)
%GENERATE_SPIRAL_DYNAMIC_LR_DATA Generate dynamic LR data on Spiral geometry.

if nargin < 1
    num_simulations = 10;
end
if nargin < 2
    enable_noise = true;
end
if nargin < 3
    write_plots = true;
end
script_dir = fileparts(mfilename('fullpath'));
cccvelo_dir = fileparts(fileparts(script_dir));
output_root = fullfile(cccvelo_dir, 'simulationData', 'data', 'dynamic_lr_spiral');

cfg = dynamic_lr_default_config('spiral');
rng(cfg.seed_base, 'twister');
for simulation = 1:num_simulations
    cfg = dynamic_lr_default_config('spiral');
    cfg.noise.enabled = logical(enable_noise);
    cfg.plot.enabled = logical(write_plots);
    cfg.seed = cfg.seed_base; % TODO: 需要自行替换时修改 dynamic_lr_default_config.m。

    raw_count = cfg.spiral.raw_cell_count;
    theta_base = linspace(cfg.spiral.theta_start, cfg.spiral.theta_end, raw_count);
    radius = cfg.spiral.radius_intercept + cfg.spiral.radius_slope .* theta_base ...
        + (rand(1, raw_count) - 0.5) .* 0.2 .* theta_base;
    theta = theta_base + (rand(1, raw_count) - 0.5) .* 0.1;
    raw_x = radius .* cos(theta);
    raw_y = radius .* sin(theta);

    N = cfg.spiral.grid_size;
    lower_x = min(raw_x) - 1;
    upper_x = max(raw_x) + 1;
    lower_y = min(raw_y) - 1;
    upper_y = max(raw_y) + 1;
    grid_x = round(N .* (raw_x - lower_x) ./ (upper_x - lower_x));
    grid_y = round(N .* (raw_y - lower_y) ./ (upper_y - lower_y));
    grid_x = min(max(grid_x, 1), N);
    grid_y = min(max(grid_y, 1), N);

    occupied = false(N, N);
    age_grid = zeros(N, N);
    raw_age = theta_base ./ max(theta_base);
    for cell_index = 1:raw_count
        occupied(grid_x(cell_index), grid_y(cell_index)) = true;
        age_grid(grid_x(cell_index), grid_y(cell_index)) = raw_age(cell_index);
    end
    [cell_x, cell_y] = find(occupied);
    coords = [cell_x, cell_y];
    ages = age_grid(sub2ind([N, N], cell_x, cell_y));

    save_path = fullfile(output_root, sprintf('slide_%d', simulation));
    fprintf('Generating dynamic LR Spiral slide %d with %d unique cells.\n', ...
        simulation, numel(ages));
    simulate_dynamic_lr_slide(coords, ages, cfg, save_path);
end
end

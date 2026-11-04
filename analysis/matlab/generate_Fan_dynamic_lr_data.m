function generate_Fan_dynamic_lr_data(num_simulations, enable_noise, write_plots)
%GENERATE_FAN_DYNAMIC_LR_DATA Generate dynamic LR data on the Fan geometry.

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
output_root = fullfile(cccvelo_dir, 'simulationData', 'data', 'dynamic_lr_fan');

cfg = dynamic_lr_default_config('fan');
rng(cfg.seed_base, 'twister');
for simulation = 1:num_simulations
    cfg = dynamic_lr_default_config('fan');
    cfg.noise.enabled = logical(enable_noise);
    cfg.plot.enabled = logical(write_plots);
    cfg.seed = cfg.seed_base; % TODO: 需要自行替换时修改 dynamic_lr_default_config.m。

    N = cfg.fan.grid_size;
    [grid_x, grid_y] = ndgrid(1:N, 1:N);
    radius_squared = (grid_x - cfg.fan.origin(1)) .^ 2 ...
        + (grid_y - cfg.fan.origin(2)) .^ 2;
    domain = grid_x >= cfg.fan.origin(1) & grid_y >= cfg.fan.origin(2) ...
        & radius_squared < cfg.fan.radius ^ 2;
    occupied = domain & rand(N, N) < cfg.fan.occupancy_probability;
    linear_index = find(occupied);
    coords = [grid_x(linear_index), grid_y(linear_index)];
    ages = sqrt(radius_squared(linear_index)) ./ cfg.fan.radius;

    save_path = fullfile(output_root, sprintf('slide_%d', simulation));
    fprintf('Generating dynamic LR Fan slide %d with %d cells.\n', ...
        simulation, numel(ages));
    simulate_dynamic_lr_slide(coords, ages, cfg, save_path);
end
end

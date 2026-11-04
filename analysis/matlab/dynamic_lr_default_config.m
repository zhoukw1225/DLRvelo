function cfg = dynamic_lr_default_config(geometry)
%DYNAMIC_LR_DEFAULT_CONFIG Configuration for the dynamic LR simulations.

if nargin < 1
    geometry = 'fan';
end

cfg.geometry = lower(geometry);
cfg.seed_base = 10; % TODO: 需要自行替换随机种子。
cfg.parameter_log_sigma = 0.20;

% Reference medians exported from the Cortex fit on 2026-09-04.
cfg.reference.eta = 1.071660;
cfg.reference.decay = 3.660103;
cfg.reference.lambda_diff = 3.698192;
cfg.reference.beta = 0.451010;
cfg.reference.gamma = 0.400911;
cfg.reference.V1 = 0.309178;
cfg.reference.K1 = 0.285000;
cfg.reference.V2 = 0.334652;
cfg.reference.K2 = 0.258594;
cfg.reference.ligand_expression = 0.758010;

cfg.num_ligands = 5;
cfg.num_receptors = 2;
cfg.num_tfs = 3;
cfg.num_tgs = 4;

% Candidate order is fixed to match the existing R/Python pipeline.
cfg.lr_ligand_index = repelem((1:5)', 2);
cfg.lr_receptor_index = repmat((1:2)', 5, 1);
cfg.lr_pair_names = compose('Lig%d_Rec%d', ...
    cfg.lr_ligand_index, cfg.lr_receptor_index);
cfg.active_lr_mask = false(10, 1);
cfg.active_lr_mask([1, 5, 6, 8, 9]) = true;

% Rows are ten candidate LR pairs; columns are TF1, TF2 and TF3.
cfg.tf_lr_mask = false(10, 3);
cfg.tf_lr_mask([1, 5, 9], 1) = true;
cfg.tf_lr_mask([1, 5, 6, 8, 9], 2) = true;
cfg.tf_lr_mask([6, 8], 3) = true;

% Rows are TFs; columns are TGs. Positive signs activate and negative signs
% repress; models_dynamic keeps V2 signed while constraining K2 to be positive.
cfg.tf_tg_sign = zeros(3, 4);
cfg.tf_tg_sign(1, 1:2) = 1;
cfg.tf_tg_sign(2, 1:2) = 1;
cfg.tf_tg_sign(3, 3) = 1;
cfg.tf_tg_sign(3, 4) = -1;

cfg.initial_y = 0.5 * ones(3, 1);
cfg.initial_z = [0.5; 0.5; 0.5; 1.25];

% Cell radius in dimensionless MATLAB grid units. Empty means that the
% minimum nonself centre distance is one cell diameter.
cfg.r0 = [];
cfg.spatial_weight_tolerance = 1e-12;
cfg.ode.RelTol = 1e-6;
cfg.ode.AbsTol = 1e-9;
cfg.ode.MaxStep = 0.01;
cfg.validation_tightening_factor = 0.1;
cfg.validation_cell_count = 8;
cfg.validation_max_abs_tolerance = 1e-5;
cfg.validation_nonnegative_tolerance = 1e-10;

cfg.trajectory_cell_count = 24;
cfg.trajectory_time_points = 101;
cfg.write_excel = true;
cfg.write_csv_truth = true;

% The legacy generator used a chemical-Langevin Euler update with
% in_noise=0.1 and GWnoise=0.5*randn. Keep the deterministic ode45 solution
% as ground truth and export a separate noisy observation layer.
cfg.noise.enabled = true;
cfg.noise.mode = 'chemical_langevin_euler_maruyama';
cfg.noise.step = 0.01;
cfg.noise.strength = 0.1;
cfg.noise.gaussian_scale = 0.5;

cfg.plot.enabled = true;
cfg.plot.visible = 'off';

cfg.fan.grid_size = 100;
cfg.fan.origin = [10, 10];
cfg.fan.radius = 80;
cfg.fan.occupancy_probability = 0.40;

cfg.spiral.raw_cell_count = 1000;
cfg.spiral.grid_size = 100;
cfg.spiral.theta_start = pi / 4;
cfg.spiral.theta_end = 2 * pi;
cfg.spiral.radius_intercept = 1;
cfg.spiral.radius_slope = 0.3;

end

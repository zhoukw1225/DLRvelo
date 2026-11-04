function params = sample_dynamic_lr_parameters(cfg)
%SAMPLE_DYNAMIC_LR_PARAMETERS Sample one fixed parameter set per slide.

sigma = cfg.parameter_log_sigma;
positive_sample = @(centre, shape) centre .* exp(sigma .* randn(shape));

params.eta = positive_sample(cfg.reference.eta, [1, 1]);
params.decay = positive_sample(cfg.reference.decay, [10, 1]);
params.lambda_diff = positive_sample(cfg.reference.lambda_diff, [5, 1]);
params.beta = positive_sample(cfg.reference.beta, [3, 1]);
params.gamma = positive_sample(cfg.reference.gamma, [4, 1]);

params.V1 = zeros(10, 3);
params.K1 = ones(10, 3);
num_v1 = nnz(cfg.tf_lr_mask);
params.V1(cfg.tf_lr_mask) = positive_sample(cfg.reference.V1, [num_v1, 1]);
params.K1(cfg.tf_lr_mask) = positive_sample(cfg.reference.K1, [num_v1, 1]);

params.V2 = zeros(3, 4);
params.K2 = ones(3, 4);
tf_tg_mask = cfg.tf_tg_sign ~= 0;
num_v2 = nnz(tf_tg_mask);
v2_magnitude = positive_sample(cfg.reference.V2, [num_v2, 1]);
params.V2(tf_tg_mask) = cfg.tf_tg_sign(tf_tg_mask) .* v2_magnitude;
params.K2(tf_tg_mask) = positive_sample(cfg.reference.K2, [num_v2, 1]);

params.ligand_level = positive_sample( ...
    cfg.reference.ligand_expression, [1, cfg.num_ligands]);
params.active_lr_mask = cfg.active_lr_mask;
params.tf_lr_mask = cfg.tf_lr_mask;
params.tf_tg_mask = tf_tg_mask;
end

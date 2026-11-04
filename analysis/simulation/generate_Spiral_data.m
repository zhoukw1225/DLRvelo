function generate_Spiral_data(num_simulations, enable_noise, write_plots)
% Generate data with the shared dynamic-LR MATLAB implementation.

if nargin < 1 || isempty(num_simulations)
    num_simulations = 10;
end
if nargin < 2 || isempty(enable_noise)
    enable_noise = true;
end
if nargin < 3 || isempty(write_plots)
    write_plots = true;
end

this_dir = fileparts(mfilename('fullpath'));
dynamic_dir = fullfile(this_dir, '..', 'matlab');
if ~isfolder(dynamic_dir)
    error('Simulation:MissingDynamicGenerator', ...
        'Dynamic-LR MATLAB generator directory not found: %s', dynamic_dir);
end
addpath(dynamic_dir);
cleanup_path = onCleanup(@() rmpath(dynamic_dir));
generate_Spiral_dynamic_lr_data(num_simulations, enable_noise, write_plots);
end

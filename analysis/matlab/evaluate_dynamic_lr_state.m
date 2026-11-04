function [x_lr, dx_dt_lr] = evaluate_dynamic_lr_state(s, receiver_data, params)
%EVALUATE_DYNAMIC_LR_STATE Analytic LR state on one receiver-local timeline.
%
% At a sender start time this function reports the left-limit derivative.
% Consequently, a zero-age sender contributes neither accumulated state nor
% endpoint derivative. Positive-age senders are active at the endpoint.

num_lr = numel(params.decay);
x_lr = zeros(num_lr, 1);
dx_dt_lr = zeros(num_lr, 1);

active_lr = find(params.active_lr_mask(:));
for index = 1:numel(active_lr)
    lr = active_lr(index);
    u = receiver_data.u_raw_by_lr{lr};
    if isempty(u)
        continue;
    end

    start_time = receiver_data.start_time_by_lr{lr};
    tau = max(0, s - start_time);
    buildup = -expm1(-params.decay(lr) .* tau);
    x_lr(lr) = (params.eta / params.decay(lr)) .* sum(u .* buildup);

    active_sender = s > start_time;
    dx_dt_lr(lr) = params.eta .* sum(u(active_sender)) ...
        - params.decay(lr) .* x_lr(lr);
end
end

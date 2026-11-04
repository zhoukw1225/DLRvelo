function [dstate, x_lr, dx_dt_lr] = dynamic_lr_rhs(s, state, receiver_data, params)
%DYNAMIC_LR_RHS Joint TF-activity and target-gene deterministic drift.

state = state(:);
y = state(1:3);
z = state(4:7);
[x_lr, dx_dt_lr] = evaluate_dynamic_lr_state(s, receiver_data, params);

dy = zeros(3, 1);
for tf = 1:3
    connected = params.tf_lr_mask(:, tf);
    hill = zeros(10, 1);
    hill(connected) = params.V1(connected, tf) .* x_lr(connected) ./ ...
        (params.K1(connected, tf) + x_lr(connected));
    production = receiver_data.q(tf) .* sum(hill);
    dy(tf) = production - params.beta(tf) .* y(tf);
end

dz = zeros(4, 1);
for tg = 1:4
    connected = params.tf_tg_mask(:, tg);
    hill = zeros(3, 1);
    hill(connected) = params.V2(connected, tg) .* y(connected) ./ ...
        (params.K2(connected, tg) + y(connected));
    dz(tg) = sum(hill) - params.gamma(tg) .* z(tg);
end

dstate = [dy; dz];
end

function m2_checkpoint(root)
% M2_CHECKPOINT  MATLAB checkpoint M2 of the Unified Rebuild Plan, Objective 3, Uttarakhand, 100 L plant at 175 L/day.
%
%   m2_checkpoint('D:\solar-pcm-control--Objective3\uttarakhand')
%
% Built like O2's M1 (matlab/m1_checkpoint.m in Objective---2): the O2 kernel produced the hourly records under each controller
% (scripts/m2_export.py, validation year 2021, 18.75 s, fully_solid); MATLAB does NOT re-simulate the tank. It recomputes every
% checked number from the hourly records alone and compares it with Python's summary.
%   Cases per regime: water-only twin + B0, installed tank + B0, installed tank + the best DRL candidate.
% Gate (plan M2): (1) annual and 18:00-09:00 window delivery at 45 C and shield hours: relative difference <= 1e-9 (absolute
%   <= 1e-9 h for zero shield hours); (2) hygiene share (days with the top layer >= 60 C for a whole hour) identical;
%   (3) energy balance closed from the hourly flows: |dE_stored - (Q_coll - Q_load_net - Q_loss)| / Q_coll <= 1e-6 %.
% Writes results/common100L_2a12f61b697e/m2_matlab/m2_gate.csv, m2_gate.txt and figures/*.png (clearest and 10th-percentile
% irradiation day: temperatures, PCM melt fraction, action timeline, shield activity, evening delivery).

if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
set(groot, 'defaultTextInterpreter', 'none', 'defaultAxesTickLabelInterpreter', 'none', 'defaultLegendInterpreter', 'none');
d   = fullfile(root, 'results', 'common100L_2a12f61b697e', 'm2_matlab');
fig = fullfile(d, 'figures');
if ~exist(fig, 'dir'), mkdir(fig); end
S = readtable(fullfile(d, 'summary.csv'), 'TextType', 'string', 'VariableNamingRule', 'preserve');
S = renamevars(S, 'case', 'tank');
winHours = [18:23, 0:8];

rows = {};
for i = 1:height(S)
    H = readtable(fullfile(d, sprintf('hourly_r%d_%s.csv', S.regime(i), S.tank(i))), 'TextType', 'string');
    edel   = sum(H.Edel_Wh) / 1000;
    win    = sum(H.Edel_Wh(ismember(H.hour_of_day, winHours))) / 1000;
    shield = (sum(H.shield_water_s) + sum(H.shield_pcm_s)) / 3600;
    % O2's hygiene (src/design/box.hygiene) groups its kernel's hourly frame by hour_index // 24 (that frame carries no
    % local_date): 365 days from the first record. Grouping by IST local_date would give 366 partial days.
    [g, ~] = findgroups(floor(H.hour_index / 24));
    hyg    = mean(splitapply(@(x) any(x >= 60), H.T_top_min, g));
    qc     = sum(H.Q_coll_Wh) / 1000;
    flows  = qc - sum(H.Q_load_net_Wh) / 1000 - sum(H.Q_loss_Wh) / 1000;
    dE     = H.E_stored_kWh(end) - S.E_stored_initial_kWh(i);
    closure = abs(dE - flows) / qc * 100;
    rows(end+1, :) = {S.regime(i), S.tank(i), S.E_del45_annual_kWh(i), edel, S.E_del45_window_kWh(i), win, ...
                      S.shield_h(i), shield, S.hyg_share_days(i), hyg, S.residual_pct(i), closure}; %#ok<AGROW>
end
G = cell2table(rows, 'VariableNames', {'regime','tank','edel_py','edel_ml','window_py','window_ml','shield_py','shield_ml', ...
                                      'hyg_py','hyg_ml','closure_py_pct','closure_ml_pct'});
rel = @(a, b) abs(a - b) ./ max(abs(a), 1e-12);
G.max_rel_diff = max([rel(G.edel_py, G.edel_ml), rel(G.window_py, G.window_ml)], [], 2);
G.shield_ok = abs(G.shield_py - G.shield_ml) <= max(1e-9 * abs(G.shield_py), 1e-9);
G.numbers_match = G.max_rel_diff <= 1e-9 & G.shield_ok;
G.hygiene_match = abs(G.hyg_py - G.hyg_ml) <= 1e-12;
G.balance_closed = G.closure_ml_pct <= 1e-6;
writetable(G, fullfile(d, 'm2_gate.csv'));
pass = all(G.numbers_match) && all(G.hygiene_match) && all(G.balance_closed);
fid = fopen(fullfile(d, 'm2_gate.txt'), 'w');
fprintf(fid, 'M2 gate (plan, Objective 3 checkpoint 2): %s\n', ternary(pass, 'PASS', 'FAIL'));
fprintf(fid, 'runs %d | numbers match %d | hygiene identical %d | balance closed %d\n', height(G), sum(G.numbers_match), ...
        sum(G.hygiene_match), sum(G.balance_closed));
fprintf(fid, 'largest relative difference %.3g | largest MATLAB closure %.3g %%\n', max(G.max_rel_diff), max(G.closure_ml_pct));
fprintf(fid, 'MATLAB %s\n', version);
fclose(fid);
type(fullfile(d, 'm2_gate.txt'));

% ---------------------------------------------------------------- figures
for r = unique(S.regime)'
    W = readtable(fullfile(d, sprintf('hourly_r%d_water_only_B0.csv', r)), 'TextType', 'string');
    B = readtable(fullfile(d, sprintf('hourly_r%d_installed_B0.csv', r)), 'TextType', 'string');
    P = readtable(fullfile(d, sprintf('hourly_r%d_installed_drl.csv', r)), 'TextType', 'string');
    lbl = S.controller(S.regime == r & S.tank == "installed_drl");
    daily = groupsummary(table(B.local_date, B.GHI_Wm2, 'VariableNames', {'day','I'}), 'day', 'sum', 'I');
    [~, iClear] = max(daily.sum_I);
    q = sort(daily.sum_I); iCloud = find(daily.sum_I == q(max(1, round(0.1 * numel(q)))), 1);
    days = {daily.day(iClear), 'clearest day'; daily.day(iCloud), '10th-percentile irradiation day'};
    f = figure('Visible', 'off', 'Position', [50 50 1500 1000]); set(f, 'Color', 'w');
    tiledlayout(f, 4, 2, 'TileSpacing', 'compact');
    for c = 1:2
        m = B.local_date == days{c, 1};
        h = 0:sum(m) - 1;
        nexttile(c); hold on; grid on;
        plot(h, W.T_top(m), 'Color', [0.6 0.6 0.6], 'LineWidth', 1.2);
        plot(h, B.T_top(m), 'Color', [0.15 0.35 0.75], 'LineWidth', 1.5);
        plot(h, P.T_top(m), 'Color', [0.85 0.35 0.1], 'LineWidth', 1.5);
        yline(72, ':', 'water guard 72 C'); yline(60, ':', 'hygiene 60 C');
        ylabel('top-node water (C)'); title(sprintf('regime %d, %s (%s)', r, days{c, 2}, days{c, 1}));
        legend({'water-only + B0', 'installed + B0', ['installed + ' char(lbl)]}, 'Location', 'best');
        nexttile(c + 2); hold on; grid on;
        plot(h, B.T_pcm(m), 'Color', [0.15 0.35 0.75]); plot(h, P.T_pcm(m), 'Color', [0.85 0.35 0.1]);
        yyaxis right; plot(h, B.f_melt(m), '--', 'Color', [0.15 0.35 0.75]); plot(h, P.f_melt(m), '--', 'Color', [0.85 0.35 0.1]);
        ylabel('melt fraction'); yyaxis left; ylabel('PCM (C)'); yline(62, ':', 'PCM guard 62 C');
        nexttile(c + 4); hold on; grid on;
        stairs(h, B.action(m) + 0.02, 'Color', [0.15 0.35 0.75]); stairs(h, P.action(m) - 0.02, 'Color', [0.85 0.35 0.1]);
        bar(h, (P.shield_water_s(m) + P.shield_pcm_s(m)) / 3600, 'FaceColor', [0.9 0.6 0.5], 'EdgeColor', 'none', 'FaceAlpha', 0.5);
        ylim([-0.1 1.1]); ylabel('action (1 = enable) / shield h'); legend({'B0', 'DRL', 'DRL shield'}, 'Location', 'best');
        nexttile(c + 6); hold on; grid on;
        bar(h, [W.Edel_Wh(m), B.Edel_Wh(m), P.Edel_Wh(m)] / 1000, 'grouped', 'EdgeColor', 'none');
        ylabel('delivery at 45 C (kWh)'); xlabel('local hour'); legend({'water-only', 'installed B0', 'installed DRL'});
    end
    exportgraphics(f, fullfile(fig, sprintf('m2_regime%d.png', r)), 'Resolution', 110);
    close(f);
end
end

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end

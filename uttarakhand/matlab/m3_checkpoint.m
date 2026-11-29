function m3_checkpoint(root)
% M3_CHECKPOINT  MATLAB checkpoint M3 of the Unified Rebuild Plan, Objective 3, Uttarakhand, 100 L plant at 175 L/day.
%
%   m3_checkpoint('D:\solar-pcm-control--Objective3\uttarakhand')
%
% Inputs (written by the Python side, never re-simulated here):
%   results/common100L_2a12f61b697e/l16/hourly/test_r<k>_<year>_<controller>.csv          one-shot test 2006-2010, fully_solid
%   results/common100L_2a12f61b697e/l16/hourly_stress/<case>_r<k>_<year>_<controller>.csv  stress cases, validation 2020-2021
% Gate (plan M3): zero hard-limit hours (kernel over-limit seconds) in EVERY test and stress record; the energy closure
%   |dE_stored - (Q_coll - Q_load_net - Q_loss)| is reported in kWh and in % of Q_coll for every record (pass: <= 1e-6 %).
% Figures: per regime, the locked-test days (clearest, no-sun, most variable cloud, coldest, hottest) with the AnEn 1-h
%   forecast and its 10-90 % band, the released policy vs the MPC vs the near-oracle (top-node and PCM temperature, actions);
%   and the edge cases (sensor noise, dead / stuck pyranometer, stale data, blackout restart) with the hours where the deployed
%   controller fell back to B0.
% Writes .../m3_matlab/m3_gate.csv, m3_gate.txt and figures/*.png.

if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
set(groot, 'defaultTextInterpreter', 'none', 'defaultAxesTickLabelInterpreter', 'none', 'defaultLegendInterpreter', 'none');
base = fullfile(root, 'results', 'common100L_2a12f61b697e');
out  = fullfile(base, 'm3_matlab'); fig = fullfile(out, 'figures');
if ~exist(fig, 'dir'), mkdir(fig); end

files = [dir(fullfile(base, 'l16', 'hourly', '*.csv')); dir(fullfile(base, 'l16', 'hourly_stress', '*.csv'))];
rows = {};
for i = 1:numel(files)
    H = readtable(fullfile(files(i).folder, files(i).name), 'TextType', 'string');
    qc = sum(H.Q_coll_Wh) / 1000;
    flows = qc - sum(H.Q_load_net_Wh) / 1000 - sum(H.Q_loss_Wh) / 1000;
    dE = H.E_stored_kWh(end) - H.E_stored_initial_kWh(1);
    absc = abs(dE - flows);
    rows(end+1, :) = {string(files(i).name), sum(H.over_limit_s) / 3600, absc, absc / max(qc, 1e-12) * 100, ...
                      (sum(H.shield_water_s) + sum(H.shield_pcm_s)) / 3600, sum(H.Edel_Wh) / 1000}; %#ok<AGROW>
end
G = cell2table(rows, 'VariableNames', {'file', 'hard_limit_h', 'closure_kWh', 'closure_pct', 'shield_h', 'E_del45_kWh'});
G.zero_hard = G.hard_limit_h == 0;
G.closed = G.closure_pct <= 1e-6;
writetable(G, fullfile(out, 'm3_gate.csv'));
pass = all(G.zero_hard) && all(G.closed);
fid = fopen(fullfile(out, 'm3_gate.txt'), 'w');
fprintf(fid, 'M3 gate (plan, Objective 3 checkpoint 3): %s\n', ternary(pass, 'PASS', 'FAIL'));
fprintf(fid, 'records %d | zero hard-limit hours %d | energy closed %d\n', height(G), sum(G.zero_hard), sum(G.closed));
fprintf(fid, 'largest closure %.3g kWh (%.3g %% of collector gain)\n', max(G.closure_kWh), max(G.closure_pct));
fprintf(fid, 'MATLAB %s\n', version);
fclose(fid);
type(fullfile(out, 'm3_gate.txt'));

% ---------------------------------------------------------------- locked-test days
for r = 0:3
    pol = dir(fullfile(base, 'l16', 'hourly', sprintf('test_r%d_2008_policy_*.csv', r)));
    if isempty(pol), pol = dir(fullfile(base, 'l16', 'hourly', sprintf('test_r%d_2008_explore*.csv', r))); end   % exploratory arm
    if isempty(pol), polName = 'B0'; else, polName = erase(erase(pol(1).name, sprintf('test_r%d_2008_', r)), '.csv'); end
    f = figure('Visible', 'off', 'Position', [40 40 1700 1050]); set(f, 'Color', 'w');
    tl = tiledlayout(f, 3, 5, 'TileSpacing', 'compact');
    title(tl, sprintf('Regime %d - locked test 2006-2010 (selected days of 2008): %s vs MPC vs near-oracle', r, polName));
    P = readtable(fullfile(base, 'l16', 'hourly', sprintf('test_r%d_2008_%s.csv', r, polName)), 'TextType', 'string');
    M = readtable(fullfile(base, 'l16', 'hourly', sprintf('test_r%d_2008_B3.csv', r)), 'TextType', 'string');
    O = readtable(fullfile(base, 'l16', 'hourly', sprintf('test_r%d_2008_oracle_shield.csv', r)), 'TextType', 'string');
    [g, dd] = findgroups(P.local_date);
    I = splitapply(@sum, P.GHI_Wm2, g); Ta = splitapply(@mean, P.T_amb_C, g);
    V = splitapply(@(x) std(diff(x)), P.GHI_Wm2, g);
    [~, a] = max(I); [~, b] = min(I); [~, c] = max(V); [~, dmin] = min(Ta); [~, dmax] = max(Ta);
    pick = {dd(a), 'clearest'; dd(b), 'no sun'; dd(c), 'variable cloud'; dd(dmin), 'coldest'; dd(dmax), 'hottest'};
    for j = 1:5
        m = P.local_date == pick{j, 1}; h = 0:sum(m) - 1;
        nexttile(j); hold on; grid on;
        plot(h, P.GHI_Wm2(m), 'k', 'LineWidth', 1.3);
        if ismember('fc_mean_Wm2', P.Properties.VariableNames)
            fill([h fliplr(h)], [P.fc_q10_Wm2(m)' fliplr(P.fc_q90_Wm2(m)')], [0.3 0.5 0.9], 'FaceAlpha', 0.2, 'EdgeColor', 'none');
            plot(h, P.fc_mean_Wm2(m), 'Color', [0.2 0.4 0.85]);
        end
        title(sprintf('%s (%s)', pick{j, 2}, pick{j, 1})); ylabel('GHI (W/m2)');
        nexttile(j + 5); hold on; grid on;
        plot(h, P.T_top(m), 'Color', [0.85 0.35 0.1], 'LineWidth', 1.4); plot(h, M.T_top(m), 'Color', [0.2 0.6 0.3]);
        plot(h, O.T_top(m), 'Color', [0.5 0.5 0.5], 'LineStyle', '--'); plot(h, P.T_pcm(m), ':', 'Color', [0.85 0.35 0.1]);
        yline(72, ':'); yline(62, ':'); ylabel('C');
        if j == 1, legend({'policy top', 'MPC top', 'near-oracle top', 'policy PCM'}, 'Location', 'best'); end
        nexttile(j + 10); hold on; grid on;
        stairs(h, P.action(m) + 0.04, 'Color', [0.85 0.35 0.1]); stairs(h, M.action(m), 'Color', [0.2 0.6 0.3]);
        stairs(h, O.action(m) - 0.04, 'Color', [0.5 0.5 0.5]); ylim([-0.2 1.2]); xlabel('local hour'); ylabel('1 = enable');
    end
    exportgraphics(f, fullfile(fig, sprintf('m3_test_regime%d.png', r)), 'Resolution', 100); close(f);
end

% ---------------------------------------------------------------- edge cases with the B0 fallback
cases = ["pyr_noise_20", "pyr_dead", "pyr_stuck", "stale_3h", "restart"];
for r = 0:3
    f = figure('Visible', 'off', 'Position', [40 40 1700 700]); set(f, 'Color', 'w');
    tl = tiledlayout(f, 2, numel(cases), 'TileSpacing', 'compact');
    title(tl, sprintf('Regime %d - edge cases (validation 2020): deployed controller, fallback hours shaded', r));
    for j = 1:numel(cases)
        d = dir(fullfile(base, 'l16', 'hourly_stress', sprintf('%s_r%d_2020_policy_*.csv', cases(j), r)));
        if isempty(d), d = dir(fullfile(base, 'l16', 'hourly_stress', sprintf('%s_r%d_2020_explore*.csv', cases(j), r))); end
        if isempty(d), d = dir(fullfile(base, 'l16', 'hourly_stress', sprintf('%s_r%d_2020_B0.csv', cases(j), r))); end
        if isempty(d), continue; end
        H = readtable(fullfile(d(1).folder, d(1).name), 'TextType', 'string');
        w = 2950:3400; w = w(w <= height(H));
        nexttile(j); hold on; grid on;
        area(w, H.fallback(w) * 80, 'FaceColor', [0.95 0.8 0.5], 'EdgeColor', 'none');
        plot(w, H.T_top(w), 'Color', [0.85 0.35 0.1]); plot(w, H.T_pcm(w), ':', 'Color', [0.85 0.35 0.1]);
        title(cases(j)); ylabel('C'); ylim([0 80]);
        nexttile(j + numel(cases)); hold on; grid on;
        stairs(w, H.action(w), 'k'); ylim([-0.2 1.2]); xlabel('hour of year'); ylabel('1 = enable');
        text(w(1), 1.1, sprintf('fallback hours in year: %d', sum(H.fallback)), 'FontSize', 8);
    end
    exportgraphics(f, fullfile(fig, sprintf('m3_edge_regime%d.png', r)), 'Resolution', 100); close(f);
end
end

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end

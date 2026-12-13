%% PI-DeepCFD One-Click Demo (MathWorks Challenge Project 252)
% Compares a Data-Only Multi-Head U-Net against a Physics-Informed U-Net
% (PI-DeepCFD) on unseen 2D obstacle geometries with zero post-processing.

clear; close all; clc;

rootDir    = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'src'));
sampleFile = fullfile(rootDir, 'data', 'sample', 'deepcfd_sample.mat');
dataModel  = fullfile(rootDir, 'models', 'deepcfd_data_best.mat');
pinnModel  = fullfile(rootDir, 'models', 'deepcfd_pinn_best.mat');
resDir     = fullfile(rootDir, 'results');
if ~isfolder(resDir), mkdir(resDir); end

assert(isfile(sampleFile), 'Missing sample data: %s', sampleFile);
assert(isfile(dataModel),  'Missing baseline model: %s', dataModel);
assert(isfile(pinnModel),  'Missing PINN model: %s', pinnModel);

%% 1. Load Unseen Sample Geometries & Pretrained Models
S = load(sampleFile);
if isfield(S, 'sampleX')
    X = single(S.sampleX);
    Y = double(S.sampleY);
else
    X = single(S.dataX);
    Y = double(S.dataY);
    X(:, :, 1, :) = max(X(:, :, 1, :), single(0)); % Safety clamp for raw SDF1
end
N = size(X, 4);

Mdata  = load(dataModel);
Mpinn  = load(pinnModel);
phys   = Mpinn.physCfg;
useGPU = canUseGPU();
if useGPU
    gInfo = gpuDevice;
    hwStr = sprintf('%s (GPU)', gInfo.Name);
else
    hwStr = 'CPU';
end

fprintf('=== PI-DeepCFD Demo (%d Unseen Geometries | %s | MATLAB R%s) ===\n', ...
    N, hwStr, version('-release'));

%% 2. Compute OpenFOAM Ground-Truth Reference Residuals & Run Neural Inference
fReg = round(X(:, :, 2, :));
isF  = (fReg == 1);
Mask = isF(2:end-1,2:end-1,:,:) & isF(1:end-2,2:end-1,:,:) & isF(3:end,2:end-1,:,:) & ...
       isF(2:end-1,1:end-2,:,:) & isF(2:end-1,3:end,:,:);
[refDivRMS, refMomRMS] = computePdeMetrics(Y, Mask, phys);

[YpData, mData] = runInference(Mdata.netCPU, Mdata.normStats, X, Y, phys, useGPU);
[YpPinn, mPinn] = runInference(Mpinn.netCPU, Mpinn.normStats, X, Y, phys, useGPU);
avgMs = 0.5 * (mData.msPerCase + mPinn.msPerCase);

fprintf('\n%-20s | %-13s | %-14s | %-14s | %-14s\n', ...
    'Metric (Sample Set)', 'OpenFOAM Ref.', 'Data-Only', 'PI-DeepCFD', 'PI vs. Data');
fprintf('%s\n', repmat('-', 1, 86));
fprintf('%-20s | %-13s | %.5f / %.4f | %.5f / %.4f | %+.4f R^2\n', 'Ux  (RMSE / R^2)', ...
    'Ground Truth', mData.rmse(1), mData.r2(1), mPinn.rmse(1), mPinn.r2(1), mPinn.r2(1) - mData.r2(1));
fprintf('%-20s | %-13s | %.5f / %.4f | %.5f / %.4f | %+.4f R^2\n', 'Uy  (RMSE / R^2)', ...
    'Ground Truth', mData.rmse(2), mData.r2(2), mPinn.rmse(2), mPinn.r2(2), mPinn.r2(2) - mData.r2(2));
fprintf('%-20s | %-13s | %.5f / %.4f | %.5f / %.4f | %+.4f R^2\n', 'P   (RMSE / R^2)', ...
    'Ground Truth', mData.rmse(3), mData.r2(3), mPinn.rmse(3), mPinn.r2(3), mPinn.r2(3) - mData.r2(3));
fprintf('%-20s | %.4e    | %.4e     | %.4e     | %.1f%% lower\n', 'Continuity RMS', ...
    refDivRMS, mData.divRMS, mPinn.divRMS, 100 * (1 - mPinn.divRMS / mData.divRMS));
fprintf('%-20s | %.4e    | %.4e     | %.4e     | %.1f%% lower\n', 'Momentum RMS', ...
    refMomRMS, mData.momRMS, mPinn.momRMS, 100 * (1 - mPinn.momRMS / mData.momRMS));
fprintf('%-20s | ~10-60 s (CPU)| %6.2f ms/case | %6.2f ms/case | Equivalent*\n', 'Solve / Inference', ...
    mData.msPerCase, mPinn.msPerCase);
fprintf('%s\n', repmat('-', 1, 86));
fprintf('*Hardware: %s (MATLAB R%s). Data-Only and PI-DeepCFD share an identical\n', hwStr, version('-release'));
fprintf(' architecture and have equivalent inference cost (~%.2f ms/shape).\n', avgMs);
fprintf('*OpenFOAM reference residuals are non-zero due to finite-difference grid\n');
fprintf(' discretization error on the uniform 79x172 stencil.\n\n');

%% 3. Figure 1: Ground Truth vs. PI-DeepCFD vs. Absolute Error (Geometry 1)
k = 1;
fReg1 = round(X(:, :, 2, k));
solid = (fReg1 == 0);
names = {'U_x (m/s)', 'U_y (m/s)', 'Kinematic Pressure p'};

fig1 = figure('Name', 'PI-DeepCFD Flow Field Comparison', 'Position', [60 60 1280 720], 'Color', 'w');
for ch = 1:3
    Timg = Y(:, :, ch, k);      Timg(solid) = NaN;
    Pimg = YpPinn(:, :, ch, k); Pimg(solid) = NaN;
    Eimg = abs(Pimg - Timg);    Eimg(solid) = NaN;
    cLim = [min(Timg(:)), max(Timg(:))];

    subplot(3, 3, (ch-1)*3 + 1);
    imagesc(Timg); axis image off; clim(cLim); colorbar;
    title([names{ch} ' (OpenFOAM CFD)']);

    subplot(3, 3, (ch-1)*3 + 2);
    imagesc(Pimg); axis image off; clim(cLim); colorbar;
    title([names{ch} ' (PI-DeepCFD)']);

    subplot(3, 3, (ch-1)*3 + 3);
    imagesc(Eimg); axis image off; colorbar;
    title([names{ch} ' |Absolute Error|']);
end
colormap(turbo);
sgtitle('Unseen Obstacle Geometry: OpenFOAM Ground Truth vs. PI-DeepCFD Prediction', 'FontWeight', 'bold');
exportgraphics(fig1, fullfile(resDir, 'field_comparison.png'), 'Resolution', 200);

%% 4. Figure 2: Mass-Conservation Map (Data-Only vs. PI-DeepCFD)
divData = abs(computeDivMap(YpData(:, :, :, k), phys));
divPinn = abs(computeDivMap(YpPinn(:, :, :, k), phys));
isF1    = (fReg1 == 1);
maskInt = isF1(2:end-1,2:end-1) & isF1(1:end-2,2:end-1) & isF1(3:end,2:end-1) & ...
          isF1(2:end-1,1:end-2) & isF1(2:end-1,3:end);
divData(~maskInt) = NaN;
divPinn(~maskInt) = NaN;
cMax = prctile(divData(maskInt), 98);

fig2 = figure('Name', 'Physics Ablation: Mass Conservation', 'Position', [100 120 1150 420], 'Color', 'w');
subplot(1, 2, 1);
imagesc(divData); axis image off; clim([0 cMax]); colorbar;
title(sprintf('Data-Only U-Net |\\nabla \\cdot u| (RMS = %.3e)', mData.divRMS));

subplot(1, 2, 2);
imagesc(divPinn); axis image off; clim([0 cMax]); colorbar;
title(sprintf('PI-DeepCFD |\\nabla \\cdot u| (RMS = %.3e)', mPinn.divRMS));
colormap(turbo);
sgtitle('Local Mass Conservation Residual on Unseen Geometry', 'FontWeight', 'bold');
exportgraphics(fig2, fullfile(resDir, 'physics_ablation.png'), 'Resolution', 200);

fprintf('Saved figures to: %s\n', resDir);

%% Local Helper Functions
function [Ypred, metrics] = runInference(net, ns, X, Y, phys, useGPU)
if useGPU, net = dlupdate(@gpuArray, net); end
N = size(X, 4);
fReg = round(X(:, :, 2, :));
Xn   = (X - ns.xMean) ./ ns.xStd;
Xpad = [Xn; Xn(end, :, :, :)];
Xpad = [Xpad, repmat(Xpad(:, end, :, :), 1, 4, 1, 1)];
if useGPU, Xpad = gpuArray(Xpad); end
dlXpad = dlarray(Xpad, 'SSCB');

% Warm-up passes for stable timing
for w = 1:5
    predict(net, dlXpad);
end
if useGPU, wait(gpuDevice); end

nRuns = 20;
t0 = tic;
for r = 1:nRuns
    YpPad = predict(net, dlXpad);
end
if useGPU, wait(gpuDevice); end
elapsed = toc(t0) / nRuns;

Ypred = double(gather(extractdata(YpPad(1:79, 1:172, :, :)))) .* double(ns.yStd) + double(ns.yMean);
nsM   = double(fReg ~= 0);
Ypred = Ypred .* nsM;

nCells = sum(nsM, 'all');
rmse = zeros(1, 3); r2 = zeros(1, 3);
for ch = 1:3
    yT = Y(:, :, ch, :);
    yP = Ypred(:, :, ch, :);
    mu = sum(yT .* nsM, 'all') / nCells;
    se = sum(((yP - yT) .* nsM).^2, 'all');
    st = sum(((yT - mu) .* nsM).^2, 'all');
    rmse(ch) = sqrt(se / nCells);
    r2(ch)   = 1 - se / st;
end

isF  = (fReg == 1);
Mask = isF(2:end-1,2:end-1,:,:) & isF(1:end-2,2:end-1,:,:) & isF(3:end,2:end-1,:,:) & ...
       isF(2:end-1,1:end-2,:,:) & isF(2:end-1,3:end,:,:);
[divRMS, momRMS] = computePdeMetrics(Ypred, Mask, phys);

metrics.rmse      = rmse;
metrics.r2        = r2;
metrics.divRMS    = divRMS;
metrics.momRMS    = momRMS;
metrics.msPerCase = 1000 * elapsed / N;
end

function divMap = computeDivMap(Y1, phys)
dx = double(phys.dx); dy = double(phys.dy); ys = double(phys.ySign);
divMap = (Y1(2:end-1, 3:end, 1) - Y1(2:end-1, 1:end-2, 1)) / (2 * dx) ...
       + ys * (Y1(3:end, 2:end-1, 2) - Y1(1:end-2, 2:end-1, 2)) / (2 * dy);
end

function [rmsDiv, rmsMom] = computePdeMetrics(Y, M, phys)
dx = double(phys.dx); dy = double(phys.dy); ys = double(phys.ySign);
invRho = double(phys.invRho); nu = double(phys.nu);
Ux = Y(:,:,1,:); Uy = Y(:,:,2,:); P = Y(:,:,3,:);
Uxc = Ux(2:end-1,2:end-1,:,:); Uyc = Uy(2:end-1,2:end-1,:,:);

dUxdx = (Ux(2:end-1,3:end,:,:) - Ux(2:end-1,1:end-2,:,:)) / (2*dx);
dUxdy = ys * (Ux(3:end,2:end-1,:,:) - Ux(1:end-2,2:end-1,:,:)) / (2*dy);
dUydx = (Uy(2:end-1,3:end,:,:) - Uy(2:end-1,1:end-2,:,:)) / (2*dx);
dUydy = ys * (Uy(3:end,2:end-1,:,:) - Uy(1:end-2,2:end-1,:,:)) / (2*dy);
dPdx  = (P(2:end-1,3:end,:,:)  - P(2:end-1,1:end-2,:,:))  / (2*dx);
dPdy  = ys * (P(3:end,2:end-1,:,:)  - P(1:end-2,2:end-1,:,:))  / (2*dy);
lapUx = (Ux(2:end-1,3:end,:,:) - 2*Uxc + Ux(2:end-1,1:end-2,:,:))/(dx^2) + ...
        (Ux(3:end,2:end-1,:,:) - 2*Uxc + Ux(1:end-2,2:end-1,:,:))/(dy^2);
lapUy = (Uy(2:end-1,3:end,:,:) - 2*Uyc + Uy(2:end-1,1:end-2,:,:))/(dx^2) + ...
        (Uy(3:end,2:end-1,:,:) - 2*Uyc + Uy(1:end-2,2:end-1,:,:))/(dy^2);

div  = dUxdx + dUydy;
momX = Uxc.*dUxdx + Uyc.*dUxdy + invRho*dPdx - nu*lapUx;
momY = Uxc.*dUydx + Uyc.*dUydy + invRho*dPdy - nu*lapUy;
rmsDiv = sqrt(mean(div(M).^2));
rmsMom = sqrt(mean(0.5 * (momX(M).^2 + momY(M).^2)));
end
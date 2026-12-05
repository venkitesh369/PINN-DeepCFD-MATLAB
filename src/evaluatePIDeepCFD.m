function results = evaluatePIDeepCFD(modelFile, plotIdx, cleanMatFile)
% Usage:
%   evaluatePIDeepCFD('deepcfd_data_best.mat', 1);
%   evaluatePIDeepCFD('deepcfd_pinn_best.mat', 1);

if nargin < 2, plotIdx = 1; end
if nargin < 3, cleanMatFile = 'deepcfd_clean.mat'; end

M = load(modelFile);
S = load(cleanMatFile, 'dataX', 'dataY');
net     = M.netCPU;
ns      = M.normStats;
phys    = M.physCfg;
testIdx = M.split.testIdx;
useGPU  = canUseGPU();
if useGPU, net = dlupdate(@gpuArray, net); end

Xte = single(S.dataX(:, :, :, testIdx));
Yte = double(S.dataY(:, :, :, testIdx));
Nte = numel(testIdx);

YpredAll = zeros(size(Yte));
t0 = tic;
bs = 16;
for b0 = 1:bs:Nte
    b1    = min(b0 + bs - 1, Nte);
    XbRaw = Xte(:, :, :, b0:b1);
    fReg  = round(XbRaw(:, :, 2, :));
    Xn    = (XbRaw - ns.xMean) ./ ns.xStd;
    XbPad = [Xn; Xn(end, :, :, :)];
    XbPad = [XbPad, repmat(XbPad(:, end, :, :), 1, 4, 1, 1)];
    if useGPU, XbPad = gpuArray(XbPad); end

    YpPad = predict(net, dlarray(XbPad, 'SSCB'));
    Yp    = double(gather(extractdata(YpPad(1:79, 1:172, :, :)))) .* double(ns.yStd) + double(ns.yMean);
    YpredAll(:, :, :, b0:b1) = Yp .* double(fReg ~= 0);
end
inferSec = toc(t0);

fRegAll = round(Xte(:, :, 2, :));
nsM     = double(fRegAll ~= 0);
nCells  = sum(nsM, 'all');
names   = {'Ux', 'Uy', 'Pressure'};
rmseCh  = zeros(1, 3); r2Ch = zeros(1, 3);

fprintf('\n===== Test Benchmark (%d Unseen Geometries): %s =====\n', Nte, modelFile);
for ch = 1:3
    yT = Yte(:, :, ch, :);
    yP = YpredAll(:, :, ch, :);
    mu = sum(yT .* nsM, 'all') / nCells;
    se = sum(((yP - yT) .* nsM).^2, 'all');
    st = sum(((yT - mu) .* nsM).^2, 'all');
    rmseCh(ch) = sqrt(se / nCells);
    r2Ch(ch)   = 1 - se / st;
    fprintf('  %-8s | RMSE = %.5f | R^2 = %.5f\n', names{ch}, rmseCh(ch), r2Ch(ch));
end

% Continuity & Momentum PDE residuals on interior fluid stencils
isF = (fRegAll == 1);
Mask = isF(2:end-1, 2:end-1, :, :) & isF(1:end-2, 2:end-1, :, :) & isF(3:end, 2:end-1, :, :) & ...
       isF(2:end-1, 1:end-2, :, :) & isF(2:end-1, 3:end, :, :);
[rmsDivP, rmsMomP] = computePdeRms(YpredAll, Mask, phys);
[rmsDivT, rmsMomT] = computePdeRms(Yte,      Mask, phys);

fprintf('  Continuity RMS | Pred = %.4e | OpenFOAM CFD = %.4e\n', rmsDivP, rmsDivT);
fprintf('  Momentum   RMS | Pred = %.4e | OpenFOAM CFD = %.4e\n', rmsMomP, rmsMomT);
fprintf('  Inference time | %.2f ms / geometry (%.2f s total for %d shapes)\n', ...
    1000 * inferSec / Nte, inferSec, Nte);

results.rmseCh  = rmseCh;  results.r2Ch    = r2Ch;
results.rmsDivP = rmsDivP; results.rmsDivT = rmsDivT;
results.rmsMomP = rmsMomP; results.rmsMomT = rmsMomT;

% Visual 3x3 comparison for one unseen obstacle geometry
k = min(max(1, plotIdx), Nte);
solid = (fRegAll(:, :, 1, k) == 0);
figure('Name', sprintf('%s - Test Geometry %d', modelFile, k), 'Position', [80 80 1250 700]);
for ch = 1:3
    Timg = Yte(:, :, ch, k);      Timg(solid) = NaN;
    Pimg = YpredAll(:, :, ch, k); Pimg(solid) = NaN;
    Eimg = abs(Pimg - Timg);      Eimg(solid) = NaN;
    cLim = [min(Timg(:)), max(Timg(:))];

    subplot(3, 3, (ch-1)*3 + 1);
    imagesc(Timg); axis image off; clim(cLim); colorbar; title([names{ch} ' (OpenFOAM CFD)']);
    subplot(3, 3, (ch-1)*3 + 2);
    imagesc(Pimg); axis image off; clim(cLim); colorbar; title([names{ch} ' (Prediction)']);
    subplot(3, 3, (ch-1)*3 + 3);
    imagesc(Eimg); axis image off; colorbar; title([names{ch} ' |Error|']);
end
colormap(turbo);
end

function [rmsDiv, rmsMom] = computePdeRms(Y, M, phys)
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
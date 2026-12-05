function [net, normStats, split] = trainPIDeepCFD(mode, trainFrac, cleanMatFile)
% Usage:
%   trainPIDeepCFD('data');         % Baseline Data-Only U-Net
%   trainPIDeepCFD('pinn');         % Physics-Informed U-Net (Data + Steady NS PDEs)
%   trainPIDeepCFD('pinn', 0.25);   % Optional low-data regime ablation

if nargin < 1, mode = 'pinn'; end
if nargin < 2, trainFrac = 1.0; end
if nargin < 3, cleanMatFile = 'deepcfd_clean.mat'; end

assert(isfile(cleanMatFile), 'Run prepareDeepCFD() first to create %s', cleanMatFile);
S = load(cleanMatFile, 'dataX', 'dataY', 'physCfg');
dataX   = single(S.dataX);
dataY   = single(S.dataY);
physCfg = S.physCfg;
[Ny, Nx, ~, Ns] = size(dataX);
assert(Ny == 79 && Nx == 172, 'Expected [79 x 172 x 3 x N]');

% Fixed deterministic 70% train / 15% val / 15% unseen test geometry split
rng(42, 'twister');
perm    = randperm(Ns);
nTrFull = round(0.70 * Ns);
nVal    = round(0.15 * Ns);
trPool  = perm(1:nTrFull);
valIdx  = perm(nTrFull+1 : nTrFull+nVal);
testIdx = perm(nTrFull+nVal+1 : end);

nTrUse   = max(16, round(trainFrac * numel(trPool)));
trainIdx = trPool(1:nTrUse);

split.trainIdx = trainIdx;
split.valIdx   = valIdx;
split.testIdx  = testIdx;

% Save a small 5-geometry UNSEEN test sample for the MathWorks one-click demo
if ~isfile('deepcfd_sample.mat')
    sampleIdx = testIdx(1:min(5, numel(testIdx)));
    sampleX = dataX(:, :, :, sampleIdx);
    sampleY = dataY(:, :, :, sampleIdx);
    save('deepcfd_sample.mat', 'sampleX', 'sampleY', 'physCfg');
end

% Channel normalization on TRAINING set only (zero leakage)
Xtr = dataX(:, :, :, trainIdx);
Ytr = dataY(:, :, :, trainIdx);
normStats.xMean = reshape(mean(Xtr, [1 2 4]), [1 1 3 1]);
normStats.xStd  = reshape(std(Xtr, 0, [1 2 4]) + 1e-6, [1 1 3 1]);
normStats.yMean = reshape(mean(Ytr, [1 2 4]), [1 1 3 1]);
normStats.yStd  = reshape(std(Ytr, 0, [1 2 4]) + 1e-6, [1 1 3 1]);

cfg.useGPU     = canUseGPU();
cfg.mode       = lower(mode);
cfg.numEpochs  = 120;
cfg.batchSize  = 16;
cfg.lrStart    = 1e-3;
cfg.lrEnd      = 5e-5;
cfg.clipNorm   = 2.0;
cfg.physWarmup = 15;
cfg.physRamp   = 15;
if strcmpi(mode, 'pinn')
    cfg.wContTarget = 0.20;
    cfg.wMomTarget  = 0.05;
else
    cfg.wContTarget = 0.0;
    cfg.wMomTarget  = 0.0;
end

tag = '';
if trainFrac < 0.999, tag = sprintf('_f%02d', round(100*trainFrac)); end
saveName = sprintf('deepcfd_%s%s_best.mat', cfg.mode, tag);

net = buildPIUNet(32);
if cfg.useGPU
    net = dlupdate(@gpuArray, net);
    nsGPU.xMean = gpuArray(normStats.xMean);
    nsGPU.xStd  = gpuArray(normStats.xStd);
    nsGPU.yMean = gpuArray(normStats.yMean);
    nsGPU.yStd  = gpuArray(normStats.yStd);
else
    nsGPU = normStats;
end

fprintf('[%s] Train=%d | Val=%d | Test=%d | GPU=%d | wCont=%.2f, wMom=%.2f\n', ...
    upper(cfg.mode), numel(trainIdx), numel(valIdx), numel(testIdx), cfg.useGPU, cfg.wContTarget, cfg.wMomTarget);

avgGrad = []; avgSqGrad = [];
iter = 0; bestVal = inf;
history = struct('trainData', [], 'trainCont', [], 'trainMom', [], 'valRMSE', [], 'valDiv', []);
t0 = tic;

for ep = 1:cfg.numEpochs
    lr   = cfg.lrEnd + 0.5 * (cfg.lrStart - cfg.lrEnd) * (1 + cos(pi * (ep - 1) / cfg.numEpochs));
    ramp = min(1, max(0, (ep - cfg.physWarmup) / cfg.physRamp));
    cfg.wCont = single(cfg.wContTarget * ramp);
    cfg.wMom  = single(cfg.wMomTarget  * ramp);

    ord = trainIdx(randperm(numel(trainIdx)));
    epData = 0; epCont = 0; epMom = 0; nBat = 0;

    for b0 = 1:cfg.batchSize:numel(ord)
        bIdx = ord(b0 : min(b0 + cfg.batchSize - 1, numel(ord)));
        if numel(bIdx) < 2, continue; end

        XbRaw = dataX(:, :, :, bIdx);
        Yb    = dataY(:, :, :, bIdx);
        fReg  = round(XbRaw(:, :, 2, :));
        XbPad = padGrid80x176((XbRaw - normStats.xMean) ./ normStats.xStd);

        if cfg.useGPU
            XbPad = gpuArray(XbPad);
            Yb    = gpuArray(Yb);
            fReg  = gpuArray(fReg);
        end
        XbPad = dlarray(XbPad, 'SSCB');

        iter = iter + 1;
        [~, grads, state, st] = dlfeval(@lossPIUNet, net, XbPad, Yb, fReg, nsGPU, physCfg, cfg);
        [grads, gn] = clipGradsTable(grads, cfg.clipNorm);
        if isfinite(gn)
            net.State = state;
            [net, avgGrad, avgSqGrad] = adamupdate(net, grads, avgGrad, avgSqGrad, iter, lr);
        end

        epData = epData + st.data;
        epCont = epCont + st.cont;
        epMom  = epMom  + st.mom;
        nBat   = nBat + 1;
    end

    epData = epData / nBat; epCont = epCont / nBat; epMom = epMom / nBat;
    [valRMSE, valR2, valDiv] = evalSplit(net, dataX, dataY, valIdx, normStats, physCfg, cfg);

    history.trainData(ep) = epData;
    history.trainCont(ep) = epCont;
    history.trainMom(ep)  = epMom;
    history.valRMSE(ep)   = valRMSE;
    history.valDiv(ep)    = valDiv;

    if mod(ep, 5) == 0 || ep == 1 || ep == cfg.numEpochs
        fprintf('Ep %3d/%3d | %4.1fm | LR %.1e | Data %.4f | Cont %.4f | Mom %.4f | Val RMSE %.5f | R2 [%.4f %.4f %.4f] | Div %.3e\n', ...
            ep, cfg.numEpochs, toc(t0)/60, lr, epData, epCont, epMom, valRMSE, valR2(1), valR2(2), valR2(3), valDiv);
    end

    if (strcmpi(cfg.mode, 'data') || ep >= cfg.physWarmup + cfg.physRamp) && valRMSE < bestVal
        bestVal = valRMSE;
        netCPU = dlupdate(@gather, net);
        save(saveName, 'netCPU', 'normStats', 'physCfg', 'split', 'cfg', 'history', 'bestVal');
    end
end
fprintf('Done in %.1f min. Best Val RMSE: %.5f saved to %s\n', toc(t0)/60, bestVal, saveName);
end

function [totalLoss, grads, state, stats] = lossPIUNet(net, XbPad, Yb, flowReg, ns, phys, cfg)
[YPredPad, state] = forward(net, XbPad);
YPredNorm = YPredPad(1:79, 1:172, :, :);

% Denormalize & hard-mask solid obstacle (label 0) to zero
YPred    = YPredNorm .* ns.yStd + ns.yMean;
notSolid = single(flowReg ~= 0);
YPred    = YPred .* notSolid;

% 1. Channel-balanced supervised MSE over all fluid & boundary cells
err      = ((YPred - Yb) ./ ns.yStd) .* notSolid;
nActive  = max(sum(notSolid, 'all'), single(1)) * single(3);
lossData = sum(err.^2, 'all') / nActive;

totalLoss = lossData;
cStat = 0; mStat = 0;

% 2. Steady 2D Navier-Stokes PDE residuals on strictly interior 5-point fluid stencils
if cfg.wCont > 0 || cfg.wMom > 0
    isF = (flowReg == 1);
    M   = single(isF(2:end-1, 2:end-1, :, :) & isF(1:end-2, 2:end-1, :, :) & isF(3:end, 2:end-1, :, :) & ...
                 isF(2:end-1, 1:end-2, :, :) & isF(2:end-1, 3:end, :, :));
    nPde = max(sum(M, 'all'), single(1));

    Ux = YPred(:, :, 1, :);
    Uy = YPred(:, :, 2, :);
    P  = YPred(:, :, 3, :);

    dx = phys.dx; dy = phys.dy; ys = phys.ySign;
    dUxdx = (Ux(2:end-1, 3:end, :, :) - Ux(2:end-1, 1:end-2, :, :)) / (2 * dx);
    dUxdy = ys * (Ux(3:end, 2:end-1, :, :) - Ux(1:end-2, 2:end-1, :, :)) / (2 * dy);
    dUydx = (Uy(2:end-1, 3:end, :, :) - Uy(2:end-1, 1:end-2, :, :)) / (2 * dx);
    dUydy = ys * (Uy(3:end, 2:end-1, :, :) - Uy(1:end-2, 2:end-1, :, :)) / (2 * dy);

    resCont  = dUxdx + dUydy;
    lossCont = sum((resCont.^2) .* M, 'all') / (nPde * phys.contScale);
    totalLoss = totalLoss + cfg.wCont * lossCont;
    cStat = double(gather(extractdata(lossCont)));

    if cfg.wMom > 0
        Uxc  = Ux(2:end-1, 2:end-1, :, :);
        Uyc  = Uy(2:end-1, 2:end-1, :, :);
        dPdx = (P(2:end-1, 3:end, :, :) - P(2:end-1, 1:end-2, :, :)) / (2 * dx);
        dPdy = ys * (P(3:end, 2:end-1, :, :) - P(1:end-2, 2:end-1, :, :)) / (2 * dy);

        lapUx = (Ux(2:end-1, 3:end, :, :) - 2*Uxc + Ux(2:end-1, 1:end-2, :, :)) / (dx^2) ...
              + (Ux(3:end, 2:end-1, :, :) - 2*Uxc + Ux(1:end-2, 2:end-1, :, :)) / (dy^2);
        lapUy = (Uy(2:end-1, 3:end, :, :) - 2*Uyc + Uy(2:end-1, 1:end-2, :, :)) / (dx^2) ...
              + (Uy(3:end, 2:end-1, :, :) - 2*Uyc + Uy(1:end-2, 2:end-1, :, :)) / (dy^2);

        resMomX = Uxc .* dUxdx + Uyc .* dUxdy + phys.invRho * dPdx - phys.nu * lapUx;
        resMomY = Uxc .* dUydx + Uyc .* dUydy + phys.invRho * dPdy - phys.nu * lapUy;
        lossMom = sum((resMomX.^2 + resMomY.^2) .* M, 'all') / (2 * nPde * phys.momScale);
        totalLoss = totalLoss + cfg.wMom * lossMom;
        mStat = double(gather(extractdata(lossMom)));
    end
end

grads = dlgradient(totalLoss, net.Learnables);
stats.data = double(gather(extractdata(lossData)));
stats.cont = cStat;
stats.mom  = mStat;
end

function [meanRMSE, R2ch, meanDiv] = evalSplit(net, dataX, dataY, idx, ns, phys, cfg)
fRegAll = round(dataX(:, :, 2, idx));
nsAll   = double(fRegAll ~= 0);
nCells  = sum(nsAll, 'all');
yChMean = zeros(1, 3);
for ch = 1:3
    yChMean(ch) = sum(double(dataY(:,:,ch,idx)) .* nsAll, 'all') / max(nCells, 1);
end

sqCh = zeros(1, 3); ssTot = zeros(1, 3);
divSq = 0; divN = 0;

for b0 = 1:cfg.batchSize:numel(idx)
    bIdx  = idx(b0 : min(b0 + cfg.batchSize - 1, numel(idx)));
    XbRaw = dataX(:, :, :, bIdx);
    Yb    = double(dataY(:, :, :, bIdx));
    fReg  = round(XbRaw(:, :, 2, :));
    XbPad = padGrid80x176((XbRaw - ns.xMean) ./ ns.xStd);
    if cfg.useGPU, XbPad = gpuArray(XbPad); end

    YpPad = predict(net, dlarray(XbPad, 'SSCB'));
    Yp    = double(gather(extractdata(YpPad(1:79, 1:172, :, :)))) .* double(ns.yStd) + double(ns.yMean);
    nsM   = double(fReg ~= 0);
    Yp    = Yp .* nsM;

    for ch = 1:3
        e = (Yp(:,:,ch,:) - Yb(:,:,ch,:)) .* nsM;
        sqCh(ch)  = sqCh(ch)  + sum(e.^2, 'all');
        ssTot(ch) = ssTot(ch) + sum(((Yb(:,:,ch,:) - yChMean(ch)) .* nsM).^2, 'all');
    end

    isF = (fReg == 1);
    M   = isF(2:end-1, 2:end-1, :, :) & isF(1:end-2, 2:end-1, :, :) & isF(3:end, 2:end-1, :, :) & ...
          isF(2:end-1, 1:end-2, :, :) & isF(2:end-1, 3:end, :, :);
    dUxdx = (Yp(2:end-1, 3:end, 1, :) - Yp(2:end-1, 1:end-2, 1, :)) / (2 * double(phys.dx));
    dUydy = double(phys.ySign) * (Yp(3:end, 2:end-1, 2, :) - Yp(1:end-2, 2:end-1, 2, :)) / (2 * double(phys.dy));
    divSq = divSq + sum((dUxdx(M) + dUydy(M)).^2);
    divN  = divN  + sum(M, 'all');
end

rmseCh   = sqrt(sqCh / max(nCells, 1));
meanRMSE = mean(rmseCh);
R2ch     = 1 - sqCh ./ max(ssTot, 1e-12);
meanDiv  = sqrt(divSq / max(divN, 1));
end

function Xpad = padGrid80x176(X)
Xpad = [X; X(end, :, :, :)];
Xpad = [Xpad, repmat(Xpad(:, end, :, :), 1, 4, 1, 1)];
end

function [grads, totalNorm] = clipGradsTable(grads, maxNorm)
sq = 0;
for k = 1:height(grads)
    g = grads.Value{k};
    if ~isempty(g)
        sq = sq + double(gather(sum(extractdata(g).^2, 'all')));
    end
end
totalNorm = sqrt(sq);
if isfinite(totalNorm) && totalNorm > maxNorm
    scale = single(maxNorm / (totalNorm + 1e-6));
    for k = 1:height(grads)
        if ~isempty(grads.Value{k})
            grads.Value{k} = grads.Value{k} * scale;
        end
    end
end
end
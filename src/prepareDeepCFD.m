function prepareDeepCFD(rawDir, outFile, makeSample)
% PREPAREDEEPCFD Download (if needed), clean, and package the DeepCFD dataset.
%
% Usage:
%   prepareDeepCFD()                                      % default paths
%   prepareDeepCFD('data/raw', 'deepcfd_clean.mat')       % custom paths
%   prepareDeepCFD('data/raw', 'deepcfd_clean.mat', true) % also export 5-shape sample
%
% Raw dataset source (Ribeiro et al., 2020):
%   https://zenodo.org/records/3666056  (data.zip -> dataX.pkl, dataY.pkl)
%
% Requires a Python environment with NumPy configured in MATLAB (pyenv) to
% load the original Zenodo .pkl files.

if nargin < 1 || isempty(rawDir),     rawDir     = fullfile('data', 'raw'); end
if nargin < 2 || isempty(outFile),    outFile    = 'deepcfd_clean.mat';     end
if nargin < 3 || isempty(makeSample), makeSample = false;                   end

if ~exist(rawDir, 'dir')
    mkdir(rawDir);
end

%% 1. Locate extracted .pkl files, unzip local archive, or download from Zenodo
subX = dir(fullfile(rawDir, '**', 'dataX.pkl'));
subY = dir(fullfile(rawDir, '**', 'dataY.pkl'));

if isempty(subX) || isempty(subY)
    zipCandidates = [dir(fullfile(rawDir, '*.zip')); dir(fullfile('data', '*.zip'))];
    if ~isempty(zipCandidates)
        zipPath = fullfile(zipCandidates(1).folder, zipCandidates(1).name);
        fprintf('Found local archive %s. Extracting...\n', zipPath);
    else
        zipUrl  = 'https://zenodo.org/records/3666056/files/data.zip?download=1';
        zipPath = fullfile(rawDir, 'data.zip');
        fprintf('Raw DeepCFD files not found in "%s". Downloading data.zip from Zenodo...\n', rawDir);
        try
            websave(zipPath, zipUrl, weboptions('Timeout', 600));
        catch ME
            if isfile(zipPath), delete(zipPath); end
            rethrow(ME);
        end
        fprintf('Extracting %s...\n', zipPath);
    end
    unzip(zipPath, rawDir);

    subX = dir(fullfile(rawDir, '**', 'dataX.pkl'));
    subY = dir(fullfile(rawDir, '**', 'dataY.pkl'));
    assert(~isempty(subX) && ~isempty(subY), ...
        'Could not locate dataX.pkl and dataY.pkl after extracting archive.');
end

pklX = fullfile(subX(1).folder, subX(1).name);
pklY = fullfile(subY(1).folder, subY(1).name);

%% 2. Load raw arrays via MATLAB Python interface -> 79 x 172 x 3 x N (single)
fprintf('Loading %s and %s...\n', pklX, pklY);
pyPickle = py.importlib.import_module('pickle');
pyNp     = py.importlib.import_module('numpy');

fX = py.open(pklX, 'rb');
rawX = single(pyNp.asarray(pyPickle.load(fX), pyargs('dtype', pyNp.float32)));
fX.close();

fY = py.open(pklY, 'rb');
rawY = single(pyNp.asarray(pyPickle.load(fY), pyargs('dtype', pyNp.float32)));
fY.close();

% Standard DeepCFD pickle shape is (N, 3, 172, 79); permute to (H=79, W=172, C=3, N)
if size(rawX, 3) == 172 && size(rawX, 4) == 79
    dataX = permute(rawX, [4, 3, 2, 1]);
    dataY = permute(rawY, [4, 3, 2, 1]);
else
    dataX = permute(rawX, [3, 4, 2, 1]);
    dataY = permute(rawY, [3, 4, 2, 1]);
end
nRaw = size(dataX, 4);
fprintf('Loaded %d raw cases (%d x %d x %d).\n', nRaw, size(dataX,1), size(dataX,2), size(dataX,3));

%% 3. Remove diverged OpenFOAM runs (clean runs satisfy maxP < 0.20, maxUx < 0.30)
finiteMask = squeeze(all(isfinite(dataX), [1 2 3]) & all(isfinite(dataY), [1 2 3]));
maxUx = squeeze(max(abs(dataY(:,:,1,:)), [], [1 2]));
maxUy = squeeze(max(abs(dataY(:,:,2,:)), [], [1 2]));
maxP  = squeeze(max(abs(dataY(:,:,3,:)), [], [1 2]));

validMask = finiteMask & (maxUx < 0.30) & (maxUy < 0.30) & (maxP < 0.20) & (maxUx > 1e-4);
dataX = dataX(:, :, :, validMask);
dataY = dataY(:, :, :, validMask);
nClean = size(dataX, 4);
fprintf('Removed %d diverged runs -> %d clean cases retained.\n', nRaw - nClean, nClean);

%% 4. Fix negative SDF placeholder values on obstacle SDF channel (Ch1)
sdfObs = dataX(:, :, 1, :);
sdfObs(sdfObs < 0) = 0;
dataX(:, :, 1, :) = sdfObs;

%% 5. Build physCfg (grid spacing, orientation, viscosity, nondimensional PDE scales)
dx     = 0.01;
dy     = 0.01;
invRho = 1.0;
L_char = (size(dataX, 1) - 1) * dy;   % 0.78 m channel height

fluidMask = (dataX(:, :, 2, :) == 1);
U_mag     = hypot(dataY(:, :, 1, :), dataY(:, :, 2, :));
U_char    = double(prctile(U_mag(fluidMask), 95));

u = double(dataY(:, :, 1, :));
v = double(dataY(:, :, 2, :));
p = double(dataY(:, :, 3, :));

dudx = (u(2:end-1, 3:end,   :, :) - u(2:end-1, 1:end-2, :, :)) / (2*dx);
dvdy = (v(3:end,   2:end-1, :, :) - v(1:end-2, 2:end-1, :, :)) / (2*dy);
intMask = fluidMask(2:end-1, 2:end-1, :, :) ...
        & fluidMask(2:end-1, 3:end,   :, :) & fluidMask(2:end-1, 1:end-2, :, :) ...
        & fluidMask(3:end,   2:end-1, :, :) & fluidMask(1:end-2, 2:end-1, :, :);

errPos = mean((dudx(intMask) + dvdy(intMask)).^2);
errNeg = mean((dudx(intMask) - dvdy(intMask)).^2);
if errPos <= errNeg
    ySign = 1;
else
    ySign = -1;
end

dudy = ySign * (u(3:end,   2:end-1, :, :) - u(1:end-2, 2:end-1, :, :)) / (2*dy);
dvdx =         (v(2:end-1, 3:end,   :, :) - v(2:end-1, 1:end-2, :, :)) / (2*dx);
dpdx =         (p(2:end-1, 3:end,   :, :) - p(2:end-1, 1:end-2, :, :)) / (2*dx);
dpdy = ySign * (p(3:end,   2:end-1, :, :) - p(1:end-2, 2:end-1, :, :)) / (2*dy);

lapU = (u(2:end-1, 3:end, :, :) - 2*u(2:end-1, 2:end-1, :, :) + u(2:end-1, 1:end-2, :, :)) / dx^2 ...
     + (u(3:end, 2:end-1, :, :) - 2*u(2:end-1, 2:end-1, :, :) + u(1:end-2, 2:end-1, :, :)) / dy^2;
lapV = (v(2:end-1, 3:end, :, :) - 2*v(2:end-1, 2:end-1, :, :) + v(2:end-1, 1:end-2, :, :)) / dx^2 ...
     + (v(3:end, 2:end-1, :, :) - 2*v(2:end-1, 2:end-1, :, :) + v(1:end-2, 2:end-1, :, :)) / dy^2;

uc = u(2:end-1, 2:end-1, :, :);
vc = v(2:end-1, 2:end-1, :, :);
rhsU = uc.*dudx + vc.*dudy + invRho.*dpdx;
rhsV = uc.*dvdx + vc.*dvdy + invRho.*dpdy;

% Fit effective kinematic viscosity away from stair-stepped boundary cells
viscMask = intMask & (dataX(2:end-1, 2:end-1, 1, :) > 0.035) ...
                   & (dataX(2:end-1, 2:end-1, 3, :) > 0.035);
A_visc = [lapU(viscMask); lapV(viscMask)];
b_mom  = [rhsU(viscMask); rhsV(viscMask)];
nu = (A_visc' * b_mom) / (A_visc' * A_visc);

physCfg = struct( ...
    'dx',        dx, ...
    'dy',        dy, ...
    'ySign',     ySign, ...
    'invRho',    invRho, ...
    'nu',        nu, ...
    'U_char',    U_char, ...
    'L_char',    L_char, ...
    'contScale', (U_char / L_char)^2, ...
    'momScale',  (U_char^2 / L_char)^2 );

disp('Constructed physCfg:');
disp(physCfg);

%% 6. Save cleaned dataset
fprintf('Saving %s...\n', outFile);
save(outFile, 'dataX', 'dataY', 'physCfg', '-v7.3');

%% 7. Optionally export 5 held-out test shapes (deterministic 70/15/15 split)
if makeSample
    rng(42, 'twister');  % Match exact seed used in trainPIDeepCFD.m
    perm   = randperm(nClean);
    nTrain = floor(0.70 * nClean);
    nVal   = floor(0.15 * nClean);
    testIdx   = perm(nTrain + nVal + 1 : end);
    sampleIdx = testIdx(1:min(5, numel(testIdx)));

    dataX_sample = dataX(:, :, :, sampleIdx); %#ok<NASGU>
    dataY_sample = dataY(:, :, :, sampleIdx); %#ok<NASGU>
    sampleFile = fullfile('data', 'deepcfd_sample.mat');
    save(sampleFile, 'dataX_sample', 'dataY_sample', 'physCfg', 'sampleIdx');
    fprintf('Saved %d held-out test shapes to %s.\n', numel(sampleIdx), sampleFile);
end

fprintf('Done.\n');
end
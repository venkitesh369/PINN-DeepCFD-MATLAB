function net = buildPIUNet(baseCh)
% 4-level Multi-Head U-Net for DeepCFD padded grid [80 x 176 x 3] -> [80 x 176 x 3]
if nargin < 1, baseCh = 32; end
c1 = baseCh; c2 = 2*baseCh; c3 = 4*baseCh; c4 = 8*baseCh;

lgraph = layerGraph();
lgraph = addLayers(lgraph, [imageInputLayer([80 176 3], 'Normalization', 'none', 'Name', 'in'); convBlock('e1', c1)]);
lgraph = addLayers(lgraph, [maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p1'); convBlock('e2', c2)]);
lgraph = addLayers(lgraph, [maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p2'); convBlock('e3', c3)]);
lgraph = addLayers(lgraph, [maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p3'); convBlock('e4', c4)]);
lgraph = addLayers(lgraph, [maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p4'); convBlock('b',  c4)]);

lgraph = connectLayers(lgraph, 'e1_act2', 'p1');
lgraph = connectLayers(lgraph, 'e2_act2', 'p2');
lgraph = connectLayers(lgraph, 'e3_act2', 'p3');
lgraph = connectLayers(lgraph, 'e4_act2', 'p4');

lgraph = addLayers(lgraph, [transposedConv2dLayer(2, c4, 'Stride', 2, 'Name', 'u4'); concatenationLayer(3, 2, 'Name', 'cat4'); convBlock('d4', c3)]);
lgraph = addLayers(lgraph, [transposedConv2dLayer(2, c3, 'Stride', 2, 'Name', 'u3'); concatenationLayer(3, 2, 'Name', 'cat3'); convBlock('d3', c2)]);
lgraph = addLayers(lgraph, [transposedConv2dLayer(2, c2, 'Stride', 2, 'Name', 'u2'); concatenationLayer(3, 2, 'Name', 'cat2'); convBlock('d2', c1)]);
lgraph = addLayers(lgraph, [transposedConv2dLayer(2, c1, 'Stride', 2, 'Name', 'u1'); concatenationLayer(3, 2, 'Name', 'cat1'); convBlock('d1', c1)]);

lgraph = connectLayers(lgraph, 'b_act2',  'u4'); lgraph = connectLayers(lgraph, 'e4_act2', 'cat4/in2');
lgraph = connectLayers(lgraph, 'd4_act2', 'u3'); lgraph = connectLayers(lgraph, 'e3_act2', 'cat3/in2');
lgraph = connectLayers(lgraph, 'd3_act2', 'u2'); lgraph = connectLayers(lgraph, 'e2_act2', 'cat2/in2');
lgraph = connectLayers(lgraph, 'd2_act2', 'u1'); lgraph = connectLayers(lgraph, 'e1_act2', 'cat1/in2');

% Three dedicated output heads (Ux, Uy, p)
lgraph = addLayers(lgraph, [convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'h_ux1'); eluLayer('Name', 'h_ux_act'); convolution2dLayer(1, 1, 'Name', 'h_ux2')]);
lgraph = addLayers(lgraph, [convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'h_uy1'); eluLayer('Name', 'h_uy_act'); convolution2dLayer(1, 1, 'Name', 'h_uy2')]);
lgraph = addLayers(lgraph, [convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'h_p1');  eluLayer('Name', 'h_p_act');  convolution2dLayer(1, 1, 'Name', 'h_p2')]);
lgraph = addLayers(lgraph, concatenationLayer(3, 3, 'Name', 'out'));

lgraph = connectLayers(lgraph, 'd1_act2', 'h_ux1');
lgraph = connectLayers(lgraph, 'd1_act2', 'h_uy1');
lgraph = connectLayers(lgraph, 'd1_act2', 'h_p1');
lgraph = connectLayers(lgraph, 'h_ux2',   'out/in1');
lgraph = connectLayers(lgraph, 'h_uy2',   'out/in2');
lgraph = connectLayers(lgraph, 'h_p2',    'out/in3');

net = dlnetwork(lgraph);
end

function blk = convBlock(prefix, ch)
blk = [
    convolution2dLayer(3, ch, 'Padding', 'same', 'Name', [prefix '_c1'])
    batchNormalizationLayer('Name', [prefix '_bn1'])
    eluLayer('Name', [prefix '_act1'])
    convolution2dLayer(3, ch, 'Padding', 'same', 'Name', [prefix '_c2'])
    batchNormalizationLayer('Name', [prefix '_bn2'])
    eluLayer('Name', [prefix '_act2'])
];
end
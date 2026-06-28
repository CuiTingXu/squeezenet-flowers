%% 1. 加载和探索数据集
datasetPath = 'F:\TRAE\Trae_international\projects\matlab_5_flowers\ed1\flower\flower';
imds = imageDatastore(datasetPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% 显示数据集信息
disp(['数据集总图片数: ', num2str(numel(imds.Files))]);
countEachLabel(imds) % 查看每个类别有多少张图片

% 随机显示一些图片预览
figure;
montage(imds.Files(1:5:end)); % 每隔5张显示一张
title('数据集图片样本');

%% 2. 划分训练集、验证集和测试集
% 使用 splitEachLabel 函数按比例随机划分[citation:3][citation:4]
[imdsTrain, imdsTemp] = splitEachLabel(imds, 0.7, 'randomized'); % 70% 训练
[imdsVal, imdsTest] = splitEachLabel(imdsTemp, 0.5, 'randomized'); % 剩余的一半(15%)验证，一半(15%)测试

disp('训练集、验证集、测试集划分完成：');
disp(['训练集图片数: ', num2str(numel(imdsTrain.Files))]);
disp(['验证集图片数: ', num2str(numel(imdsVal.Files))]);
disp(['测试集图片数: ', num2str(numel(imdsTest.Files))]);

%% 3. 数据增强（防止过拟合，提升模型泛化能力）
imageSize = [227 227 3]; % SqueezeNet的输入尺寸是227x227x3
pixelRange = [-30 30]; % 随机平移的范围

augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ... % 随机水平翻转
    'RandXTranslation', pixelRange, ... % 随机水平平移
    'RandYTranslation', pixelRange); % 随机垂直平移

augimdsTrain = augmentedImageDatastore(imageSize, imdsTrain, ...
    'DataAugmentation', augmenter);
% 验证和测试集不需要增强，仅需调整大小
augimdsVal = augmentedImageDatastore(imageSize, imdsVal);
augimdsTest = augmentedImageDatastore(imageSize, imdsTest);

%% 4. 加载预训练网络并修改用于5分类
net = squeezenet; % 加载SqueezeNet预训练模型
analyzeNetwork(net) % 可视化网络结构（可选）

% 提取网络层结构
lgraph = layerGraph(net);

% 找到需要替换的层
numClasses = numel(categories(imdsTrain.Labels)); % 自动获取类别数（应为5）

% 找到最后的卷积层和分类层
finalConvLayer = 'pool10'; % SqueezeNet的最后池化层名称
newFinalLayers = [
    dropoutLayer(0.5) % 增加Dropout层，防止过拟合
    fullyConnectedLayer(numClasses, 'Name', 'new_fc') % 新的全连接层，输出为5类
    softmaxLayer('Name', 'new_softmax')
    classificationLayer('Name', 'new_classoutput')
];

% 替换网络末端的层
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', newFinalLayers);

%% 5. 配置训练选项
options = trainingOptions('adam', ... % 使用Adam优化器
    'InitialLearnRate', 1e-4, ... % 设置一个较小的初始学习率用于微调
    'MaxEpochs', 10, ... % 训练轮数，可根据情况调整
    'MiniBatchSize', 8, ... % 小批量大小，根据GPU内存调整
    'ValidationData', augimdsVal, ... % 指定验证集
    'ValidationFrequency', 5, ... % 每5个迭代验证一次
    'Verbose', true, ... % 在命令行显示训练过程
    'VerboseFrequency', 5, ...
    'Plots', 'training-progress', ... % 绘制训练进度图
    'ExecutionEnvironment', 'auto'); % 自动选择GPU或CPU

%% 6. 训练网络
[flowerNet, info] = trainNetwork(augimdsTrain, lgraph, options);

%% 7. 在独立的测试集上评估模型性能
% 预测测试集标签
[YPred, scores] = classify(flowerNet, augimdsTest);
YTest = imdsTest.Labels;

% 计算并显示测试准确率
testAccuracy = mean(YPred == YTest);
disp(['测试集准确率: ', num2str(testAccuracy*100), '%']);

% 绘制混淆矩阵
figure;
confusionchart(YTest, YPred);
title(['Confusion Matrix (Test Accuracy: ', num2str(testAccuracy*100, '%.1f'), '%)']);

% 生成分类报告（精确率、召回率等）
metrics = confusionmat(YTest, YPred);
classwiseAccuracy = diag(metrics) ./ sum(metrics, 2);

% 获取类别名称（修复的部分）
classNames = categories(YTest);  % 先获取所有类别名称

disp('各类别准确率:');
for i = 1:numClasses
    fprintf('  %s: %.2f%%\n', classNames{i}, classwiseAccuracy(i)*100);
end

% 可选：可视化一些测试样本的预测结果
figure;
numTestImages = numel(imdsTest.Files);
numDisplay = min(9, numTestImages);  % 最多显示9张
indices = randperm(numTestImages, numDisplay);

for idx = 1:numDisplay
    subplot(3, 3, idx);
    imgIdx = indices(idx);
    img = readimage(imdsTest, imgIdx);
    imshow(img);
    
    trueLabel = string(YTest(imgIdx));
    predLabel = string(YPred(imgIdx));
    confidence = max(scores(imgIdx, :)) * 100;
    
    if trueLabel == predLabel
        color = 'g';
        titleStr = sprintf('✓ %s\n%.1f%%', predLabel, confidence);
    else
        color = 'r';
        titleStr = sprintf('✗ 真:%s\n预:%s (%.1f%%)', trueLabel, predLabel, confidence);
    end
    
    title(titleStr, 'Color', color);
end
sgtitle('测试集预测结果示例（绿色正确，红色错误）');
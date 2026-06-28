%% 鲜花图像五分类 - 基于ResNet-50的迁移学习（强化版）
clear; close all; clc;
warning off;

% 创建结果保存文件夹
resultsDir = 'results';
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
    fprintf('创建结果文件夹: %s\n', resultsDir);
end

%% 1. 设置路径与参数
datasetPath = 'flower'; % 请确认此路径
imageSize = [224, 224, 3];
numClasses = 5;

initialLearnRate = 1e-4;
minBatchSize = 8;
maxEpochs = 20;
validationFrequency = 5;

fprintf('=== 鲜花图像分类项目开始 ===\n');
fprintf('开始时间: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

%% 2. 加载和探索数据集
if ~isfolder(datasetPath)
    error('错误：在路径 "%s" 未找到数据集文件夹。请检查路径是否正确。', datasetPath);
end

imds = imageDatastore(datasetPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

labelCount = countEachLabel(imds);
disp('数据集类别统计:');
disp(labelCount);
fprintf('总图片数: %d\n', numel(imds.Files));

% 保存数据集样本预览
figure('Position', [100, 100, 800, 600], 'Color', 'w');
numImagesToShow = min(5, numel(categories(imds.Labels)));
montage(imds.Files(1:numImagesToShow:end));
title('鲜花数据集样本 (每类抽样)', 'FontSize', 12, 'FontWeight', 'bold');
saveas(gcf, fullfile(resultsDir, '01_dataset_samples.png'));
close(gcf);

%% 3. 划分数据集
[imdsTrain, imdsTemp] = splitEachLabel(imds, 0.7, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsTemp, 0.5, 'randomized');

fprintf('数据划分完成:\n');
fprintf('  训练集图片数: %d\n', numel(imdsTrain.Files));
fprintf('  验证集图片数: %d\n', numel(imdsVal.Files));
fprintf('  测试集图片数: %d\n', numel(imdsTest.Files));

%% 4. 数据增强与预处理
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...
    'RandRotation', [-30, 30], ...
    'RandXTranslation', [-20, 20], ...
    'RandYTranslation', [-20, 20]);

augimdsTrain = augmentedImageDatastore(imageSize, imdsTrain, ...
    'DataAugmentation', augmenter, ...
    'ColorPreprocessing', 'gray2rgb');

augimdsVal = augmentedImageDatastore(imageSize, imdsVal, 'ColorPreprocessing', 'gray2rgb');
augimdsTest = augmentedImageDatastore(imageSize, imdsTest, 'ColorPreprocessing', 'gray2rgb');

%% 5. 加载并修改预训练的ResNet-50模型
fprintf('正在加载预训练的ResNet-50模型...\n');

try
    net = resnet50();
    lgraph = layerGraph(net);
catch ME
    error('加载ResNet-50失败。请确保已安装 "Deep Learning Toolbox Model for ResNet-50 Network" 支持包。\n原始错误: %s', ME.message);
end

numClassesActual = numel(categories(imdsTrain.Labels));
fprintf('检测到 %d 个类别，正在修改网络最后一层...\n', numClassesActual);

newLayers = [
    fullyConnectedLayer(numClassesActual, ...
        'Name', 'new_fc', ...
        'WeightLearnRateFactor', 10, ...
        'BiasLearnRateFactor', 10)
    softmaxLayer('Name', 'new_softmax')
    classificationLayer('Name', 'new_classoutput')
];

lgraph = replaceLayer(lgraph, 'fc1000', newLayers(1));
lgraph = replaceLayer(lgraph, 'fc1000_softmax', newLayers(2));
lgraph = replaceLayer(lgraph, 'ClassificationLayer_fc1000', newLayers(3));

%% 6. 配置训练选项
options = trainingOptions('adam', ...
    'InitialLearnRate', initialLearnRate, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 7, ...
    'MaxEpochs', maxEpochs, ...
    'MiniBatchSize', minBatchSize, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augimdsVal, ...
    'ValidationFrequency', validationFrequency, ...
    'ValidationPatience', 8, ...
    'Verbose', true, ...
    'VerboseFrequency', validationFrequency, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'auto', ...
    'L2Regularization', 1e-4, ...
    'GradientThresholdMethod', 'l2norm', ...
    'GradientThreshold', 2);

%% 7. 训练网络（修改：添加详细日志和自动保存）
fprintf('训练选项配置完成。开始训练...\n');
fprintf('预计总轮次: %d, 批量大小: %d\n', maxEpochs, minBatchSize);

% 保存训练开始前的配置信息
configInfo = struct(...
    'datasetSize', numel(imds.Files), ...
    'trainSize', numel(imdsTrain.Files), ...
    'validationSize', numel(imdsVal.Files), ...
    'testSize', numel(imdsTest.Files), ...
    'imageSize', imageSize, ...
    'maxEpochs', maxEpochs, ...
    'batchSize', minBatchSize, ...
    'learningRate', initialLearnRate);
save(fullfile(resultsDir, 'training_config.mat'), 'configInfo');

startTime = tic;
[flowerNet, trainInfo] = trainNetwork(augimdsTrain, lgraph, options);
trainingTime = toc(startTime);

fprintf('模型训练完成！总耗时：%.1f 分钟 (%.1f 小时)\n', trainingTime/60, trainingTime/3600);

% 保存训练好的模型和训练信息
save(fullfile(resultsDir, 'trained_flower_net_resnet50.mat'), 'flowerNet', 'trainInfo', 'trainingTime');
fprintf('模型已保存到: %s\n', fullfile(resultsDir, 'trained_flower_net_resnet50.mat'));

%% 8. 在测试集上评估模型性能（修改：自动保存所有评估图表）
fprintf('正在测试集上评估模型性能...\n');

[YPred, probs] = classify(flowerNet, augimdsTest);
YTest = imdsTest.Labels;

testAccuracy = mean(YPred == YTest);
fprintf('>>> 测试集整体准确率: %.2f%%\n', testAccuracy * 100);

% 保存准确率到文本文件
fid = fopen(fullfile(resultsDir, 'test_results.txt'), 'w');
fprintf(fid, '测试结果 - %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
fprintf(fid, '整体准确率: %.2f%%\n', testAccuracy * 100);
fprintf(fid, '测试集大小: %d\n', numel(YTest));
fclose(fid);

% 保存混淆矩阵
figure('Position', [100, 100, 800, 700], 'Color', 'w', 'Name', 'Confusion Matrix');
cm = confusionmat(YTest, YPred);
confusionchart(YTest, YPred, ...
    'Title', sprintf('混淆矩阵 (整体准确率: %.1f%%)', testAccuracy*100), ...
    'ColumnSummary', 'column-normalized', ...
    'RowSummary', 'row-normalized');
set(gca, 'FontSize', 10);
saveas(gcf, fullfile(resultsDir, '02_confusion_matrix.png'));
saveas(gcf, fullfile(resultsDir, '02_confusion_matrix.fig'));
close(gcf);

% 计算详细指标
classMetrics = zeros(numClassesActual, 4); % [准确率, 精确率, 召回率, F1分数]
for i = 1:numClassesActual
    TP = cm(i,i);
    FP = sum(cm(:,i)) - TP;
    FN = sum(cm(i,:)) - TP;
    TN = sum(cm(:)) - TP - FP - FN;
    
    accuracy = (TP + TN) / (TP + TN + FP + FN);
    precision = TP / (TP + FP + eps);
    recall = TP / (TP + FN + eps);
    f1Score = 2 * (precision * recall) / (precision + recall + eps);
    
    classMetrics(i, :) = [accuracy, precision, recall, f1Score];
end

% 保存详细分类报告
classNames = categories(YTest);
fid = fopen(fullfile(resultsDir, 'classification_report.txt'), 'w');
fprintf(fid, '=== 详细分类报告 ===\n');
fprintf(fid, '%-12s %-10s %-10s %-10s %-10s\n', '类别', '准确率', '精确率', '召回率', 'F1分数');
fprintf(fid, '%-12s %-10s %-10s %-10s %-10s\n', '------', '------', '------', '------', '------');

for i = 1:numClassesActual
    fprintf(fid, '%-12s %-9.2f%% %-9.2f%% %-9.2f%% %-9.2f%%\n', ...
        classNames{i}, ...
        classMetrics(i,1)*100, ...
        classMetrics(i,2)*100, ...
        classMetrics(i,3)*100, ...
        classMetrics(i,4)*100);
end
fclose(fid);

% 创建并保存各类别性能柱状图
figure('Position', [100, 100, 1000, 500], 'Color', 'w');
subplot(1,2,1);
bar(classMetrics(:,1)*100);
hold on;
plot([0, numClassesActual+1], [testAccuracy*100, testAccuracy*100], 'r--', 'LineWidth', 2);
xlabel('类别');
ylabel('准确率 (%)');
title('各类别准确率');
set(gca, 'XTick', 1:numClassesActual, 'XTickLabel', classNames, 'XTickLabelRotation', 45);
ylim([0, 105]);
grid on;
legend('类别准确率', '整体准确率', 'Location', 'best');

subplot(1,2,2);
bar([classMetrics(:,2)*100, classMetrics(:,3)*100]);
xlabel('类别');
ylabel('百分比 (%)');
title('各类别精确率与召回率');
set(gca, 'XTick', 1:numClassesActual, 'XTickLabel', classNames, 'XTickLabelRotation', 45);
ylim([0, 105]);
legend('精确率', '召回率', 'Location', 'best');
grid on;

sgtitle('模型性能详细分析', 'FontSize', 14, 'FontWeight', 'bold');
saveas(gcf, fullfile(resultsDir, '03_class_performance.png'));
close(gcf);

% 显示详细结果到命令行
disp('=== 详细分类报告 ===');
fprintf('%-12s %-10s %-10s %-10s %-10s\n', '类别', '准确率', '精确率', '召回率', 'F1分数');
for i = 1:numClassesActual
    fprintf('%-12s %-9.2f%% %-9.2f%% %-9.2f%% %-9.2f%%\n', ...
        classNames{i}, classMetrics(i,1)*100, classMetrics(i,2)*100, ...
        classMetrics(i,3)*100, classMetrics(i,4)*100);
end

%% 9. 可视化预测结果（修改：自动保存预测示例）
figure('Name', '测试集预测示例', 'Position', [50, 50, 1400, 800], 'Color', 'w');

numDisplay = min(12, numel(imdsTest.Files));
indices = randperm(numel(imdsTest.Files), numDisplay);

for idx = 1:numDisplay
    subplot(3, 4, idx);
    imgIdx = indices(idx);
    img = readimage(imdsTest, imgIdx);
    imshow(img);
    
    trueLabel = string(YTest(imgIdx));
    predLabel = string(YPred(imgIdx));
    confidence = max(probs(imgIdx, :)) * 100;
    
    if trueLabel == predLabel
        color = [0, 0.6, 0];
        titleStr = sprintf('✓ %s\n置信度: %.1f%%', predLabel, confidence);
        borderColor = [0, 0.6, 0];
    else
        color = [0.8, 0, 0];
        titleStr = {sprintf('✗ 预测: %s', predLabel), ...
                    sprintf('真实: %s', trueLabel), ...
                    sprintf('置信度: %.1f%%', confidence)};
        borderColor = [0.8, 0, 0];
    end
    
    % 添加边框
    hold on;
    rectangle('Position', [1, 1, size(img,2)-1, size(img,1)-1], ...
              'EdgeColor', borderColor, 'LineWidth', 3);
    hold off;
    
    title(titleStr, 'Color', color, 'FontSize', 10, 'FontWeight', 'bold');
    set(gca, 'XTick', [], 'YTick', []);
end

sgtitle(sprintf('测试集预测结果示例 (整体准确率: %.1f%%)', testAccuracy*100), ...
    'FontSize', 14, 'FontWeight', 'bold');
saveas(gcf, fullfile(resultsDir, '04_prediction_samples.png'));
close(gcf);

%% 10. 保存训练过程曲线（从trainInfo中提取）
if isfield(trainInfo, 'TrainingLoss')
    figure('Position', [100, 100, 1200, 500], 'Color', 'w');
    
    % 训练损失曲线
    subplot(1,2,1);
    plot(trainInfo.TrainingLoss, 'b-', 'LineWidth', 2);
    xlabel('迭代次数');
    ylabel('训练损失');
    title('训练损失变化曲线');
    grid on;
    
    % 验证准确率曲线（如果存在）
    subplot(1,2,2);
    if isfield(trainInfo, 'ValidationAccuracy')
        valAcc = trainInfo.ValidationAccuracy;
        valAcc = valAcc(valAcc > 0);
        plot(valAcc, 'r-', 'LineWidth', 2);
        xlabel('验证点');
        ylabel('验证准确率 (%)');
        title('验证准确率变化曲线');
        grid on;
        % 标注最高验证准确率
        [maxValAcc, maxIdx] = max(valAcc);
        hold on;
        plot(maxIdx, maxValAcc, 'ro', 'MarkerSize', 10, 'LineWidth', 2);
        text(maxIdx, maxValAcc, sprintf(' 最高: %.1f%%', maxValAcc), ...
            'VerticalAlignment', 'bottom', 'FontSize', 10);
        hold off;
    else
        text(0.5, 0.5, '验证数据未记录', 'HorizontalAlignment', 'center', 'FontSize', 12);
    end
    
    sgtitle('训练过程分析', 'FontSize', 14, 'FontWeight', 'bold');
    saveas(gcf, fullfile(resultsDir, '05_training_history.png'));
    close(gcf);
end

%% 11. 生成汇总报告
fprintf('\n=== 训练汇总报告 ===\n');
fprintf('数据集: %d 张图片 (%d 个类别)\n', numel(imds.Files), numClassesActual);
fprintf('训练时间: %.1f 分钟\n', trainingTime/60);
fprintf('最终测试准确率: %.2f%%\n', testAccuracy*100);
fprintf('结果文件保存位置: %s\n', fullfile(pwd, resultsDir));
fprintf('包含以下文件:\n');
fprintf('  01_dataset_samples.png      - 数据集样本\n');
fprintf('  02_confusion_matrix.png     - 混淆矩阵\n');
fprintf('  03_class_performance.png    - 各类别性能\n');
fprintf('  04_prediction_samples.png   - 预测示例\n');
fprintf('  05_training_history.png     - 训练历史\n');
fprintf('  test_results.txt           - 测试结果\n');
fprintf('  classification_report.txt  - 详细分类报告\n');
fprintf('  training_config.mat        - 训练配置\n');
fprintf('  trained_flower_net_resnet50.mat - 训练好的模型\n');

fprintf('\n=== 程序执行完毕 ===\n');
fprintf('结束时间: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
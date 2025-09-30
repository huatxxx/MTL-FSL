function S_fuse = construct_S_fuse(X)
% 使用加权平均融合多个相关性矩阵。
%
% 输入:
%   S - cell 数组, S{i} 是第 i 个时间点的相关性矩阵 (d x d)。
%   weights - 权重向量 (1 x T)，其中 T 是时间点数量，且 sum(weights) == 1。
%
% 输出:
%   S_fused - 融合后的相关性矩阵 (d x d)。

    T = size(X,1); %时间点
    R = cell(1, T);
          % 设置阈值，可以调整
    tau = 0.5;  
    patient_counts = zeros(1, T);
    for i = 1:T
        patient_counts(i) = length(X{i});
        R{i} = corrcoef(X{i});
        R{i}(abs(R{i})<tau)=0;
        nan_indices = isnan(R{i});
        R{i}(nan_indices) = 0;
    end

%     % 设置权重 (例如，时间衰减)
%     time_points = [0 6 12 24 36 48]; % 时间点 (0, 6, 12, ... , 66)
%     decay_rate = 0.1;
%     weights_decay = exp(-decay_rate * time_points);
% 
%     weights_decay = weights_decay / sum(weights_decay); % 归一化权重，确保和为 1

    weights_decay = patient_counts / sum(patient_counts); % 归一化权重，确保和为 1

    d = size(R{1}, 1);  % 特征数量

    R_fused = zeros(d, d);  % 初始化融合后的相关性矩阵

    % 加权平均
    for i = 1:T
        R_fused = R_fused + weights_decay(i) * R{i};
    end
    
    R_fused(abs(R_fused)<tau)=0;
    C = R_fused;

    d = size(X{1},2);
    C = -C + eye(d);

    row_sums = sum(C, 2); % 参数 2 表示按行求和，结果为列向量
    D = -diag(row_sums);

    S_fuse = C + D;
end
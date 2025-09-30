function [W, history] = FSL_ADMM(X, Y, lambda1, lambda2, lambda3, opts)
    % 使用 ADMM 求解最终指定的优化问题:
    % min sum_i 1/2*||Y{i} - X{i}*W(:,i)||^2 + l1*||W||_1 + l2*||SW||_1 + l3*||WH||_1
    %
    % 特性:
    % 1. 算法: ADMM
    % 2. 辅助变量: Q, P, V (W-Q=0, SW-P=0, WH-V=0)
    % 3. 输入: X, Y 为 cell 数组 (多任务)
    % 4. W 更新: 高效的 Cholesky 分解
    % 5. 收敛: 自定义的收敛准则
    %
    % 输入:
    %   X, Y - cell 数组, X{i} (n_i x d), Y{i} (n_i x 1)
    %   S, H - 特征和任务关系矩阵 (S: dxd, H: tx(t-1))
    %   lambda1, lambda2, lambda3 - 正则化参数
    %   opts - 算法参数 (可选)

    % --- 初始化选项 ---
    if ~isfield(opts, 'maxIter'); opts.maxIter = 500; end
    if ~isfield(opts, 'tol_abs'); opts.tol_abs = 1e-4; end
    if ~isfield(opts, 'tol_rel'); opts.tol_rel = 1e-2; end
    if ~isfield(opts, 'tol'); opts.tol = 1e-4; end % 收敛容差
    if ~isfield(opts, 'rho'); opts.rho = 1.0; end
    if ~isfield(opts, 'verbose'); opts.verbose = false; end
    if ~isfield(opts, 'tao');       opts.tao = 1.618;      end 

    % --- 获取维度 ---
    task_num = length(Y);
    dimension = size(X{1}, 2); % 特征维度 d

    S = construct_S_fuse(X);
    H=zeros(task_num,task_num-1); % 创建差分矩阵H。
    H(1:(task_num+1):end)=1;
    H(2:(task_num+1):end)=-1;
    
    % --- ADMM 变量初始化 ---
    W = zeros(dimension, task_num);
    W_p = W; % 初始化 W_previous 用于收敛检查
    
    Q = zeros(dimension, task_num); % 对应 ||W||_1
    P = zeros(dimension, task_num); % 对应 ||SW||_1
    V = zeros(dimension, size(H, 2)); % 对应 ||WH||_1
    
    U_q = zeros(size(Q));
    U_p = zeros(size(P));
    U_v = zeros(size(V));

    % --- 预计算 ---
    rho = opts.rho;
    StS = S' * S;
    F = H * H';
    I_d = eye(dimension);
    
    XtX_cell = cell(1, task_num);
    XtY_cell = zeros(dimension, task_num);
    for i = 1:task_num
        XtX_cell{i} = X{i}' * X{i};
        XtY_cell( :,i) = X{i}' * Y{i};
    end
    
    funv = zeros(opts.maxIter, 1);

    if opts.verbose
        fprintf('%4s\t%10s\t%10s\t%10s\t%10s\t%10s\n', 'Iter', 'ObjVal', ...
            'r_norm', 'eps_pri', 's_norm', 'eps_dual');
    end
    
% --- Cholesky 分解 ---
    L_cho = cell(length(X), 1); 
    for i = 1 : length(X)
        L_i = XtX_cell{i} + rho * I_d + rho * StS;
        temp = chol(L_i);
        L_cho{i} = temp;
    end

    history.objval = [];

    % --- ADMM 主循环 ---
    for iter = 1:opts.maxIter
        
        % --- 1. 更新 W (使用 Cholesky 分解) ---
%         C_matrix = rho * (Q - U_q) + rho * S' * (P - U_p) + rho * (V - U_v) * H';
        C_matrix = XtY_cell + rho * Q - U_q + rho * S' * P - S' * U_p + rho * V * H'- U_v * H';
        
        for i = 1:task_num
%             RHS_i = XtY_cell{i} + C_matrix(:,i) - rho * (WHHt_term(:,i) - W(:,i)*HHt(i,i));
            RHS_i = C_matrix(:,i) - rho * W * F(:,i);

%             try
%                 R = chol(LHS_i);
%             catch ME
%                 epsilon = 1e-10;
%                 R = chol(LHS_i + epsilon * I_d);
%             end
            W(:, i) = L_cho{i} \ (L_cho{i}' \ RHS_i);
        end

        % --- 2. 更新辅助变量 Q, P, V (近端算子) ---
        Q_old = Q; P_old = P; V_old = V;
        
        % 更新 Q (L1-norm) -- 这是根据新目标函数的关键修改
        Q = prox_l1(W + U_q, lambda1 / rho);
        
        % 更新 P (L1-norm)
        P = prox_l1(S * W + U_p, lambda2 / rho);
        
        % 更新 V (L1-norm)
        V = prox_l1(W * H + U_v, lambda3 / rho);

        % --- 3. 更新对偶变量 ---
        U_q = U_q + opts.tao * rho * (W - Q);
        U_p = U_p + opts.tao * rho * (S * W - P);
        U_v = U_v + opts.tao * rho * (W * H - V);

        % --- 记录和检查收敛 ---
        objval = calculate_objective(X, Y, S, H, W, lambda1, lambda2, lambda3);
        history.objval(iter) = objval;
        
        r_norm = sqrt(norm(W-Q,'fro')^2 + norm(S*W-P,'fro')^2 + norm(W*H-V,'fro')^2);
        s_norm = rho * sqrt(norm(Q-Q_old,'fro')^2 + norm(S'*(P-P_old),'fro')^2 + norm((V-V_old)*H','fro')^2);
        
        eps_pri = sqrt(numel(Q)+numel(P)+numel(V)) * opts.tol_abs + opts.tol_rel * max([norm(W,'fro'), norm(Q,'fro'), norm(P,'fro'), norm(V,'fro')]);
        eps_dual = sqrt(numel(Q)) * opts.tol_abs + opts.tol_rel * rho * norm(U_q,'fro');

        if opts.verbose
            fprintf('%4d\t%10.4e\t%10.4e\t%10.4e\t%10.4e\t%10.4e\n', iter, objval, r_norm, eps_pri, s_norm, eps_dual);
        end

        if (r_norm < eps_pri && s_norm < eps_dual)
%             fprintf('ADMM converged at iteration %d\n', iter);
            break;
        end
        
%         if (iter > 1)
%             objval_old = history.objval(iter-1);
%             if (abs(objval - objval_old) <= opts.tol || abs(objval - objval_old) <= objval_old * opts.tol)
%                 fprintf('ADMM converged at iteration %d\n', iter);
%                 break;
%             end
%         end
%         if (iter == 1000)
%             fprintf('ADMM converged at iteration %d\n', iter);
%             break;
%         end
        W_p = W;
    end
end

% --- 辅助函数 ---
function objval = calculate_objective(X, Y, S, H, W, lambda1, lambda2, lambda3)
    % 计算总目标函数值 (根据新的 ||W||_1 正则项修改)
    smooth_loss = 0;
    for i = 1:length(Y)
        smooth_loss = smooth_loss + 0.5 * norm(Y{i} - X{i}*W(:,i), 'fro')^2;
    end
    % 使用 L1 范数代替 L2,1 范数
    reg_w = lambda1 * sum(abs(W), 'all');
    reg_sw = lambda2 * sum(abs(S*W), 'all');
    reg_wh = lambda3 * sum(abs(W*H), 'all');
    objval = smooth_loss + reg_w + reg_sw + reg_wh;
end

function p = prox_l1(X, lambda)
    % L1 范数的近端算子 (软阈值)
    p = sign(X) .* max(abs(X) - lambda, 0);
end
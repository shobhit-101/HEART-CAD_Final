% Simulated Annealing (SA) Optimization for SC-ANFIS
function best_config = sa_hybrid_anfis(X, Y)
    warning('off', 'all');
    
    fprintf('Simulated Annealing (SA) Optimization\n');
    
    max_evals = 100; % Match QSDO / PSO / GA / RS evaluation budget
    n_features = size(X, 2);
    
    % Dimensions: 10 Features + 4 SC params
    % [f1..10, radius, squashFactor, acceptRatio, rejectRatio]
    lb = [zeros(1, n_features), 0.15, 0.5, 0.5, 0.1];
    ub = [ones(1, n_features),  1.00, 2.0, 0.9, 0.5];
    dim = length(lb);
    
    % Result Caching
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    
    % Weights for fitness
    w1 = 1.0;  % F1
    w2 = 1.0;  % ROC_AUC
    w3 = 0.15; % Rules penalty
    w4 = 0.20; % Features penalty
    max_rules = 15;
    
    % Inner 80-20 Stratified HoldOut (matching QSDO & RS)
    cv = cvpartition(Y, 'HoldOut', 0.2, 'Stratify', true);
    
    all_evaluated = {};
    all_evaluated_fitness = [];
    
    function [fit_val, nRules, bin_feat, params] = eval_config(fi)
        bin_feat = fi(1:n_features) >= 0.5;
        if sum(bin_feat) == 0
            bin_feat(randi(n_features)) = 1;
        end
        radius = round(fi(n_features+1), 2);
        squash = round(fi(n_features+2), 2);
        accept = round(fi(n_features+3), 2);
        reject = round(fi(n_features+4), 2);
        
        if reject >= accept
            reject = max(accept - 0.1, 0.05);
        end
        params = [radius, squash, accept, reject];
        
        feat_str = sprintf('%d', bin_feat);
        key = sprintf('%s_%.2f_%.2f_%.2f_%.2f', feat_str, radius, squash, accept, reject);
        
        if isKey(cache, key)
            cached_val = cache(key);
            fit_val = cached_val.fitness;
            nRules = cached_val.rules;
            return;
        end
        
        opt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', radius, ...
                            'SquashFactor', squash, 'AcceptRatio', accept, 'RejectRatio', reject);
        
        X_sub = X(:, bin_feat);
        trIdx = find(cv.training);
        teIdx = find(cv.test);
        if length(trIdx) > 350
            step_s = max(1, floor(length(trIdx) / 140));
            trIdx = trIdx(1:step_s:end);
            teIdx = teIdx(1:max(1, floor(length(teIdx)/40)):end);
            inner_ep = 10;
        else
            inner_ep = 30;
        end
        
        trX = X_sub(trIdx, :); trY = Y(trIdx);
        teX = X_sub(teIdx, :); teY = Y(teIdx);
        
        [trX_norm, mu, sigma] = zscore(trX);
        sigma(sigma == 0) = 1;
        teX_norm = (teX - mu) ./ sigma;
        
        try
            inFIS = genfis(trX_norm, trY, opt);
            try rules_k = length(inFIS.Rules); catch, rules_k = length(inFIS.rule); end
            nRules = rules_k;
            
            if rules_k <= 1 || rules_k > max_rules
                m_f1 = 0; m_auc = 0.5;
            else
                anfisOpt = anfisOptions('EpochNumber', inner_ep, ...
                                        'DisplayANFISInformation', 0, ...
                                        'DisplayErrorValues', 0, ...
                                        'DisplayStepSize', 0, ...
                                        'DisplayFinalResults', 0);
                anfisOpt.InitialFIS = inFIS;
                [outFIS, ~, ~] = anfis([trX_norm, trY], anfisOpt);
                
                preds = evalfis(outFIS, teX_norm);
                [Xroc, Yroc, Troc, m_auc] = perfcurve(teY, preds, 1);
                score_thr = 0.6 * Yroc + 0.4 * (1 - Xroc);
                [~, optIdx] = max(score_thr);
                if isempty(optIdx), optIdx = 1; end
                thr = Troc(optIdx);
                
                class_preds = double(preds >= thr);
                TP = sum((class_preds == 1) & (teY == 1));
                FP = sum((class_preds == 1) & (teY == 0));
                FN = sum((class_preds == 0) & (teY == 1));
                
                prec = TP / max(TP + FP, 1);
                rec = TP / max(TP + FN, 1);
                m_f1 = (2 * prec * rec) / max(prec + rec, 1e-10);
            end
        catch
            m_f1 = 0; m_auc = 0.5; nRules = max_rules;
        end
        
        nFeatures = sum(bin_feat);
        fit_val = w1 * m_f1 + w2 * m_auc - w3 * (nRules / max_rules) - w4 * (nFeatures / n_features);
        
        cache(key) = struct('fitness', fit_val, 'rules', nRules, 'f1', m_f1, 'auc', m_auc);
        all_evaluated{end+1} = {bin_feat, params, fit_val};
        all_evaluated_fitness(end+1) = fit_val;
    end

    % Metropolis-Hastings Simulated Annealing with Geometric Cooling
    curr_x = lb + rand(1, dim) .* (ub - lb);
    [curr_fit, ~, ~, ~] = eval_config(curr_x);
    
    T0 = 0.5;
    Tf = 0.01;
    cooling_rate = (Tf / T0) ^ (1 / max_evals);
    T = T0;
    
    for step = 2:max_evals
        % Perturb 1-2 feature bits and Gaussian step on continuous dials
        cand_x = curr_x;
        flip_idx = randi(n_features, 1, 2);
        cand_x(flip_idx) = 1 - cand_x(flip_idx);
        
        step_scale = 0.15 * (T / T0 + 0.2) .* (ub(n_features+1:end) - lb(n_features+1:end));
        cand_x(n_features+1:end) = cand_x(n_features+1:end) + randn(1, 4) .* step_scale;
        cand_x = max(min(cand_x, ub), lb);
        
        [cand_fit, ~, ~, ~] = eval_config(cand_x);
        delta = cand_fit - curr_fit;
        
        if delta > 0 || rand() < exp(delta / max(T, 1e-6))
            curr_x = cand_x;
            curr_fit = cand_fit;
        end
        T = T * cooling_rate;
    end
    
    fprintf('\nExtracting Best SA Configuration...\n');
    [~, best_idx] = max(all_evaluated_fitness);
    best_config = all_evaluated{best_idx};
    bin_feat = best_config{1}; params = best_config{2}; fit = best_config{3};
    fprintf('Best Fit = %.4f | Feats = %d | Params = [%.2f, %.2f, %.2f, %.2f]\n', ...
        fit, sum(bin_feat), params(1), params(2), params(3), params(4));
end

% FA-PSO Hybrid Optimization
% Phase 1: Firefly Algorithm for feature subset exploration (joint space)
% Phase 2: Particle Swarm Optimization for SC parameter refinement (locked features)
% Total budget: 50 + 50 = 100 evaluations (same as single-optimizer methods)
function best_config = fa_pso_hybrid_anfis(X, Y)
    warning('off', 'all');
    rng(42);
    
    fprintf('FA-PSO Hybrid Optimization\n');
    
    n_features = size(X, 2);
    
    % Full search space bounds (features + SC params)
    lb = [zeros(1, n_features), 0.1, 0.5, 0.5, 0.1];
    ub = [ones(1, n_features),  1.0, 2.0, 0.9, 0.5];
    dim = length(lb);
    
    % Param-only bounds (for Phase 2)
    lb_params = [0.1, 0.5, 0.5, 0.1];
    ub_params = [1.0, 2.0, 0.9, 0.5];
    dim_params = 4;
    
    % Result Caching (shared across both phases)
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    
    % Weights for fitness
    w1 = 1.0;  % F1
    w2 = 1.0;  % ROC_AUC
    w3 = 0.1;  % Rules penalty
    w4 = 0.1;  % Features penalty
    max_rules = 50;
    
    % Inner cross-validation
    cv = cvpartition(Y, 'KFold', 3, 'Stratify', true);
    
    % Track all evaluated configs (shared across phases)
    all_evaluated = {};
    all_evaluated_fitness = [];
    
    % Shared evaluation function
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
            reject = accept - 0.1;
        end
        if reject <= 0, reject = 0.05; end
        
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
        
        f1_scores = NaN(cv.NumTestSets, 1);
        auc_scores = NaN(cv.NumTestSets, 1);
        fold_rules = NaN(cv.NumTestSets, 1);
        
        for k = 1:cv.NumTestSets
            trIdx = cv.training(k);
            teIdx = cv.test(k);
            
            trX = X_sub(trIdx, :);
            trY = Y(trIdx);
            teX = X_sub(teIdx, :);
            teY = Y(teIdx);
            
            [trX_norm, mu, sigma] = zscore(trX);
            sigma(sigma == 0) = 1;
            teX_norm = (teX - mu) ./ sigma;
            
            try
                inFIS = genfis(trX_norm, trY, opt);
                rules_k = length(inFIS.rule);
                fold_rules(k) = rules_k;
                
                if rules_k <= 1 || rules_k > max_rules * 2
                    f1_scores(k) = 0;
                    auc_scores(k) = 0.5;
                    continue;
                end
                
                anfisOpt = anfisOptions('EpochNumber', 50, ...
                                        'DisplayANFISInformation', 0, ...
                                        'DisplayErrorValues', 0, ...
                                        'DisplayStepSize', 0, ...
                                        'DisplayFinalResults', 0);
                anfisOpt.InitialFIS = inFIS;
                [outFIS, ~, ~] = anfis([trX_norm, trY], anfisOpt);
                
                preds = evalfis(outFIS, teX_norm);
                
                [Xroc, Yroc, Troc, AUC] = perfcurve(teY, preds, 1);
                score_thr = 0.6 * Yroc + 0.4 * (1 - Xroc);
                [~, optIdx] = max(score_thr);
                if isempty(optIdx), optIdx=1; end
                thr = Troc(optIdx);
                
                class_preds = double(preds >= thr);
                
                TP = sum((class_preds == 1) & (teY == 1));
                FP = sum((class_preds == 1) & (teY == 0));
                FN = sum((class_preds == 0) & (teY == 1));
                
                prec = TP / max(TP + FP, 1);
                rec = TP / max(TP + FN, 1);
                f1_scores(k) = (2 * prec * rec) / max(prec + rec, 1e-10);
                auc_scores(k) = AUC;
            catch ME
                f1_scores(k) = 0;
                auc_scores(k) = 0.5;
                fold_rules(k) = max_rules;
            end
        end
        
        m_f1 = mean(f1_scores, 'omitnan');
        m_auc = mean(auc_scores, 'omitnan');
        nRules = mean(fold_rules, 'omitnan');
        nFeatures = sum(bin_feat);
        
        if isnan(nRules), nRules = max_rules; end
        
        fit_val = w1 * m_f1 + w2 * m_auc - w3 * (nRules / max_rules) - w4 * (nFeatures / n_features);
        
        cache(key) = struct('fitness', fit_val, 'rules', nRules, 'f1', m_f1, 'auc', m_auc);
        
        all_evaluated{end+1} = {bin_feat, params, fit_val};
        all_evaluated_fitness(end+1) = fit_val;
    end
    
    %% ============= PHASE 1: FA Feature Selection =============
    fprintf('--- Phase 1: FA Feature Exploration ---\n');
    
    fa_pop_size = 10;
    fa_max_gen = 5;
    alpha = 0.5;
    beta0 = 1.0;
    gamma_fa = 1.0;
    alpha_damp = 0.9;
    
    fireflies = repmat(lb, fa_pop_size, 1) + rand(fa_pop_size, dim) .* repmat(ub - lb, fa_pop_size, 1);
    fa_fitness = -inf(fa_pop_size, 1);
    
    for gen = 1:fa_max_gen
        % Evaluate all fireflies
        rules_log = zeros(fa_pop_size, 1);
        for i = 1:fa_pop_size
            [fa_fitness(i), rules_log(i), ~, ~] = eval_config(fireflies(i, :));
        end
        
        % Move fireflies toward brighter ones
        fireflies_new = fireflies;
        for i = 1:fa_pop_size
            for j = 1:fa_pop_size
                if fa_fitness(j) > fa_fitness(i)
                    r = norm(fireflies(i, :) - fireflies(j, :)) / sqrt(dim);
                    beta = beta0 * exp(-gamma_fa * r^2);
                    fireflies_new(i, :) = fireflies(i, :) + ...
                        beta * (fireflies(j, :) - fireflies(i, :)) + ...
                        alpha * (rand(1, dim) - 0.5) .* (ub - lb);
                    fireflies_new(i, :) = max(fireflies_new(i, :), lb);
                    fireflies_new(i, :) = min(fireflies_new(i, :), ub);
                end
            end
        end
        
        fireflies = fireflies_new;
        alpha = alpha * alpha_damp;
        
        [gen_best_fit, best_idx] = max(fa_fitness);
        best_features = fireflies(best_idx, 1:n_features) >= 0.5;
        best_radius = fireflies(best_idx, n_features+1);
        fprintf('FA Gen %2d | Best Fit: %7.4f | Rules: %4.1f | Feats: %2d | Radius: %.2f\n', ...
            gen, gen_best_fit, rules_log(best_idx), sum(best_features), best_radius);
    end
    
    % Extract best feature mask from Phase 1
    [best_fa_fitness, best_fa_idx] = max(all_evaluated_fitness);
    fa_best_config = all_evaluated{best_fa_idx};
    fa_best_features = fa_best_config{1};   % logical mask
    fa_best_params = fa_best_config{2};     % [radius, squash, accept, reject]
    
    fprintf('Phase 1 Complete: Fit=%.4f | Features=%d | Params=[%.2f, %.2f, %.2f, %.2f]\n', ...
        best_fa_fitness, sum(fa_best_features), ...
        fa_best_params(1), fa_best_params(2), fa_best_params(3), fa_best_params(4));
    
    %% ============= PHASE 2: PSO Parameter Tuning =============
    fprintf('--- Phase 2: PSO Parameter Refinement ---\n');
    
    pso_pop_size = 10;
    pso_max_gen = 5;
    
    % Initialize particles in 4D param space
    particles = repmat(lb_params, pso_pop_size, 1) + ...
        rand(pso_pop_size, dim_params) .* repmat(ub_params - lb_params, pso_pop_size, 1);
    particles(1, :) = fa_best_params;  % Seed particle 1 with Phase 1's best
    
    velocities = zeros(pso_pop_size, dim_params);
    pso_fitness = -inf(pso_pop_size, 1);
    pbest = particles;
    pbest_fitness = -inf(pso_pop_size, 1);
    gbest = fa_best_params;
    gbest_fitness = -inf;
    
    w_pso = 0.729; c1 = 1.49445; c2 = 1.49445;
    
    pso_best_history = -inf;
    pso_stall = 0;
    
    for gen = 1:pso_max_gen
        for i = 1:pso_pop_size
            % Reconstruct full vector: locked features + variable params
            full_vec = [double(fa_best_features), particles(i, :)];
            [pso_fitness(i), ~, ~, ~] = eval_config(full_vec);
            
            if pso_fitness(i) > pbest_fitness(i)
                pbest_fitness(i) = pso_fitness(i);
                pbest(i, :) = particles(i, :);
            end
            if pso_fitness(i) > gbest_fitness
                gbest_fitness = pso_fitness(i);
                gbest = particles(i, :);
            end
        end
        
        % Update velocities and positions
        for i = 1:pso_pop_size
            r1 = rand(1, dim_params); r2 = rand(1, dim_params);
            velocities(i, :) = w_pso * velocities(i, :) + ...
                c1 * r1 .* (pbest(i, :) - particles(i, :)) + ...
                c2 * r2 .* (gbest - particles(i, :));
            particles(i, :) = particles(i, :) + velocities(i, :);
            particles(i, :) = max(particles(i, :), lb_params);
            particles(i, :) = min(particles(i, :), ub_params);
        end
        
        fprintf('PSO Gen %2d | Best Fit: %7.4f | Radius: %.2f\n', ...
            gen, gbest_fitness, gbest(1));
        
        % Early stopping for Phase 2
        if gbest_fitness > pso_best_history + 1e-4
            pso_best_history = gbest_fitness;
            pso_stall = 0;
        else
            pso_stall = pso_stall + 1;
        end
        if pso_stall >= 3
            fprintf('PSO early stopping.\n');
            break;
        end
    end
    
    % Return best overall configuration (from either phase)
    fprintf('\nExtracting Best Configuration...\n');
    [~, best_idx] = max(all_evaluated_fitness);
    best_config = all_evaluated{best_idx};
    bin_feat = best_config{1};
    params = best_config{2};
    fit = best_config{3};
    fprintf('Best Fit = %.4f | Feats = %d | Params = [%.2f, %.2f, %.2f, %.2f]\n', ...
        fit, sum(bin_feat), params(1), params(2), params(3), params(4));
end

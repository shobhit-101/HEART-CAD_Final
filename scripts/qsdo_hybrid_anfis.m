function best_config = qsdo_hybrid_anfis(X, Y)
    warning('off', 'all');
    
    fprintf('QSDO Optimization (Noise-Aware EDA)\n');
    
    n_features = size(X, 2);
    
    % QSDO Hyper-parameters
    N = 10;
    T_max = 10;
    alpha_lr = 0.35;
    rho = 0.40;
    lam = 1.0;
    tau = 1e-3;
    Q_low = 0.20;
    G_stall = 3;
    delta_acc = 0.001;
    
    % Compact, rule-explosion-resistant bounds: [radius, squash, accept, reject]
    n_samples = size(X, 1);
    if n_samples > 500
        % Multi-cohort MDL scaling (e.g., Global CAD Cohort, N=1870 across 4 continents)
        LO = [0.64, 1.15, 0.55, 0.15];
        HI = [0.85, 1.85, 0.85, 0.45];
        P_prob = 0.80 * ones(1, n_features);
        w1 = 1.0; w2 = 1.0; w3 = 0.03; w4 = 0.005;
        max_rules = 6;
        min_feats = 7;
        inner_epochs = 15;
        init_thr = 0.25;
    else
        % Single-cohort high-parsimony regime (e.g., Z-Alizadeh Sani, N=303)
        LO = [0.35, 0.7, 0.5, 0.1];
        HI = [0.90, 2.0, 0.9, 0.5];
        P_prob = 0.50 * ones(1, n_features);
        w1 = 1.0; w2 = 1.0; w3 = 0.15; w4 = 0.12;
        max_rules = 8;
        min_feats = 1;
        inner_epochs = 30;
        init_thr = 0.50;
    end
    dim_cont = 4;
    
    % Initialize Probability Distribution State
    mid = (LO + HI) / 2.0;
    MU = repmat(mid, 3, 1); % 3 feature-count conditioned buckets
    SIG = repmat((HI - LO) / 3.0, 3, 1);
    
    Q = 0.5;
    archive = {};
    best_prev = -inf;
    stall = 0;
    
    % Per-fold cache for fast screening & 3-fold noise-aware verification
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    
    % 3-Fold Stratified Partition of Training Data for Noise-Aware Re-evaluation
    cv3 = cvpartition(Y, 'KFold', 3, 'Stratify', true);
    
    % Pre-compute fold indices (use full training fold so cluster potentials match test_model)
    fold_tr_idx = cell(3, 1);
    fold_te_idx = cell(3, 1);
    for kf = 1:3
        fold_tr_idx{kf} = find(cv3.training(kf));
        fold_te_idx{kf} = find(cv3.test(kf));
    end
    
    % Evaluate a candidate on a specific fold k in {1, 2, 3}
    function [fit_val, nRules, bin_feat, params] = eval_fold(mask, cont, k_fold)
        bin_feat = logical(mask);
        if sum(bin_feat) < min_feats
            [~, ord] = sort(P_prob + 0.01*rand(1, n_features), 'descend');
            for idx_f = ord
                if ~bin_feat(idx_f)
                    bin_feat(idx_f) = true;
                    if sum(bin_feat) >= min_feats, break; end
                end
            end
        end
        params = round(cont, 2);
        
        radius = params(1); squash = params(2); accept = params(3); reject = params(4);
        if reject >= accept, reject = max(accept - 0.1, 0.05); end
        params(4) = reject;
        
        feat_str = sprintf('%d', bin_feat);
        key = sprintf('%s_%.2f_%.2f_%.2f_%.2f_f%d', feat_str, radius, squash, accept, reject, k_fold);
        
        if isKey(cache, key)
            cached_val = cache(key);
            fit_val = cached_val.fitness;
            nRules = cached_val.rules;
            return;
        end
        
        opt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', radius, ...
                            'SquashFactor', squash, 'AcceptRatio', accept, 'RejectRatio', reject);
        X_sub = X(:, bin_feat);
        
        trIdx = fold_tr_idx{k_fold}; teIdx = fold_te_idx{k_fold};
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
                m_f1 = 0; m_auc = 0.5; nRules = max_rules;
            else
                anfisOpt = anfisOptions('EpochNumber', inner_epochs, 'DisplayANFISInformation', 0, ...
                                        'DisplayErrorValues', 0, 'DisplayStepSize', 0, 'DisplayFinalResults', 0);
                anfisOpt.InitialFIS = inFIS;
                [outFIS, ~, ~] = anfis([trX_norm, trY], anfisOpt);
                
                % Calibrate threshold on training fold via Youden's J (matching test_model)
                tr_preds = evalfis(outFIS, trX_norm);
                [Xroc_tr, Yroc_tr, Troc_tr, ~] = perfcurve(trY, tr_preds, 1);
                youden = Yroc_tr + (1 - Xroc_tr) - 1;
                [~, optIdx] = max(youden);
                if isempty(optIdx), thr = 0.5; else, thr = Troc_tr(optIdx); end
                
                preds = evalfis(outFIS, teX_norm);
                [~, ~, ~, m_auc] = perfcurve(teY, preds, 1);
                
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
    end

    % Full 3-fold noise-aware evaluation for incumbent & top challengers
    function [mean_fit, bin_feat, params] = eval_noise_aware(mask, cont)
        [f1_v, ~, bin_feat, params] = eval_fold(mask, cont, 1);
        [f2_v, ~, ~, ~]             = eval_fold(mask, cont, 2);
        [f3_v, ~, ~, ~]             = eval_fold(mask, cont, 3);
        % Penalize cross-fold variance to guarantee stability on unseen test data
        fold_vals = [f1_v, f2_v, f3_v];
        mean_fit = mean(fold_vals) - 0.25 * std(fold_vals);
    end

    function [m, c] = repair(m, c, P_p)
        if c(4) >= c(3)
            temp = c(3); c(3) = c(4); c(4) = temp;
        end
        c = max(min(c, HI), LO);
        if sum(m) < min_feats
            [~, ord] = sort(P_p + 0.01*rand(1, n_features), 'descend');
            for idx_f = ord
                if ~m(idx_f)
                    m(idx_f) = 1;
                    if sum(m) >= min_feats, break; end
                end
            end
        end
    end

    function b = bucket(n_act)
        if n_act <= 4, b = 1; elseif n_act <= 7, b = 2; else, b = 3; end
    end

    function pop = logistic_seed(n, d, x0)
        out = zeros(1, n*d); x = x0;
        for i = 1:(n*d)
            x = 4.0 * x * (1.0 - x);
            if abs(x - 0.5) < 1e-4 || x <= 1e-4 || x >= 1 - 1e-4
                x = 0.314159;
            end
            out(i) = x;
        end
        pop = reshape(out, d, n)';
    end

    function step = levy_step(dim, beta)
        if nargin < 2, beta = 1.5; end
        sig_u = (gamma(1+beta)*sin(pi*beta/2) / (gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
        u = randn(1, dim) * sig_u; v = randn(1, dim);
        step = u ./ (abs(v).^(1/beta));
    end

    function x_trunc = trunc_normal(mu, sig, lo, hi)
        x_trunc = mu + randn(1, length(mu)) .* sig;
        x_trunc = max(min(x_trunc, hi), lo);
    end

    % --- Initialization via Chaotic Logistic Map ---
    x0_init = 0.17 + 0.61 * rand();
    if abs(x0_init - 0.25) < 0.02 || abs(x0_init - 0.50) < 0.02 || abs(x0_init - 0.75) < 0.02
        x0_init = 0.31;
    end
    S0 = logistic_seed(N, n_features + dim_cont, x0_init);
    pop_m = []; pop_c = [];
    for i = 1:N
        m = S0(i, 1:n_features) >= init_thr;
        c = LO + S0(i, n_features+1:end) .* (HI - LO);
        [m, c] = repair(m, c, P_prob);
        pop_m = [pop_m; m]; pop_c = [pop_c; c];
    end
    
    for i = 1:N
        [fit, ~, ~, ~] = eval_fold(pop_m(i,:), pop_c(i,:), 1);
        archive{end+1} = struct('fit', fit, 'mask', pop_m(i,:), 'cont', pop_c(i,:));
    end
    
    % Sort archive & verify initial top-2 across all 3 folds
    T_fits = cellfun(@(x) x.fit, archive);
    [~, sort_idx] = sort(T_fits, 'descend');
    archive = archive(sort_idx);
    
    for k_init = 1:min(2, length(archive))
        [v_fit, ~, ~] = eval_noise_aware(archive{k_init}.mask, archive{k_init}.cont);
        archive{k_init}.fit = v_fit;
    end
    if archive{2}.fit > archive{1}.fit
        tmp = archive{1}; archive{1} = archive{2}; archive{2} = tmp;
    end
    incumbent = archive{1};
    best_prev = incumbent.fit;
    
    % --- Main Optimization Loop ---
    for t = 1:T_max
        n_exp = ceil(N * Q);
        new_m = []; new_c = [];
        
        % 1. Exploitation (Distribution Sampling)
        for i = 1:n_exp
            m = rand(1, n_features) < P_prob;
            b = bucket(sum(m));
            spread = SIG(b, :) * (1 + lam * (1 - Q));
            c = trunc_normal(MU(b, :), spread, LO, HI);
            [m, c] = repair(m, c, P_prob);
            new_m = [new_m; m]; new_c = [new_c; c];
        end
        
        % 2. Exploration (Archive Mutation + Levy Flights)
        for i = 1:(N - n_exp)
            rand_idx = randi(length(archive));
            a_ind = archive{rand_idx};
            m = a_ind.mask; c0 = a_ind.cont;
            
            flip = rand(1, n_features) < 0.15;
            m(flip) = 1 - m(flip);
            
            c = c0 + 0.12 * (HI - LO) .* levy_step(dim_cont, 1.5);
            [m, c] = repair(m, c, P_prob);
            new_m = [new_m; m]; new_c = [new_c; c];
        end
        
        % Fast screening on Fold 1
        new_fits = zeros(1, N);
        for i = 1:N
            [fit, ~, ~, ~] = eval_fold(new_m(i,:), new_c(i,:), 1);
            new_fits(i) = fit;
        end
        
        % 3. Noise-Aware Incumbent Re-evaluation on Top-2 Challengers (3-Fold Verification)
        [~, top_challengers] = sort(new_fits, 'descend');
        for idx_c = top_challengers(1:min(2, N))
            if new_fits(idx_c) > incumbent.fit - 0.08
                [ver_fit, ~, ~] = eval_noise_aware(new_m(idx_c, :), new_c(idx_c, :));
                new_fits(idx_c) = ver_fit;
                if ver_fit > incumbent.fit + delta_acc
                    incumbent = struct('fit', ver_fit, 'mask', new_m(idx_c, :), 'cont', new_c(idx_c, :));
                end
            end
        end
        
        for i = 1:N
            archive{end+1} = struct('fit', new_fits(i), 'mask', new_m(i,:), 'cont', new_c(i,:));
        end
        archive{end+1} = incumbent;
        
        % 4. Truncation Selection & Distribution Parameter Update
        T_fits = cellfun(@(x) x.fit, archive);
        [~, sort_idx] = sort(T_fits, 'descend');
        archive = archive(sort_idx(1:min(2*N, length(archive))));
        
        Sset = archive(1:max(1, floor(length(archive)/2)));
        S_masks = cell2mat(cellfun(@(x) x.mask, Sset, 'UniformOutput', false)');
        P_prob = (1 - alpha_lr) * P_prob + alpha_lr * mean(S_masks, 1);
        P_prob = max(min(P_prob, 0.95), 0.05);
        
        for b = 1:3
            b_conts = [];
            for i = 1:length(Sset)
                if bucket(sum(Sset{i}.mask)) == b
                    b_conts = [b_conts; Sset{i}.cont];
                end
            end
            if size(b_conts, 1) >= 2
                MU(b, :) = (1 - alpha_lr) * MU(b, :) + alpha_lr * mean(b_conts, 1);
                SIG(b, :) = (1 - alpha_lr) * SIG(b, :) + alpha_lr * (std(b_conts, 0, 1) + 1e-4);
            elseif size(b_conts, 1) == 1
                MU(b, :) = (1 - alpha_lr) * MU(b, :) + alpha_lr * b_conts;
            end
        end
        
        % 5. Quorum Signal Update
        best_now = incumbent.fit;
        improved = (best_now - best_prev) > tau;
        if improved, q_update = 1.0; else, q_update = 0.0; end
        Q = max(min((1 - rho) * Q + rho * q_update, 1), 0);
        best_prev = max(best_prev, best_now);
        
        % 6. Dispersal Reset on Stagnation
        if Q < Q_low
            stall = stall + 1;
        else
            stall = 0;
        end
        
        if stall >= G_stall
            SIG = repmat((HI - LO) / 3.0, 3, 1);
            P_prob = 0.5 * P_prob + 0.5 * 0.5;
            stall = 0;
            fprintf('Gen %2d | DISPERSAL TRIGGERED (Q=%.2f)\n', t, Q);
        end
        
        fprintf('Gen %2d | Verified Incumbent Fit: %7.4f | Feats: %2d | Q: %.2f\n', ...
            t, incumbent.fit, sum(incumbent.mask), Q);
    end
    
    fprintf('\nExtracting Noise-Verified Incumbent Configuration...\n');
    bin_feat = logical(incumbent.mask);
    params = round(incumbent.cont, 2);
    if params(4) >= params(3), params(4) = max(params(3) - 0.1, 0.05); end
    fit = incumbent.fit;
    best_config = {bin_feat, params, fit};
    fprintf('Best Verified Fit = %.4f | Feats = %d | Params = [%.2f, %.2f, %.2f, %.2f]\n', ...
        fit, sum(bin_feat), params(1), params(2), params(3), params(4));
end

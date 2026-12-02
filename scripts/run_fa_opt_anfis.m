% Orchestrates the end-to-end FA-OPT-SC-ANFIS pipeline

function run_fa_opt_anfis()
    warning('off', 'all');
    rng(42);
    
    fprintf(' STARTING FA-OPT-SC-ANFIS PIPELINE \n');
    
    % Load Data
    dataPath = '../processed-data/indian_processed.csv';
    data = readtable(dataPath);
    allFeatures = {'age','sex','cp','trestbps','chol','thalach','exang','oldpeak','slope','ca'};
    targetFeature = 'target';
    X = data{:, allFeatures};
    Y = data{:, targetFeature};
    
    % Load Statlog for Option B 10-Fold Transfer
    statlogDataPath = '../processed-data/statlog_processed.csv';
    statlog = readtable(statlogDataPath);
    statX = statlog{:, allFeatures};
    statY = statlog{:, targetFeature};
    
    num_seeds = 10;
    fprintf('\n REPEATED 80/20 HOLD-OUT CV (AVERAGED OVER %d SEEDS) \n', num_seeds);
    
    seed_Acc = zeros(num_seeds, 1);
    seed_Sens = zeros(num_seeds, 1);
    seed_Spec = zeros(num_seeds, 1);
    seed_Prec = zeros(num_seeds, 1);
    seed_F1 = zeros(num_seeds, 1);
    seed_AUC = zeros(num_seeds, 1);
    seed_Rules = zeros(num_seeds, 1);
    
    seed_stat_Acc = zeros(num_seeds, 1);
    seed_stat_Sens = zeros(num_seeds, 1);
    seed_stat_Spec = zeros(num_seeds, 1);
    seed_stat_Prec = zeros(num_seeds, 1);
    seed_stat_F1 = zeros(num_seeds, 1);
    seed_stat_AUC = zeros(num_seeds, 1);
    
    all_anfis_preds = NaN(length(Y), 1);
    
    for seed = 1:num_seeds
        rng(seed * 42);
        fprintf('\n=== SEED %d ===\n', seed);
        cv = cvpartition(Y, 'HoldOut', 0.2, 'Stratify', true);
        
        trIdx = cv.training;
        teIdx = cv.test;
        
        trX_full = X(trIdx, :);
        trY = Y(trIdx);
        
        % FA optimization on training data ONLY
        fold_config = fa_hybrid_anfis(trX_full, trY);
        bin_feat = fold_config{1};
        params = fold_config{2};
        
        trX = trX_full(:, bin_feat);
        teX = X(teIdx, bin_feat);
        teY = Y(teIdx);
        
        [trX_n, mu, sigma] = zscore(trX);
        sigma(sigma == 0) = 1;
        teX_n = (teX - mu) ./ sigma;
        
        opt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', params(1), ...
                            'SquashFactor', params(2), 'AcceptRatio', params(3), 'RejectRatio', params(4));
        try
            inFIS = genfis(trX_n, trY, opt);
            try num_rules = length(inFIS.Rules); catch num_rules = length(inFIS.rule); end
            if num_rules <= 1
                disp('Too few rules, fallback to default radius 0.5');
                opt.ClusterInfluenceRange = 0.5;
                inFIS = genfis(trX_n, trY, opt);
            end
            
            anfisOpt = anfisOptions('EpochNumber', 50, 'DisplayANFISInformation', 0, ...
                                    'DisplayErrorValues', 0, 'DisplayStepSize', 0, 'DisplayFinalResults', 0);
            anfisOpt.InitialFIS = inFIS;
            [baseFIS, ~, ~] = anfis([trX_n, trY], anfisOpt);
            
            try Rules_k = length(baseFIS.Rules); catch Rules_k = length(baseFIS.rule); end
            seed_Rules(seed) = Rules_k;
            
            % THRESHOLD TUNING: Tune on training data using Youden's Index
            tr_preds = evalfis(baseFIS, trX_n);
            [Xroc_tr, Yroc_tr, Troc_tr, ~] = perfcurve(trY, tr_preds, 1);
            youden_index = Yroc_tr + (1 - Xroc_tr) - 1;
            [~, optIdx] = max(youden_index);
            if isempty(optIdx), thr = 0.5; else, thr = Troc_tr(optIdx); end
            
            preds = evalfis(baseFIS, teX_n);
            [~, ~, ~, AUC] = perfcurve(teY, preds, 1);
            
            class_preds = double(preds >= thr);
            all_anfis_preds(teIdx) = class_preds;
            
            TP = sum(class_preds == 1 & teY == 1);
            TN = sum(class_preds == 0 & teY == 0);
            FP = sum(class_preds == 1 & teY == 0);
            FN = sum(class_preds == 0 & teY == 1);
            
            seed_Acc(seed) = (TP + TN) / length(teY);
            seed_Sens(seed) = TP / max(TP + FN, 1);
            seed_Spec(seed) = TN / max(TN + FP, 1);
            seed_Prec(seed) = TP / max(TP + FP, 1);
            seed_F1(seed) = (2 * TP) / max((2 * TP + FP + FN), 1);
            seed_AUC(seed) = AUC;
            
            % Statlog evaluation (Option B)
            statX_sub = statX(:, bin_feat);
            statX_n = (statX_sub - mu) ./ sigma;
            
            s_preds = evalfis(baseFIS, statX_n);
            [~, ~, ~, s_AUC] = perfcurve(statY, s_preds, 1);
            s_class_preds = double(s_preds >= thr);
            
            s_TP = sum(s_class_preds == 1 & statY == 1);
            s_TN = sum(s_class_preds == 0 & statY == 0);
            s_FP = sum(s_class_preds == 1 & statY == 0);
            s_FN = sum(s_class_preds == 0 & statY == 1);
            
            seed_stat_Acc(seed) = (s_TP + s_TN) / length(statY);
            seed_stat_Sens(seed) = s_TP / max(s_TP + s_FN, 1);
            seed_stat_Spec(seed) = s_TN / max(s_TN + s_FP, 1);
            seed_stat_Prec(seed) = s_TP / max(s_TP + s_FP, 1);
            seed_stat_F1(seed) = (2 * s_TP) / max((2 * s_TP + s_FP + s_FN), 1);
            seed_stat_AUC(seed) = s_AUC;
            
        catch ME
            fprintf('Seed %d failed: %s\n', seed, ME.message);
            seed_Acc(seed) = NaN;
            seed_Sens(seed) = NaN;
            seed_Spec(seed) = NaN;
            seed_Prec(seed) = NaN;
            seed_F1(seed) = NaN;
            seed_AUC(seed) = NaN;
            seed_Rules(seed) = NaN;
            
            seed_stat_Acc(seed) = NaN;
            seed_stat_Sens(seed) = NaN;
            seed_stat_Spec(seed) = NaN;
            seed_stat_Prec(seed) = NaN;
            seed_stat_F1(seed) = NaN;
            seed_stat_AUC(seed) = NaN;
        end
        fprintf('Seed %d -> Acc: %.4f, AUC: %.4f, Rules: %.1f\n', seed, seed_Acc(seed), seed_AUC(seed), seed_Rules(seed));
    end
    
    T_preds = table((0:length(Y)-1)', Y, all_anfis_preds, 'VariableNames', {'Row_ID', 'True_Label', 'Pred_Label'});
    writetable(T_preds, '../results/anfis_predictions.csv');
    
    fprintf('\nFINAL FA-OPT-SC-ANFIS INDIAN RESULTS (%d SEEDS):\n', num_seeds);
    fprintf('Accuracy: %.4f +/- %.4f\n', mean(seed_Acc, 'omitnan'), std(seed_Acc, 'omitnan'));
    fprintf('F1 Score: %.4f +/- %.4f\n', mean(seed_F1, 'omitnan'), std(seed_F1, 'omitnan'));
    fprintf('ROC AUC : %.4f +/- %.4f\n', mean(seed_AUC, 'omitnan'), std(seed_AUC, 'omitnan'));
    fprintf('Rules   : %.1f +/- %.1f\n', mean(seed_Rules, 'omitnan'), std(seed_Rules, 'omitnan'));
    
    fprintf('\nTRAINING FINAL DEPLOYMENT MODEL (FULL DATASET)\n');
    % Run one final FA on the entirety of Indian to construct the model
    % intended for external dataset evaluation.
    final_config = fa_hybrid_anfis(X, Y);
    bin_feat = final_config{1};
    params = final_config{2};
    feat_names = allFeatures(bin_feat);
    
    % Train FULL INDIAN
    full_cv_X = X(:, bin_feat);
    [fullX_n, mu_full, sig_full] = zscore(full_cv_X);
    sig_full(sig_full == 0) = 1;
    
    opt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', params(1), ...
                        'SquashFactor', params(2), 'AcceptRatio', params(3), 'RejectRatio', params(4));
    fullFIS = genfis(fullX_n, Y, opt);
    anfisOpt = anfisOptions('EpochNumber', 50, 'DisplayANFISInformation', 0, ...
                            'DisplayErrorValues', 0, 'DisplayStepSize', 0, 'DisplayFinalResults', 0);
    anfisOpt.InitialFIS = fullFIS;
    [trainedFullFIS, ~, ~] = anfis([fullX_n, Y], anfisOpt);
    finalPrunedFIS_Indian = trainedFullFIS;
    
    % Compute threshold on Indian (Source)
    indian_preds_full = evalfis(finalPrunedFIS_Indian, fullX_n);
    [Xroc_c, Yroc_c, Troc_c, ~] = perfcurve(Y, indian_preds_full, 1);
    score_thr_c = 0.6 * Yroc_c + 0.4 * (1 - Xroc_c);
    [~, optIdx_c] = max(score_thr_c);
    if isempty(optIdx_c), source_thr = 0.5; else, source_thr = Troc_c(optIdx_c); end
    
    % EXPERIMENT 2: External Validation (Indian -> Statlog) via 10-fold CV
    fprintf('\n EXPERIMENT 2: INDIAN -> STATLOG (80/20 HOLD-OUT AVERAGED) \n');
    stat_Acc = mean(seed_stat_Acc, 'omitnan');
    stat_Sens = mean(seed_stat_Sens, 'omitnan');
    stat_Spec = mean(seed_stat_Spec, 'omitnan');
    stat_Prec = mean(seed_stat_Prec, 'omitnan');
    stat_F1 = mean(seed_stat_F1, 'omitnan');
    stat_AUC = mean(seed_stat_AUC, 'omitnan');
    
    fprintf('Accuracy    : %.4f\n', stat_Acc);
    fprintf('Sensitivity : %.4f\n', stat_Sens);
    fprintf('Specificity : %.4f\n', stat_Spec);
    fprintf('Precision   : %.4f\n', stat_Prec);
    fprintf('F1 Score    : %.4f\n', stat_F1);
    fprintf('ROC AUC     : %.4f\n', stat_AUC);
    
    statX_sub = statX(:, bin_feat);
    
    % EXPERIMENT 3: External Validation (Indian+Statlog -> Cleveland)
    fprintf('\n EXPERIMENT 3: INDIAN+STATLOG -> CLEVELAND \n');
    cleveDataPath = '../processed-data/cleveland_processed.csv';
    cleve = readtable(cleveDataPath);
    indX = cleve{:, allFeatures};
    indY = cleve{:, targetFeature};
    
    indX_sub = indX(:, bin_feat);
    
    % Combine Indian and Statlog
    combX = [X(:, bin_feat); statX_sub];
    combY = [Y; statY];
    
    [combX_n, mu_comb, sig_comb] = zscore(combX);
    sig_comb(sig_comb == 0) = 1;
    
    opt_comb = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', params(1), ...
                        'SquashFactor', params(2), 'AcceptRatio', params(3), 'RejectRatio', params(4));
    combFIS_in = genfis(combX_n, combY, opt_comb);
    try num_rules_comb = length(combFIS_in.Rules); catch num_rules_comb = length(combFIS_in.rule); end
    if num_rules_comb <= 1
        disp('Too few rules for combined FIS, fallback to default radius 0.5');
        opt_comb.ClusterInfluenceRange = 0.5;
        combFIS_in = genfis(combX_n, combY, opt_comb);
    end
    
    anfisOpt.InitialFIS = combFIS_in;
    [trainedCombFIS, ~, ~] = anfis([combX_n, combY], anfisOpt);
    finalPrunedFIS_Comb = trainedCombFIS;
    
    % Scale Cleveland with Combined statistics
    indX_n = (indX_sub - mu_comb) ./ sig_comb;
    
    % Compute threshold on Combined Indian+Statlog (Source)
    comb_preds_full = evalfis(finalPrunedFIS_Comb, combX_n);
    [Xroc_cb, Yroc_cb, Troc_cb, ~] = perfcurve(combY, comb_preds_full, 1);
    score_thr_cb = 0.6 * Yroc_cb + 0.4 * (1 - Xroc_cb);
    [~, optIdx_cb] = max(score_thr_cb);
    if isempty(optIdx_cb), comb_source_thr = 0.5; else, comb_source_thr = Troc_cb(optIdx_cb); end
    
    ind_preds = evalfis(finalPrunedFIS_Comb, indX_n);
    [~, ~, ~, ind_AUC] = perfcurve(indY, ind_preds, 1);
    
    % Use frozen source threshold
    ind_class_preds = double(ind_preds >= comb_source_thr);
    TP_ind = sum(ind_class_preds == 1 & indY == 1);
    TN_ind = sum(ind_class_preds == 0 & indY == 0);
    FP_ind = sum(ind_class_preds == 1 & indY == 0);
    FN_ind = sum(ind_class_preds == 0 & indY == 1);
    
    ind_Acc  = (TP_ind + TN_ind) / length(indY);
    ind_Sens = TP_ind / max(TP_ind + FN_ind, 1);
    ind_Spec = TN_ind / max(TN_ind + FP_ind, 1);
    ind_Prec = TP_ind / max(TP_ind + FP_ind, 1);
    ind_F1   = (2 * TP_ind) / max((2 * TP_ind + FP_ind + FN_ind), 1);
    
    fprintf('Accuracy    : %.4f\n', ind_Acc);
    fprintf('Sensitivity : %.4f\n', ind_Sens);
    fprintf('Specificity : %.4f\n', ind_Spec);
    fprintf('Precision   : %.4f\n', ind_Prec);
    fprintf('F1 Score    : %.4f\n', ind_F1);
    fprintf('ROC AUC     : %.4f\n', ind_AUC);
    
    % Interpretability
    fprintf('\n EXTRACTING RULES \n');
    
    % Optimal threshold for Indian model already computed as source_thr
    fprintf('\n[MODEL A: INDIAN-ONLY RULES] (Threshold: %.2f)\n', source_thr);
    try num_r_indian = length(finalPrunedFIS_Indian.Rules); catch num_r_indian = length(finalPrunedFIS_Indian.rule); end
    for r=1:num_r_indian
        fprintf('Rule %d: IF ', r);
        conds = {};
        y_center = 0;
        for f=1:length(feat_names)
            try mf_idx = finalPrunedFIS_Indian.Rules(r).Antecedent(f); catch mf_idx = finalPrunedFIS_Indian.rule(r).antecedent(f); end
            if mf_idx ~= 0
                conds{end+1} = getInterpretiveMF(finalPrunedFIS_Indian, f, mf_idx, feat_names{f}, mu_full, sig_full); %#ok<AGROW>
                
                try 
                    mf_params = finalPrunedFIS_Indian.Inputs(f).MembershipFunctions(mf_idx).Parameters; 
                catch 
                    mf_params = finalPrunedFIS_Indian.input(f).mf(mf_idx).params; 
                end
                if length(mf_params) >= 2, c_val = mf_params(2); else, c_val = mean(mf_params); end
                
                try
                    out_params = finalPrunedFIS_Indian.Outputs(1).MembershipFunctions(r).Parameters;
                catch
                    out_params = finalPrunedFIS_Indian.output(1).mf(r).params;
                end
                p_f = out_params(f);
                y_center = y_center + (p_f * c_val);
            end
        end
        try
            out_params_end = finalPrunedFIS_Indian.Outputs(1).MembershipFunctions(r).Parameters(end);
        catch
            out_params_end = finalPrunedFIS_Indian.output(1).mf(r).params(end);
        end
        risk_val = out_params_end + y_center;
        
        risk_label = 'Low';
        if risk_val >= source_thr, risk_label = 'High'; end
        fprintf('%s THEN Risk is %s (Score: %.2f)\n', strjoin(conds, ' AND '), risk_label, risk_val);
    end
    
    % Optimal threshold for Combined model already computed as comb_source_thr
    fprintf('\n[MODEL B: INDIAN+STATLOG RULES] (Threshold: %.2f)\n', comb_source_thr);
    try num_r_comb = length(finalPrunedFIS_Comb.Rules); catch num_r_comb = length(finalPrunedFIS_Comb.rule); end
    for r=1:num_r_comb
        fprintf('Rule %d: IF ', r);
        conds = {};
        y_center = 0;
        for f=1:length(feat_names)
            try mf_idx = finalPrunedFIS_Comb.Rules(r).Antecedent(f); catch mf_idx = finalPrunedFIS_Comb.rule(r).antecedent(f); end
            if mf_idx ~= 0
                conds{end+1} = getInterpretiveMF(finalPrunedFIS_Comb, f, mf_idx, feat_names{f}, mu_comb, sig_comb); %#ok<AGROW>
                
                try 
                    mf_params = finalPrunedFIS_Comb.Inputs(f).MembershipFunctions(mf_idx).Parameters; 
                catch 
                    mf_params = finalPrunedFIS_Comb.input(f).mf(mf_idx).params; 
                end
                if length(mf_params) >= 2, c_val = mf_params(2); else, c_val = mean(mf_params); end
                
                try
                    out_params = finalPrunedFIS_Comb.Outputs(1).MembershipFunctions(r).Parameters;
                catch
                    out_params = finalPrunedFIS_Comb.output(1).mf(r).params;
                end
                p_f = out_params(f);
                y_center = y_center + (p_f * c_val);
            end
        end
        try
            out_params_end = finalPrunedFIS_Comb.Outputs(1).MembershipFunctions(r).Parameters(end);
        catch
            out_params_end = finalPrunedFIS_Comb.output(1).mf(r).params(end);
        end
        risk_val = out_params_end + y_center;
        
        risk_label = 'Low';
        if risk_val >= comb_source_thr, risk_label = 'High'; end
        fprintf('%s THEN Risk is %s (Score: %.2f)\n', strjoin(conds, ' AND '), risk_label, risk_val);
    end
    
    metrics = struct('Acc', seed_Acc, 'Sens', seed_Sens, 'Spec', seed_Spec, 'Prec', seed_Prec, 'F1', seed_F1, 'AUC', seed_AUC, 'Rules', seed_Rules);
    final_results = struct('metrics', metrics, ...
        'statlog', struct('acc', stat_Acc, 'sens', stat_Sens, 'spec', stat_Spec, 'prec', stat_Prec, 'f1', stat_F1, 'auc', stat_AUC), ...
        'indian', struct('acc', ind_Acc, 'sens', ind_Sens, 'spec', ind_Spec, 'prec', ind_Prec, 'f1', ind_F1, 'auc', ind_AUC), ...
        'rules_indian', num_r_indian, ...
        'rules_combined', num_r_comb, ...
        'selected_features', {{feat_names}});
    
    save('../results/final_model_workspace.mat', 'finalPrunedFIS_Indian', 'finalPrunedFIS_Comb', 'final_results', 'bin_feat', 'mu_full', 'sig_full', 'mu_comb', 'sig_comb', 'source_thr', 'comb_source_thr');
    fprintf('\n ALL PIPELINES COMPLETED \n');
end

function str = getInterpretiveMF(fis, f, mf_idx, feat_name, mu, sig)
    try 
        params = fis.Inputs(f).MembershipFunctions(mf_idx).Parameters; 
    catch 
        params = fis.input(f).mf(mf_idx).params; 
    end
    
    if length(params) >= 2
        z_val = params(2); 
    else
        z_val = mean(params); 
    end
    raw_val = z_val * sig(f) + mu(f);
    
    if strcmp(feat_name, 'sex')
        if round(raw_val) >= 1, val_str = 'Male'; else, val_str = 'Female'; end
    elseif strcmp(feat_name, 'exang')
        if round(raw_val) >= 1, val_str = 'Yes'; else, val_str = 'No'; end
    elseif strcmp(feat_name, 'cp')
        val_str = sprintf('Type %d', max(0, min(3, round(raw_val))));
    elseif strcmp(feat_name, 'ca')
        val_str = sprintf('%d vessels', max(0, min(3, round(raw_val))));
    elseif strcmp(feat_name, 'slope')
        val_str = sprintf('Type %d', max(0, min(2, round(raw_val))));
    elseif strcmp(feat_name, 'thalach')
        val_str = sprintf('~%.0f bpm', raw_val);
    elseif strcmp(feat_name, 'oldpeak')
        val_str = sprintf('~%.1f mm', raw_val);
    elseif strcmp(feat_name, 'age')
        val_str = sprintf('~%.0f yrs', raw_val);
    elseif strcmp(feat_name, 'trestbps')
        val_str = sprintf('~%.0f mmHg', raw_val);
    elseif strcmp(feat_name, 'chol')
        val_str = sprintf('~%.0f mg/dl', raw_val);
    else
        val_str = sprintf('~%.1f', raw_val);
    end
    
    str = sprintf('(%s is %s)', feat_name, val_str);
end

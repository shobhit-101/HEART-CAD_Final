% run_optimizer_ablation.m
% Orchestrates the 5-Optimizer Ablation Study (RS vs PSO vs GA vs SA vs QSDO)

function run_optimizer_ablation(dataPath, num_seeds)
    warning('off', 'all');
    if nargin < 1 || isempty(dataPath)
        dataPath = '../processed-data/global_cad_cohort.csv';
    end
    if nargin < 2 || isempty(num_seeds)
        num_seeds = 25;
    end
    
    fprintf(' STARTING 5-OPTIMIZER ABLATION SUITE (RS vs PSO vs GA vs SA vs QSDO) \n');
    fprintf(' Dataset: %s | Seeds: %d \n', dataPath, num_seeds);
    
    data = readtable(dataPath);
    allFeatures = {'age','sex','cp','trestbps','chol','thalach','exang','oldpeak','slope','ca'};
    targetFeature = 'target';
    X = data{:, allFeatures};
    Y = data{:, targetFeature};
    
    optimizers = {'rs', 'pso', 'ga', 'sa', 'qsdo'};
    results = struct();
    
    for opt_idx = 1:length(optimizers)
        opt_name = optimizers{opt_idx};
        fprintf('\n=== EVALUATING %s ===\n', upper(opt_name));
        
        seed_Acc = NaN(num_seeds, 1);
        seed_F1 = NaN(num_seeds, 1);
        seed_AUC = NaN(num_seeds, 1);
        seed_Rules = NaN(num_seeds, 1);
        
        for seed = 1:num_seeds
            rng(seed * 42);
            cv = cvpartition(Y, 'HoldOut', 0.2, 'Stratify', true);
            
            trIdx = cv.training;
            teIdx = cv.test;
            
            trX_full = X(trIdx, :);
            trY = Y(trIdx);
            
            rng(seed);
            func_name = str2func(sprintf('%s_hybrid_anfis', opt_name));
            fold_config = func_name(trX_full, trY);
            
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
                try num_rules = length(inFIS.Rules); catch, num_rules = length(inFIS.rule); end
                if num_rules <= 1
                    opt.ClusterInfluenceRange = 0.5;
                    inFIS = genfis(trX_n, trY, opt);
                end
                
                anfisOpt = anfisOptions('EpochNumber', 50, 'DisplayANFISInformation', 0, ...
                                        'DisplayErrorValues', 0, 'DisplayStepSize', 0, 'DisplayFinalResults', 0);
                anfisOpt.InitialFIS = inFIS;
                [baseFIS, ~, ~] = anfis([trX_n, trY], anfisOpt);
                
                try Rules_k = length(baseFIS.Rules); catch, Rules_k = length(baseFIS.rule); end
                
                tr_preds = evalfis(baseFIS, trX_n);
                [Xroc_tr, Yroc_tr, Troc_tr, ~] = perfcurve(trY, tr_preds, 1);
                youden = Yroc_tr + (1 - Xroc_tr) - 1;
                [~, maxIdx] = max(youden);
                if isempty(maxIdx), thr = 0.5; else, thr = Troc_tr(maxIdx); end
                
                preds = evalfis(baseFIS, teX_n);
                [~, ~, ~, AUC] = perfcurve(teY, preds, 1);
                
                class_preds = double(preds >= thr);
                
                TP = sum(class_preds == 1 & teY == 1);
                TN = sum(class_preds == 0 & teY == 0);
                FP = sum(class_preds == 1 & teY == 0);
                FN = sum(class_preds == 0 & teY == 1);
                
                seed_Acc(seed) = (TP + TN) / length(teY);
                prec = TP / max(TP + FP, 1);
                rec = TP / max(TP + FN, 1);
                seed_F1(seed) = (2 * prec * rec) / max(prec + rec, 1e-10);
                seed_AUC(seed) = AUC;
                seed_Rules(seed) = Rules_k;
                
                fprintf('Seed %d (%s) -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %.1f\n', ...
                    seed, upper(opt_name), seed_Acc(seed), seed_AUC(seed), seed_F1(seed), seed_Rules(seed));
            catch ME
                fprintf('Seed %d (%s) failed: %s\n', seed, upper(opt_name), ME.message);
                seed_Acc(seed) = 0.5; seed_F1(seed) = 0; seed_AUC(seed) = 0.5; seed_Rules(seed) = 50;
            end
        end
        
        results.(opt_name) = struct(...
            'Acc_Mean', mean(seed_Acc, 'omitnan'), 'Acc_SD', std(seed_Acc, 'omitnan'), ...
            'F1_Mean', mean(seed_F1, 'omitnan'),   'F1_SD', std(seed_F1, 'omitnan'), ...
            'AUC_Mean', mean(seed_AUC, 'omitnan'), 'AUC_SD', std(seed_AUC, 'omitnan'), ...
            'Rules_Mean', mean(seed_Rules, 'omitnan'), ...
            'Acc_All', seed_Acc, 'F1_All', seed_F1, 'AUC_All', seed_AUC);
    end
    
    fprintf('\n\n| Optimizer | Accuracy (Mean +/- SD) | F1 Score (Mean +/- SD) | ROC AUC (Mean +/- SD) | Rules |\n');
    fprintf('|-----------|------------------------|------------------------|-----------------------|-------|\n');
    for opt_idx = 1:length(optimizers)
        n = optimizers{opt_idx};
        fprintf('| %-9s | %.4f +/- %.4f      | %.4f +/- %.4f      | %.4f +/- %.4f     | %.1f  |\n', ...
            upper(n), results.(n).Acc_Mean, results.(n).Acc_SD, ...
            results.(n).F1_Mean, results.(n).F1_SD, ...
            results.(n).AUC_Mean, results.(n).AUC_SD, results.(n).Rules_Mean);
    end
    
    save('../results/ablation_workspace_qsdo_suite.mat', 'results');
end

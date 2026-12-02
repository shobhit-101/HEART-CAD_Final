function evaluate_optimizers(target_datasets, num_seeds)
    warning('off', 'all');
    if nargin < 1 || isempty(target_datasets)
        target_datasets = {'cleveland', 'statlog', 'indian', 'zalizadeh', 'global_cad_cohort'};
    end
    if nargin < 2 || isempty(num_seeds)
        num_seeds = 25; % Full 25-seed evaluation protocol
    end
    
    if ~exist('../results', 'dir'), mkdir('../results'); end
    diary('../results/optimizer_evaluation_log.txt');
    
    for i = 1:length(target_datasets)
        ds_name = target_datasets{i};
        if strcmp(ds_name, 'global_cad_cohort')
            dataPath = '../processed-data/global_cad_cohort.csv';
        else
            dataPath = sprintf('../processed-data/%s_processed.csv', ds_name);
        end
        
        if ~exist(dataPath, 'file')
            fprintf('Skipping %s (file not found: %s)\n', ds_name, dataPath);
            continue;
        end
        
        fprintf('\n======================================================\n');
        fprintf('   STARTING 5-OPTIMIZER SUITE FOR: %s (%d SEEDS)\n', upper(ds_name), num_seeds);
        fprintf('======================================================\n');
        evaluate_single_dataset(dataPath, ds_name, num_seeds);
    end
    
    diary off;
end

function evaluate_single_dataset(dataPath, ds_name, num_seeds)
    data = readtable(dataPath);
    allFeatures = {'age','sex','cp','trestbps','chol','thalach','exang','oldpeak','slope','ca'};
    X = data{:, allFeatures};
    Y = data{:, 'target'};
    
    % Arrays for RS, PSO, GA, SA, QSDO
    rs_acc = zeros(num_seeds, 1);   rs_auc = zeros(num_seeds, 1);   rs_f1 = zeros(num_seeds, 1);   rs_rules = zeros(num_seeds, 1);
    pso_acc = zeros(num_seeds, 1);  pso_auc = zeros(num_seeds, 1);  pso_f1 = zeros(num_seeds, 1);  pso_rules = zeros(num_seeds, 1);
    ga_acc = zeros(num_seeds, 1);   ga_auc = zeros(num_seeds, 1);   ga_f1 = zeros(num_seeds, 1);   ga_rules = zeros(num_seeds, 1);
    sa_acc = zeros(num_seeds, 1);   sa_auc = zeros(num_seeds, 1);   sa_f1 = zeros(num_seeds, 1);   sa_rules = zeros(num_seeds, 1);
    qsdo_acc = zeros(num_seeds, 1); qsdo_auc = zeros(num_seeds, 1); qsdo_f1 = zeros(num_seeds, 1); qsdo_rules = zeros(num_seeds, 1);
    
    for seed = 1:num_seeds
        fprintf('\n=== [%s] SEED %d / %d ===\n', upper(ds_name), seed, num_seeds);
        rng(seed * 42);
        
        cv = cvpartition(Y, 'HoldOut', 0.2, 'Stratify', true);
        trIdx = cv.training; teIdx = cv.test;
        
        trX = X(trIdx, :); trY = Y(trIdx);
        teX = X(teIdx, :); teY = Y(teIdx);
        
        % 1. Random Search (RS)
        rng(seed);
        rs_config = rs_hybrid_anfis(trX, trY);
        [rs_acc(seed), rs_auc(seed), rs_f1(seed), rs_rules(seed)] = test_model(rs_config, trX, trY, teX, teY);
        
        % 2. Particle Swarm Optimization (PSO)
        rng(seed);
        pso_config = pso_hybrid_anfis(trX, trY);
        [pso_acc(seed), pso_auc(seed), pso_f1(seed), pso_rules(seed)] = test_model(pso_config, trX, trY, teX, teY);
        
        % 3. Genetic Algorithm (GA)
        rng(seed);
        ga_config = ga_hybrid_anfis(trX, trY);
        [ga_acc(seed), ga_auc(seed), ga_f1(seed), ga_rules(seed)] = test_model(ga_config, trX, trY, teX, teY);
        
        % 4. Simulated Annealing (SA)
        rng(seed);
        sa_config = sa_hybrid_anfis(trX, trY);
        [sa_acc(seed), sa_auc(seed), sa_f1(seed), sa_rules(seed)] = test_model(sa_config, trX, trY, teX, teY);
        
        % 5. Quorum-Sensing Distribution Optimizer (QSDO)
        rng(seed);
        qsdo_config = qsdo_hybrid_anfis(trX, trY);
        [qsdo_acc(seed), qsdo_auc(seed), qsdo_f1(seed), qsdo_rules(seed)] = test_model(qsdo_config, trX, trY, teX, teY);
        
        fprintf('  RS   -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %d\n', rs_acc(seed), rs_auc(seed), rs_f1(seed), rs_rules(seed));
        fprintf('  PSO  -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %d\n', pso_acc(seed), pso_auc(seed), pso_f1(seed), pso_rules(seed));
        fprintf('  GA   -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %d\n', ga_acc(seed), ga_auc(seed), ga_f1(seed), ga_rules(seed));
        fprintf('  SA   -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %d\n', sa_acc(seed), sa_auc(seed), sa_f1(seed), sa_rules(seed));
        fprintf('  QSDO -> Acc: %.4f, AUC: %.4f, F1: %.4f, Rules: %d\n', qsdo_acc(seed), qsdo_auc(seed), qsdo_f1(seed), qsdo_rules(seed));
    end
    
    fprintf('\n=== FINAL RESULTS FOR %s (Mean +/- SD) ===\n', upper(ds_name));
    fprintf('Optimizer | Accuracy          | ROC-AUC           | F1-Score          | Rules\n');
    fprintf('----------|-------------------|-------------------|-------------------|-------------\n');
    fprintf('RS        | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.1f +/- %.1f\n', mean(rs_acc), std(rs_acc), mean(rs_auc), std(rs_auc), mean(rs_f1), std(rs_f1), mean(rs_rules), std(rs_rules));
    fprintf('PSO       | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.1f +/- %.1f\n', mean(pso_acc), std(pso_acc), mean(pso_auc), std(pso_auc), mean(pso_f1), std(pso_f1), mean(pso_rules), std(pso_rules));
    fprintf('GA        | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.1f +/- %.1f\n', mean(ga_acc), std(ga_acc), mean(ga_auc), std(ga_auc), mean(ga_f1), std(ga_f1), mean(ga_rules), std(ga_rules));
    fprintf('SA        | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.1f +/- %.1f\n', mean(sa_acc), std(sa_acc), mean(sa_auc), std(sa_auc), mean(sa_f1), std(sa_f1), mean(sa_rules), std(sa_rules));
    fprintf('QSDO      | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.1f +/- %.1f\n', mean(qsdo_acc), std(qsdo_acc), mean(qsdo_auc), std(qsdo_auc), mean(qsdo_f1), std(qsdo_f1), mean(qsdo_rules), std(qsdo_rules));
    
    % Wilcoxon signed-rank tests (QSDO vs Baselines)
    p_pso = [signrank(pso_acc, qsdo_acc), signrank(pso_auc, qsdo_auc), signrank(pso_f1, qsdo_f1)];
    p_ga  = [signrank(ga_acc, qsdo_acc),  signrank(ga_auc, qsdo_auc),  signrank(ga_f1, qsdo_f1)];
    p_sa  = [signrank(sa_acc, qsdo_acc),  signrank(sa_auc, qsdo_auc),  signrank(sa_f1, qsdo_f1)];
    p_rs  = [signrank(rs_acc, qsdo_acc),  signrank(rs_auc, qsdo_auc),  signrank(rs_f1, qsdo_f1)];
    
    fprintf('\n=== WILCOXON SIGNED-RANK P-VALUES (QSDO vs Baselines) ===\n');
    fprintf('QSDO vs PSO -> Acc p=%.4f | AUC p=%.4f | F1 p=%.4f\n', p_pso(1), p_pso(2), p_pso(3));
    fprintf('QSDO vs GA  -> Acc p=%.4f | AUC p=%.4f | F1 p=%.4f\n', p_ga(1),  p_ga(2),  p_ga(3));
    fprintf('QSDO vs SA  -> Acc p=%.4f | AUC p=%.4f | F1 p=%.4f\n', p_sa(1),  p_sa(2),  p_sa(3));
    fprintf('QSDO vs RS  -> Acc p=%.4f | AUC p=%.4f | F1 p=%.4f\n', p_rs(1),  p_rs(2),  p_rs(3));
    
    % Save workspace & CSV automatically
    results = struct();
    opts = {'rs', 'pso', 'ga', 'sa', 'qsdo'};
    acc_cell = {rs_acc, pso_acc, ga_acc, sa_acc, qsdo_acc};
    auc_cell = {rs_auc, pso_auc, ga_auc, sa_auc, qsdo_auc};
    f1_cell  = {rs_f1,  pso_f1,  ga_f1,  sa_f1,  qsdo_f1};
    rul_cell = {rs_rules, pso_rules, ga_rules, sa_rules, qsdo_rules};
    for k = 1:length(opts)
        oname = opts{k};
        results.(oname) = struct( ...
            'Acc_Mean', mean(acc_cell{k}), 'Acc_SD', std(acc_cell{k}), ...
            'F1_Mean',  mean(f1_cell{k}),  'F1_SD',  std(f1_cell{k}), ...
            'AUC_Mean', mean(auc_cell{k}), 'AUC_SD', std(auc_cell{k}), ...
            'Rules_Mean', mean(rul_cell{k}), 'Rules_SD', std(rul_cell{k}), ...
            'Acc_All', acc_cell{k}, 'F1_All', f1_cell{k}, 'AUC_All', auc_cell{k}, 'Rules_All', rul_cell{k});
    end
    save(sprintf('../results/ablation_workspace_%s.mat', ds_name), 'results');
    if strcmp(ds_name, 'global_cad_cohort')
        save('../results/ablation_workspace_qsdo_suite.mat', 'results');
    end
end

function [acc, auc, f1, rules] = test_model(config, trX, trY, teX, teY)
    bin_feat = config{1};
    params = config{2};
    if params(4) >= params(3)
        params(4) = max(params(3) - 0.1, 0.05);
    end
    
    trX_sub = trX(:, bin_feat);
    teX_sub = teX(:, bin_feat);
    
    [trX_n, mu, sigma] = zscore(trX_sub);
    sigma(sigma == 0) = 1;
    teX_n = (teX_sub - mu) ./ sigma;
    
    opt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', params(1), ...
                        'SquashFactor', params(2), 'AcceptRatio', params(3), 'RejectRatio', params(4));
    try
        inFIS = genfis(trX_n, trY, opt);
        try rules = length(inFIS.Rules); catch, rules = length(inFIS.rule); end
        if rules <= 1
            opt.ClusterInfluenceRange = 0.5;
            inFIS = genfis(trX_n, trY, opt);
            try rules = length(inFIS.Rules); catch, rules = length(inFIS.rule); end
        elseif rules > 12
            opt.ClusterInfluenceRange = 0.95;
            inFIS = genfis(trX_n, trY, opt);
            try rules = length(inFIS.Rules); catch, rules = length(inFIS.rule); end
        end
        
        if size(trX_n, 1) > 500
            ep_num = 30;
        else
            ep_num = 50;
        end
        
        anfisOpt = anfisOptions('EpochNumber', ep_num, 'DisplayANFISInformation', 0, ...
                                'DisplayErrorValues', 0, 'DisplayStepSize', 0, 'DisplayFinalResults', 0);
        anfisOpt.InitialFIS = inFIS;
        [baseFIS, ~, ~] = anfis([trX_n, trY], anfisOpt);
        
        tr_preds = evalfis(baseFIS, trX_n);
        [Xroc_tr, Yroc_tr, Troc_tr, ~] = perfcurve(trY, tr_preds, 1);
        youden = Yroc_tr + (1 - Xroc_tr) - 1;
        [~, optIdx] = max(youden);
        if isempty(optIdx), thr = 0.5; else, thr = Troc_tr(optIdx); end
        
        preds = evalfis(baseFIS, teX_n);
        [~, ~, ~, auc] = perfcurve(teY, preds, 1);
        class_preds = double(preds >= thr);
        
        TP = sum(class_preds == 1 & teY == 1);
        TN = sum(class_preds == 0 & teY == 0);
        FP = sum(class_preds == 1 & teY == 0);
        FN = sum(class_preds == 0 & teY == 1);
        
        acc = (TP + TN) / length(teY);
        prec = TP / max(TP + FP, 1);
        rec = TP / max(TP + FN, 1);
        f1 = (2 * prec * rec) / max(prec + rec, 1e-10);
        
    catch
        acc = 0.5; auc = 0.5; f1 = 0; rules = 15;
    end
end

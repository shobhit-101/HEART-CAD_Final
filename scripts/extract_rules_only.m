function extract_rules_only()
    % Load the saved workspace so we don't have to retrain
    load('../results/final_model_workspace.mat');
    
    % Reconstruct feature names from bin_feat
    allFeatures = {'age','sex','cp','trestbps','chol','thalach','exang','oldpeak','slope','ca'};
    feat_names = allFeatures(bin_feat);
    
    fprintf('\nEXTRACTING TRUE RULE SCORES FROM SAVED MODEL...\n\n');
    
    % --- Model A ---
    fprintf('[MODEL A: INDIAN-ONLY RULES] (Threshold: 0.57)\n');   
    for r=1:length(finalPrunedFIS_Indian.rule)
        fprintf('Rule %d: IF ', r);
        conds = {};
        y_center = 0;
        for f=1:length(feat_names)
            mf_idx = finalPrunedFIS_Indian.rule(r).antecedent(f);
            if mf_idx ~= 0
                conds{end+1} = getInterpretiveMF(finalPrunedFIS_Indian, f, mf_idx, feat_names{f}, mu_full, sig_full);
                
                % Calculate linear contribution at cluster center
                try 
                    params = finalPrunedFIS_Indian.Inputs(f).MembershipFunctions(mf_idx).Parameters; 
                catch 
                    params = finalPrunedFIS_Indian.input(f).mf(mf_idx).params; 
                end
                if length(params) >= 2, c_val = params(2); else, c_val = mean(params); end
                
                % weight * center
                p_f = finalPrunedFIS_Indian.output(1).mf(r).params(f);
                y_center = y_center + (p_f * c_val);
            end
        end
        % Final score is sum of linear terms + bias
        risk_val = finalPrunedFIS_Indian.output(1).mf(r).params(end) + y_center;
        
        risk_label = 'Low';
        if risk_val >= 0.57, risk_label = 'High'; end
        fprintf('%s THEN Risk is %s (Score: %.2f)\n', strjoin(conds, ' AND '), risk_label, risk_val);
    end
    
    fprintf('\n');
    
    % --- Model B ---
    fprintf('[MODEL B: INDIAN+STATLOG RULES] (Threshold: 0.46)\n');
    for r=1:length(finalPrunedFIS_Comb.rule)
        fprintf('Rule %d: IF ', r);
        conds = {};
        y_center = 0;
        for f=1:length(feat_names)
            mf_idx = finalPrunedFIS_Comb.rule(r).antecedent(f);
            if mf_idx ~= 0
                conds{end+1} = getInterpretiveMF(finalPrunedFIS_Comb, f, mf_idx, feat_names{f}, mu_comb, sig_comb);
                
                % Calculate linear contribution at cluster center
                try 
                    params = finalPrunedFIS_Comb.Inputs(f).MembershipFunctions(mf_idx).Parameters; 
                catch 
                    params = finalPrunedFIS_Comb.input(f).mf(mf_idx).params; 
                end
                if length(params) >= 2, c_val = params(2); else, c_val = mean(params); end
                
                % weight * center
                p_f = finalPrunedFIS_Comb.output(1).mf(r).params(f);
                y_center = y_center + (p_f * c_val);
            end
        end
        % Final score is sum of linear terms + bias
        risk_val = finalPrunedFIS_Comb.output(1).mf(r).params(end) + y_center;
        
        risk_label = 'Low';
        if risk_val >= 0.46, risk_label = 'High'; end
        fprintf('%s THEN Risk is %s (Score: %.2f)\n', strjoin(conds, ' AND '), risk_label, risk_val);
    end
    
    fprintf('\nDone.\n');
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

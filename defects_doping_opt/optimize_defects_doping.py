import os
import sys
import pickle
import json
import argparse
import logging
import warnings
import random
import pandas as pd
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from pvk_bo.pvk_bo import PVKBO

logger = logging.getLogger(__name__)

def setup_logging(log_name):
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler = logging.FileHandler(log_name, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)

def load_defects_doping_data(file_path, target_col='eta', n_train=10, seed=42):
    """
    Load perovskite defects and doping dataset and split into training and test sets
    
    Args:
        file_path: Path to Excel file
        target_col: Target column name
        n_train: Number of training samples
        seed: Random seed
        
    Returns:
        Dictionary containing dataset information
    """
    # Read Excel file
    df = pd.read_excel(file_path)
    
    # Select feature columns and target column
    feature_cols = ['Nt_PVK/ETL', 'Nt_HTL/PVK', 'Na_PVK', 'Nd_PVK', 'Na_HTL', 'Nd_HTL', 'Na_ETL', 'Nd_ETL']
    target_col = 'eta'
    
    # Print dataset information
    print(f"Dataset shape: {df.shape}")
    print(f"Dataset columns: {df.columns.tolist()}")
    print(f"eta value range: {df[target_col].min()} - {df[target_col].max()}")
    print(f"eta value distribution: \n{df[target_col].describe()}")
    
    # Ensure all columns exist
    for col in feature_cols + [target_col]:
        if col not in df.columns:
            raise ValueError(f"Column {col} does not exist in the dataset")
    
    # Split training and test sets
    np.random.seed(seed)
    idx = np.random.permutation(len(df))
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    # Return dataset dictionary
    return {
        'train_x': X_train,
        'train_y': y_train,
        'test_x': X_test,
        'test_y': y_test,
        'feature_cols': feature_cols,
        'target_col': target_col,
        'df': df  # Add original DataFrame
    }

class DefectsDopingOptimizer:
    def __init__(self, task_context, dataset, seed):
        self.seed = seed
        self.task = task_context['task']
        self.metric = task_context['metric']
        self.dataset = dataset
        self.feature_cols = task_context['feature_cols']
        self.hyperparameter_constraints = task_context['hyperparameter_constraints']
        self.task_context = task_context
    
    def validate_and_normalize_config(self, config):
        """
        Validate and normalize configuration
        """
        normalized_config = {}
        for param, value in config.items():
            param_type = self.hyperparameter_constraints[param][0]
            if param_type == 'int':
                normalized_config[param] = int(value)
            elif param_type == 'float':
                normalized_config[param] = float(value)
            else:
                normalized_config[param] = value
        return normalized_config
    
    def generate_initialization(self, n_samples):
        """
        Generate initialization points
        """
        # Randomly select n_samples samples from dataset as initial points
        X_train = self.dataset['train_x']
        
        np.random.seed(self.seed)
        indices = np.random.choice(len(X_train), n_samples, replace=False)
        
        init_configs = []
        for idx in indices:
            config = {}
            for i, col in enumerate(self.feature_cols):
                config[col] = float(X_train[idx, i])
            init_configs.append(config)
        
    def _llm_select_initial_points(self, candidate_points, n_samples):
        """
        Use LLM to select the most promising initial points from candidates.
        """
        if not os.environ.get("OPENAI_API_KEY"):
            logger.warning("OPENAI_API_KEY not set, skipping LLM selection for initial points.")
            return None

        prompt_template = """
        You are an expert in materials science, specifically in perovskite defects and doping optimization.
        You are given a list of candidate material configurations, each defined by a set of parameters:
        {feature_cols_description}

        Your goal is to select the {n_samples} most promising configurations from the following list.
        Consider the typical ranges and optimal values for these parameters in high-performance perovskite materials.
        Focus on configurations that represent a diverse yet high-potential set for initial exploration.

        Candidate configurations:
        {candidate_list}

        Please output only the selected configurations as a comma-separated list of indices (e.g., 0, 5, 12).
        """

        feature_descriptions = {
            'Nt_PVK/ETL': 'Interface defect density between perovskite and electron transport layer (unit: cm^-2)',
            'Nt_HTL/PVK': 'Interface defect density between hole transport layer and perovskite (unit: cm^-2)',
            'Na_PVK': 'Acceptor doping concentration in perovskite (unit: cm^-3)',
            'Nd_PVK': 'Donor doping concentration in perovskite (unit: cm^-3)',
            'Na_HTL': 'Acceptor doping concentration in hole transport layer (unit: cm^-3)',
            'Nd_HTL': 'Donor doping concentration in hole transport layer (unit: cm^-3)',
            'Na_ETL': 'Acceptor doping concentration in electron transport layer (unit: cm^-3)',
            'Nd_ETL': 'Donor doping concentration in electron transport layer (unit: cm^-3)'
        }

        feature_cols_description = "\n".join([f"- {col}: {feature_descriptions.get(col, 'No description available.')}" for col in self.feature_cols])

        candidate_list_str = "\n".join([f"{i}: {config}" for i, config in enumerate(candidate_points)])

        prompt = prompt_template.format(
            feature_cols_description=feature_cols_description,
            n_samples=n_samples,
            candidate_list=candidate_list_str
        )

        try:
            from openai import OpenAI
            client = OpenAI()
            response = client.chat.completions.create(
                model="openchat",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                n=1,
                stop=None,
                temperature=0.7,
            )
            selected_indices_str = response.choices[0].message.content.strip()
            selected_indices = [int(idx) for idx in selected_indices_str.split(',')]
            logger.info(f"LLM selected initial points (indices): {selected_indices}")
            return [candidate_points[i] for i in selected_indices]
        except Exception as e:
            logger.error(f"Error during LLM selection for initial points: {e}")
            return None

    def generate_initialization(self, n_samples):
        """
        Generate initialization points, preferring LLM intelligent selection, falling back to random selection on failure.
        """
        X_all = self.dataset['df'][self.feature_cols].values
        if len(X_all) < n_samples:
            logger.warning(f"Dataset size ({len(X_all)}) is less than requested n_samples ({n_samples}). Generating random points.")
            # Fallback to random generation if dataset is too small
            init_configs = []
            for _ in range(n_samples):
                config = {}
                for col in self.feature_cols:
                    # Assuming numerical features with some default range if constraints not specified
                    # This part might need more sophisticated handling based on actual data ranges
                    if col in self.hyperparameter_constraints and len(self.hyperparameter_constraints[col]) > 2:
                        min_val, max_val = self.hyperparameter_constraints[col][2]
                        if self.hyperparameter_constraints[col][0] == 'int':
                            config[col] = random.randint(int(min_val), int(max_val))
                        else:
                            config[col] = random.uniform(min_val, max_val)
                    else:
                        # Default range if no specific constraint is found
                        config[col] = random.uniform(0.0, 1.0) # Placeholder, adjust as needed
                init_configs.append(config)
            return init_configs

        # 1. Randomly sample up to 50 candidate points from all data
        np.random.seed(self.seed)
        num_candidates_for_llm = min(50, len(X_all))
        candidate_indices = np.random.choice(len(X_all), num_candidates_for_llm, replace=False)
        candidate_points = []
        for idx in candidate_indices:
            config = {}
            for i, col in enumerate(self.feature_cols):
                config[col] = float(X_all[idx, i])
            candidate_points.append(config)

        # 2. Call LLM to select n_samples initial points from candidates
        logger.info(f"Attempting LLM-based initial point selection for {n_samples} samples from {num_candidates_for_llm} candidates.")
        llm_selected_points = self._llm_select_initial_points(candidate_points, n_samples)

        if llm_selected_points and len(llm_selected_points) == n_samples:
            logger.info("LLM successfully selected initial points.")
            return llm_selected_points
        else:
            logger.warning("LLM selection failed or returned insufficient points. Falling back to random selection.")
            # Fall back to traditional random selection method
            indices = np.random.choice(len(X_all), n_samples, replace=False)
            init_configs = []
            for idx in indices:
                config = {}
                for i, col in enumerate(self.feature_cols):
                    config[col] = float(X_all[idx, i])
                init_configs.append(config)
            return init_configs
    
    def evaluate_point(self, candidate_config):
        """
        Evaluate single point
        """
        # Normalize configuration
        candidate_config = self.validate_and_normalize_config(candidate_config)
        
        # Convert configuration to feature vector
        X = np.array([candidate_config[col] for col in self.feature_cols]).reshape(1, -1)
        
        # Find exact match in dataset
        # Use original DataFrame from task_context
        df = self.task_context['df']
        target_col = self.task_context['target_col']
        
        # Check if point exists in Excel
        found_exact_match = False
        eta = 0.0
        
        # Iterate through all rows in dataset
        for _, row in df.iterrows():
            # Check if all features match
            match = True
            for col in self.feature_cols:
                if abs(row[col] - candidate_config[col]) > 1e-6:  # Allow floating point error
                    match = False
                    break
            
            # If exact match found, use its eta value
            if match:
                eta = row[target_col]
                found_exact_match = True
                break
        
        # If no exact match found, find nearest point
        if not found_exact_match:
            # Calculate Euclidean distance
            X_all = np.vstack([self.dataset['train_x'], self.dataset['test_x']])
            y_all = np.concatenate([self.dataset['train_y'], self.dataset['test_y']])
            
            distances = np.sqrt(np.sum((X_all - X)**2, axis=1))
            nearest_idx = np.argmin(distances)
            eta = y_all[nearest_idx]
            
            print(f"Evaluating formulation: {candidate_config}")
            print(f"Exact match not found, using nearest point eta value: {eta:.4f}")
        else:
            print(f"Evaluating formulation: {candidate_config}")
            print(f"Found exact match, eta value: {eta:.4f}")
        
        # Return evaluation result
        return candidate_config, {'score': eta, 'generalization_score': eta}

class CustomLLM_ACQ:
    def __init__(self, task_context, n_candidates, n_templates, lower_is_better, 
                 rate_limiter=None, chat_engine=None):
        self.task_context = task_context
        self.n_candidates = n_candidates
        self.n_templates = n_templates
        self.lower_is_better = lower_is_better
        self.chat_engine = chat_engine
        self.feature_cols = task_context['feature_cols']
    
    def get_candidate_points(self, observed_configs, observed_fvals, alpha=0.1):
        """
        Get candidate points - Use Gaussian process model to predict performance of unobserved formulations, select top-performing points for LLM batch evaluation
        
        Args:
            observed_configs: Observed configurations
            observed_fvals: Observed function values
            alpha: Exploration parameter
            
        Returns:
            candidate_points: Candidate points
            cost: Query cost
            time_taken: Query time
        """
        import time
        import random
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
        from sklearn.preprocessing import StandardScaler
        
        start_time = time.time()
        
        try:
            # Read all formulations from dataset
            dataset_path = os.path.join(project_root, 'custom_perovskite_dataset/defectsAndDoping.xlsx')
            df = pd.read_excel(dataset_path)
            
            # Extract feature columns and target column
            target_col = 'eta'
            
            # Collect observed formulation data for training Gaussian process model
            X_train = []
            y_train = []
            
            for i, (_, obs_config) in enumerate(observed_configs.iterrows()):
                # Extract feature values
                features = [obs_config[col] for col in self.feature_cols]
                X_train.append(features)
                # Extract target value
                y_train.append(observed_fvals.iloc[i]['score'])
            
            X_train = np.array(X_train)
            y_train = np.array(y_train)
            
            print(f"Training Gaussian process model with {len(X_train)} observed points")
            
            # Standardize features
            scaler_X = StandardScaler()
            X_train_scaled = scaler_X.fit_transform(X_train)
            
            # Train Gaussian process model
            kernel = C(1.0, (1e-3, 1e3)) * RBF([1.0] * len(self.feature_cols), (1e-2, 1e2))
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=1e-6, normalize_y=True)
            gp.fit(X_train_scaled, y_train)
            
            print("Gaussian process model training completed")
            
            # Collect unobserved formulations
            unobserved_formulas = []
            
            for i, row in df.iterrows():
                # Extract formulation features
                formula = row[self.feature_cols].values
                
                # Check if already observed
                is_observed = False
                for _, obs in observed_configs.iterrows():
                    # Convert observed configuration to array for comparison
                    obs_values = np.array([obs[col] for col in self.feature_cols])
                    if np.allclose(formula, obs_values, rtol=1e-5):
                        is_observed = True
                        break
                
                if not is_observed:
                    # Add unobserved formulation to list
                    formula_dict = {}
                    for j, col in enumerate(self.feature_cols):
                        formula_dict[col] = float(formula[j])
                    
                    # Add to unobserved formulation list
                    unobserved_formulas.append((formula_dict, i, row[target_col]))
            
            print(f"Found {len(unobserved_formulas)} unobserved formulations")
            
            # Check if there are still unobserved formulations
            if len(unobserved_formulas) == 0:
                print("Warning: All formulations have been observed, will randomly select from observed formulations")
                # Randomly select from observed formulations
                indices = random.sample(range(len(observed_configs)), min(self.n_candidates, len(observed_configs)))
                candidate_points = pd.DataFrame()
                for idx in indices:
                    candidate_points = pd.concat([candidate_points, observed_configs.iloc[[idx]]], ignore_index=True)
                
                end_time = time.time()
                time_taken = end_time - start_time
                print(f"Time taken for random candidate selection: {time_taken:.2f} seconds")
                return candidate_points, 0, time_taken
            
            # Use Gaussian process model to predict performance of unobserved formulations
            gp_predictions = []
            
            for formula_dict, idx, actual_eta in unobserved_formulas:
                # Extract feature values
                features = np.array([[formula_dict[col] for col in self.feature_cols]])
                # Standardize features
                features_scaled = scaler_X.transform(features)
                # Predict performance
                pred_mean, pred_std = gp.predict(features_scaled, return_std=True)
                # Calculate upper confidence bound (UCB)
                ucb_score = pred_mean[0] + alpha * pred_std[0]
                
                gp_predictions.append((formula_dict, idx, actual_eta, ucb_score, pred_mean[0], pred_std[0]))
            
            # Sort by predicted performance in descending order
            gp_predictions.sort(key=lambda x: x[3], reverse=True)
            
            # Select top_k formulations with highest predicted performance for LLM evaluation
            top_k = min(20, len(gp_predictions))  # Select at least 20 points or all unobserved points
            top_formulas = gp_predictions[:top_k]
            
            print(f"Gaussian process model selected {top_k} high-potential formulations for LLM batch evaluation")
            print(f"Total dataset points: {len(df)}, Observed points: {len(observed_configs)}, Unobserved points: {len(unobserved_formulas)}, Selected candidate points: {top_k}")
            
            # Get observed formulation information for LLM
            observed_data = []
            for i, (_, obs_config) in enumerate(observed_configs.iterrows()):
                obs_values = {col: obs_config[col] for col in self.feature_cols}
                obs_eta = observed_fvals.iloc[i]['score']
                observed_data.append((obs_values, obs_eta))
            
            # Build batch evaluation prompt containing all high-potential formulations
            prompt = self._build_batch_evaluation_prompt(top_formulas, observed_data)
            
            # Call LLM for batch evaluation and selection
            try:
                response = self._call_llm_for_batch_evaluation(prompt)
                selected_indices = self._parse_batch_llm_response(response, len(top_formulas))
                
                # Get formulations corresponding to LLM-selected indices
                selected_formulas = [top_formulas[i] for i in selected_indices[:self.n_candidates]]
                
                # Create candidate points DataFrame
                candidate_points = pd.DataFrame()
                for formula_dict, idx, actual_eta, ucb_score, pred_mean, pred_std in selected_formulas:
                    candidate_points = pd.concat([candidate_points, pd.DataFrame([formula_dict])], ignore_index=True)
                    print(f"Adding formulation selected by LLM batch evaluation, GP prediction: {pred_mean:.4f}±{pred_std:.4f}, UCB: {ucb_score:.4f}, actual eta: {actual_eta:.4f}")
            except Exception as e:
                print(f"Error during LLM batch evaluation: {e}")
                # If LLM evaluation fails, use Gaussian process model predictions directly
                # Sort by UCB score in descending order
                top_formulas.sort(key=lambda x: x[3], reverse=True)
                
                # Select n_candidates formulations with highest UCB scores
                candidate_points = pd.DataFrame()
                for formula_dict, idx, actual_eta, ucb_score, pred_mean, pred_std in top_formulas[:self.n_candidates]:
                    candidate_points = pd.concat([candidate_points, pd.DataFrame([formula_dict])], ignore_index=True)
                    print(f"Adding high UCB formulation (fallback after batch evaluation failure), UCB: {ucb_score:.4f}, prediction: {pred_mean:.4f}, actual eta: {actual_eta:.4f}")
        
        except Exception as e:
            print(f"Error getting candidate points: {e}")
            # If entire process fails, return randomly selected points
            if len(observed_configs) > 0:
                # Randomly select from observed formulations
                print("Randomly selecting candidate points from observed formulations")
                indices = random.sample(range(len(observed_configs)), min(self.n_candidates, len(observed_configs)))
                candidate_points = pd.DataFrame()
                for idx in indices:
                    candidate_points = pd.concat([candidate_points, observed_configs.iloc[[idx]]], ignore_index=True)
            else:
                # Randomly select from dataset
                print("Randomly selecting candidate points from dataset")
                dataset_path = os.path.join(project_root, 'custom_perovskite_dataset/defectsAndDoping.xlsx')
                df = pd.read_excel(dataset_path)
                indices = random.sample(range(len(df)), min(self.n_candidates, len(df)))
                candidate_points = pd.DataFrame()
                for idx in indices:
                    config = {}
                    for col in self.feature_cols:
                        config[col] = float(df.iloc[idx][col])
                    candidate_points = pd.concat([candidate_points, pd.DataFrame([config])], ignore_index=True)
        
        end_time = time.time()
        time_taken = end_time - start_time
        
        print(f"Time taken for batch evaluation and candidate selection: {time_taken:.2f} seconds")
        return candidate_points, 0, time_taken
    
    def _build_batch_evaluation_prompt(self, top_formulas, observed_data):
        """
        Build prompt for batch evaluation of multiple formulations
        
        Args:
            top_formulas: List of high-potential formulations selected by Gaussian process model, each element is (formula_dict, idx, actual_eta, ucb_score, pred_mean, pred_std)
            observed_data: Observed formulations and their eta values
            
        Returns:
            prompt: Prompt
        """
        # Build prompt
        prompt = """
        You are a professional materials scientist specializing in perovskite solar cells, with a focus on defects and doping optimization. I will provide you with multiple candidate formulations, some observed formulation data, and the prediction results from a Gaussian process model. Please select the formulation from these that is most likely to produce high power conversion efficiency (eta).

Known Information:

The efficiency (eta) of perovskite solar cells is closely related to the defect density and doping concentration of its materials.

Key parameters include:

Nt_PVK/ETL: Interface trap density between perovskite and electron transport layer

Nt_HTL/PVK: Interface trap density between hole transport layer and perovskite

Na_PVK: Acceptor doping concentration in perovskite layer

Nd_PVK: Donor doping concentration in perovskite layer

Na_HTL: Acceptor doping concentration in hole transport layer

Nd_HTL: Donor doping concentration in hole transport layer

Na_ETL: Acceptor doping concentration in electron transport layer

Nd_ETL: Donor doping concentration in electron transport layer

Ideal defect and doping profiles should promote charge separation and transport while minimizing recombination losses at interfaces and in bulk materials.

Observed formulations and their efficiencies:
"""
        
        # Add observed formulation data
        for i, (obs_values, obs_eta) in enumerate(observed_data):
            prompt += f"\n formulation{i+1}: "
            for col in self.feature_cols:
                prompt += f"{col}={obs_values[col]:.4f}, "
            prompt += f"eta={obs_eta:.4f}"
        
        # Add candidate formulations
        prompt += "\n\nCandidate formulation"
        
        for i, (formula_dict, idx, actual_eta, ucb_score, pred_mean, pred_std) in enumerate(top_formulas):
            prompt += f"\n\nCandidate formulation {i+1}:\n"
            for col in self.feature_cols:
                prompt += f"{col}={formula_dict[col]:.4f}, "
            
            # Add Gaussian process model prediction results
            # prompt += f"\nGaussian Process Model Prediction: mean={pred_mean:.4f}, standard deviation={pred_std:.4f}, UCB={ucb_score:.4f}"
        
        prompt += "\n\nBased on materials science principles, the observed data, and the Gaussian Process model predictions, please select the 5 formulations from the candidates above that are most likely to produce high power conversion efficiency. Considerations should include:\n"
        prompt += "1. Similarity of the band alignment characteristics to those of known high-efficiency formulations.\n"
        prompt += "2. The likely efficiency of charge separation and transport.\n"
        prompt += "3. The potential for recombination losses.\n"
        prompt += "4. Novelty or innovation compared to the observed formulations.\n"
        prompt += "5. An analysis of the reliability of the Gaussian Process model's predictions.\n\n"
        
        prompt += "Please respond in the following format: Analysis: [Your detailed analysis, explaining why you chose these formulations] Selected Formulations: [List of formulation numbers, e.g., 1, 3, 5, 7, 9]\n"
        
        return prompt
        
    def _build_evaluation_prompt(self, formula_dict, observed_data, ucb_score=None, pred_mean=None, pred_std=None):
        """
        Build prompt for evaluating a single formulation, including Gaussian process model prediction results
        
        Args:
            formula_dict: Formulation to be evaluated
            observed_data: Observed formulations and their eta values
            ucb_score: Upper confidence bound score predicted by Gaussian process model
            pred_mean: Mean predicted by Gaussian process model
            pred_std: Standard deviation predicted by Gaussian process model
            
        Returns:
            prompt: Prompt
        """
        # Build prompt
        prompt = """
        You are a professional materials scientist specializing in perovskite solar cells, with a focus on defects and doping optimization. I will provide you with a candidate formulation, some observed formulation data, and the prediction results from a Gaussian process model. Please evaluate the potential power conversion efficiency (eta) that this candidate formulation might produce.

Known Information:

The efficiency (eta) of a perovskite solar cell is closely related to the defect density and doping concentration of its materials.

Key parameters include:

Nt_PVK/ETL: Interface trap density between perovskite and electron transport layer

Nt_HTL/PVK: Interface trap density between hole transport layer and perovskite

Na_PVK: Acceptor doping concentration in perovskite layer

Nd_PVK: Donor doping concentration in perovskite layer

Na_HTL: Acceptor doping concentration in hole transport layer

Nd_HTL: Donor doping concentration in hole transport layer

Na_ETL: Acceptor doping concentration in electron transport layer

Nd_ETL: Donor doping concentration in electron transport layer

Ideal defect and doping profiles should promote charge separation and transport while minimizing recombination losses at interfaces and in bulk materials.

Observed formulations and their efficiencies:
"""
        
        # Add observed formulation data
        for i, (obs_values, obs_eta) in enumerate(observed_data):
            prompt += f"\n formulation{i+1}: "
            for col in self.feature_cols:
                prompt += f"{col}={obs_values[col]:.4f}, "
            prompt += f"eta={obs_eta:.4f}"
        
        # Add formulation to be evaluated
        prompt += "\n\nCandidate Formulation for Evaluation:\n"
        for col in self.feature_cols:
            prompt += f"{col}={formula_dict[col]:.4f}, "
        
        # Add Gaussian process model prediction results
        if pred_mean is not None and pred_std is not None and ucb_score is not None:
            prompt += f"\n\nGaussian Process Model Prediction Results:\n"
            prompt += f"Predicted Mean: {pred_mean:.4f}\n"
            prompt += f"Predicted Standard Deviation: {pred_std:.4f}\n"
            prompt += f"Upper Confidence Bound (UCB) Score: {ucb_score:.4f}\n"
        
        prompt += "\n\nPlease evaluate the potential of this candidate formulation based on materials science principles, the observed data, and the Gaussian Process model predictions. Considerations should include:\n"
        prompt += "1. Similarity of the band alignment characteristics to those of known high-efficiency formulations.\n"
        prompt += "2. The likely efficiency of charge separation and transport.\n"
        prompt += "3. The potential for recombination losses.\n"
        prompt += "4. Novelty or innovation compared to the observed formulations.\n"
        prompt += "5. An analysis of the reliability of the Gaussian Process model's predictions.\n\n"

        prompt += "First, provide a detailed analysis, and then give a score from 1-100, where a higher score indicates a higher expected efficiency.\n"
        prompt += "Please respond in the following format:\nAnalysis: [Your detailed analysis]\nScore: [An integer from 1-100]\n"
        
        return prompt
    
    def _call_llm_for_batch_evaluation(self, prompt):
        """
        Call the large language model for batch evaluation
        
        Args:
            prompt: The prompt for batch evaluation
            
        Returns:
            response: The response from the large language model
        """
        # If there is a chat_engine, use it to call the large language model
        if self.chat_engine:
            import time
            import openai
            from openai import OpenAI
            import requests.exceptions
            
            print("\n====== Starting to call large language model for batch evaluation ======")
            print(f"Prompt length: {len(prompt.split())} characters")
            print("First 300 characters of prompt: " + " ".join(prompt.split()[:300]) + "...")
            print(f"Using model: {self.chat_engine}")
            
            # Get API configuration from environment variables
            api_key = os.environ.get("OPENAI_API_KEY")
            api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
            
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable is not set")
            
            print(f"API base URL: {api_base}")
            print("API key has been set")
            
            client = OpenAI(api_key=api_key, base_url=api_base)
            
            # Add retry logic
            max_retries = 3
            retry_count = 0
            backoff_factor = 2  # Exponential backoff factor
            
            while retry_count < max_retries:
                try:
                    print(f"Calling large language model... (attempt {retry_count + 1}/{max_retries})")
                    response = client.chat.completions.create(
                        model=self.chat_engine,
                        messages=[
                            {"role": "system", "content": "You are a professional materials scientist specializing in perovskite solar cell band alignment optimization. Your task is to select formulations from the candidates that are most likely to produce high solar energy conversion efficiency."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0.2,  # Use lower temperature for more deterministic responses
                        timeout=60  # Set 60 second timeout
                    )
                    
                    response_content = response.choices[0].message.content
                    print("Large language model response successful!")
                    print(f"Response length: {len(response_content)} characters")
                    print("First 100 characters of response: " + response_content[:100] + "...")
                    print("====== Large language model batch evaluation completed ======\n")
                    return response_content
                    
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, openai.APITimeoutError) as e:
                    retry_count += 1
                    wait_time = backoff_factor ** retry_count
                    print(f"Large language model call timeout or connection error: {e}")
                    if retry_count < max_retries:
                        print(f"Waiting {wait_time} seconds before retrying...")
                        time.sleep(wait_time)
                    else:
                        print("Maximum retry count reached, using mock response instead")
                        break
                        
                except Exception as e:
                    print(f"Error calling large language model: {e}")
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = backoff_factor ** retry_count
                        print(f"Waiting {wait_time} seconds before retrying...")
                        time.sleep(wait_time)
                    else:
                        print("Maximum retry count reached, using mock response instead")
                        break
            
            # All retries failed, use mock response
            print("Using mock response instead")
            mock_response = "Analysis: Unable to connect to the large language model service.\nSelected Formulations: 1,2,3,4,5"
            print(f"Mock response: {mock_response}")
            print("====== Batch evaluation with large language model completed (simulated) ======\n")
            return mock_response
        else:
            # If no chat_engine is available, return a simulated response
            print("\n====== Starting simulated batch evaluation ======")
            print("Warning: No chat_engine configured, using random selection")
            import random
            # Randomly select 5 formulation numbers
            selected = random.sample(range(1, 21), 5)  # Assume there are 20 candidate formulations
            selected.sort()
            mock_response = f"Analysis: This is a simulated analysis because no chat_engine is configured.\nSelected Formulations: {','.join(map(str, selected))}"
            print(f"Mock response: {mock_response}")
            print("====== Simulated batch evaluation completed ======\n")
            return mock_response

    def _parse_batch_llm_response(self, response, num_formulas):
        """
        Parse LLM batch evaluation response and extract selected formulation numbers
        
        Args:
            response: LLM response
            num_formulas: Total number of candidate formulations
            
        Returns:
            selected_indices: List of selected formulation indices (0-indexed)
        """
        try:
            print("\n====== Starting to parse LLM batch evaluation response ======")
            print(f"Response content: {response}")
            
            # Try to extract selected formulation numbers from response
            selected_indices = []
            
            # First try using LLM to parse response
            if self.chat_engine:
                try:
                    import openai
                    from openai import OpenAI
                    
                    # Get API configuration from environment variables
                    api_key = os.environ.get("OPENAI_API_KEY")
                    api_base = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
                    
                    if not api_key:
                        raise ValueError("OPENAI_API_KEY environment variable is not set")
                    
                    client = OpenAI(api_key=api_key, base_url=api_base)
                    
                    # Build prompt for LLM to parse formulation numbers from response
                    parse_prompt = f"""Here is a response about the selection of perovskite solar cell recipes. Please extract the recommended or selected recipe numbers from it and return them as a comma-separated list of numbers (e.g., 1,2,3). Only return the numbers, with no other text. If no clear recipe numbers can be found, please return 'Unable to extract'. {response}"""
                    
                    parse_response = client.chat.completions.create(
                        model=self.chat_engine,
                        messages=[
                            {"role": "system", "content": "You are an assistant specialized in extracting numerical information from text. Your response should be concise and clear, containing only the extracted numbers, separated by commas."}, 
                            {"role": "user", "content": parse_prompt}
                        ],
                        temperature=0.1,  # Use lower temperature for more deterministic responses
                    )
                    
                    parse_result = parse_response.choices[0].message.content.strip()
                    print(f"LLM parsing result: {parse_result}")
                    
                    # If LLM successfully extracted formulation numbers
                    if parse_result and parse_result != 'Unable to extract':
                        # Handle possible formats: 1,2,3 or 1, 2, 3 or 1 2 3
                        if ',' in parse_result:
                            indices = [int(idx.strip()) - 1 for idx in parse_result.split(",") if idx.strip().isdigit()]
                        else:
                            indices = [int(idx.strip()) - 1 for idx in parse_result.split() if idx.strip().isdigit()]
                        
                        if indices:
                            selected_indices = indices
                            print(f"LLM successfully extracted formulation numbers: {selected_indices}")
                except Exception as e:
                    print(f"Error using large language model for parsing: {e}, falling back to rule-based parsing")
            
            # If large language model parsing fails or is not configured, use rule-based parsing
            if not selected_indices:
                print("Using rule-based method to extract formulation numbers")
                # Check multiple possible formats
                patterns = [
                    "Candidate formulation",
                    "Selected formulation:",
                    "Selected formulations:",
                    "Recommended formulation:",
                    "Recommended formulations:",
                    "Selected formulation:",
                    "Selected formulations:",
                    "Recommended formulation:",
                    "Recommended formulations:"
                ]
                
                # Try to match various possible formats
                for pattern in patterns:
                    if pattern in response:
                        # Extract the selected formulation number string
                        parts = response.split(pattern)
                        if len(parts) > 1:
                            selected_text = parts[1].strip().split("\n")[0]
                            # Try to parse different formats of formulation numbers
                            try:
                                # Handle comma-separated format: 1,2,3,4,5
                                if ',' in selected_text:
                                    indices = [int(idx.strip()) - 1 for idx in selected_text.split(",") if idx.strip().isdigit()]
                                    if indices:
                                        selected_indices = indices
                                        print(f"Extracted formulation numbers from comma-separated format: {selected_indices}")
                                        break
                                # Handle space-separated format: 1 2 3 4 5
                                elif ' ' in selected_text:
                                    indices = [int(idx.strip()) - 1 for idx in selected_text.split() if idx.strip().isdigit()]
                                    if indices:
                                        selected_indices = indices
                                        print(f"Extracted formulation numbers from space-separated format: {selected_indices}")
                                        break
                                # Handle single number case
                                elif selected_text.strip().isdigit():
                                    selected_indices = [int(selected_text.strip()) - 1]
                                    print(f"Extracted single formulation number: {selected_indices}")
                                    break
                            except Exception as e:
                                print(f"Error parsing formulation numbers: {e}, trying next pattern")
                
                # If all above methods fail, try to directly extract numbers from the text
                if not selected_indices:
                    import re
                    # Look for patterns like "formulation 1", "formulation: 1", "formula #1" etc.
                    formula_patterns = [
                        r'formulation\s*(\d+)',
                        r'formula\s*(\d+)',
                        r'candidate\s*(\d+)',
                        r'#\s*(\d+)',
                        r'selected\s*(\d+)',
                        r'recommended\s*(\d+)'
                    ]
                    
                    all_matches = []
                    for pattern in formula_patterns:
                        matches = re.findall(pattern, response)
                        all_matches.extend([int(m) - 1 for m in matches])
                    
                    if all_matches:
                        # Remove duplicates while preserving order
                        seen = set()
                        selected_indices = [idx for idx in all_matches if not (idx in seen or seen.add(idx))]
                        print(f"Extracted formulation numbers from text patterns: {selected_indices}")
            
            # Validate indices
            valid_indices = [idx for idx in selected_indices if 0 <= idx < num_formulas]
            
            if not valid_indices:
                print(f"Warning: Unable to extract valid formulation numbers from response, using default selection of first {min(5, num_formulas)} formulations")
                valid_indices = list(range(min(5, num_formulas)))
                print(f"Default selected formulation indices: {valid_indices}")
            
            print(f"Final selected formulation indices: {valid_indices}")
            print("====== Finished parsing LLM batch evaluation response ======\n")
            return valid_indices
        except Exception as e:
            print(f"Error parsing batch response: {e}")
            default_indices = list(range(min(5, num_formulas)))
            print(f"Default selected formulation indices after error: {default_indices}")
            print("====== Finished parsing LLM batch evaluation response ======\n")
            return default_indices  # Default to selecting the first 5 formulations
    
    def _parse_llm_response(self, response):
        """
        Parse the LLM response to extract the score
        
        Args:
            response: The response from the LLM
            
        Returns:
            score: The extracted score
        """
        try:
            # Try to extract score from response
            if "Score:" in response:
                score_text = response.split("Score:")[1].strip().split("\n")[0]
                score = float(score_text)
                return score
            elif "Score:" in response:  # Alternative score format
                score_text = response.split("Score:")[1].strip().split("\n")[0]
                score = float(score_text)
                return score
            else:
                # If no score can be found, return a default value
                print("Warning: Unable to extract score from response, using default value 50")
                return 50.0
        except Exception as e:
            print(f"Error parsing response: {e}")
            return 50.0  # Default medium score

class CustomPVKBO(PVKBO):
    def __init__(self, task_context, sm_mode, n_candidates, n_templates, n_gens, 
                 alpha, n_initial_samples, n_trials, init_f, bbox_eval_f, 
                 chat_engine, top_pct=None):
        self.task_context = task_context
        self.model_name = 'band_alignment'
        self.lower_is_better = task_context['lower_is_better']
        self.n_candidates = n_candidates
        self.n_template = n_templates
        self.n_gens = n_gens
        self.alpha = alpha
        self.n_initial_samples = n_initial_samples
        self.n_trials = n_trials
        self.llm_query_cost = []
        self.llm_query_time = []
        
        self.init_f = init_f
        self.bbox_eval_f = bbox_eval_f
        
        # Initialize surrogate model and acquisition function
        if sm_mode == 'generative':
            from pvk_bo.generative_sm import LLM_GEN_SM
            self.surrogate_model = LLM_GEN_SM(task_context, n_gens, False, top_pct,
                                             n_templates=n_templates, rate_limiter=None,
                                             chat_engine=chat_engine)
        else:
            from pvk_bo.discriminative_sm import LLM_DIS_SM
            self.surrogate_model = LLM_DIS_SM(task_context, n_gens, False,
                                             n_templates=n_templates, rate_limiter=None,
                                             chat_engine=chat_engine)
        
        # Use custom acquisition function
        self.acq_func = CustomLLM_ACQ(task_context, n_candidates, n_templates, False,
                                     chat_engine=chat_engine)
    
    def validate_and_normalize_config(self, config):
        """
        Validate and normalize configuration
        """
        normalized_config = {}
        for param, value in config.items():
            param_type = self.task_context['hyperparameter_constraints'][param][0]
            if param_type == 'int':
                normalized_config[param] = int(value)
            elif param_type == 'float':
                normalized_config[param] = float(value)
            else:
                normalized_config[param] = value
        return normalized_config
    
    def _evaluate_config(self, config):
        """
        Evaluate configuration
        """
        assert config.shape[0] == 1, 'Batch mode not yet supported'
        config_dict = config.to_dict('records')[0]
        
        # Validate and normalize configuration
        config_dict = self.validate_and_normalize_config(config_dict)
        
        # Evaluate configuration
        eval_config, eval_results = self.bbox_eval_f(config_dict)
        
        return pd.DataFrame([eval_config]), pd.DataFrame([eval_results])

if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Perovskite solar cell defects and doping optimization')
    parser.add_argument('--engine', type=str, default='gpt-4', help='LLM engine')
    parser.add_argument('--sm_mode', type=str, default='generative', help='Surrogate model mode: generative or discriminative')
    parser.add_argument('--n_trials', type=int, default=20, help='Number of optimization iterations')
    parser.add_argument('--n_initial', type=int, default=5, help='Number of initial samples')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--n_candidates', type=int, default=10, help='Number of candidate points')
    parser.add_argument('--output_dir', type=str, default='results', help='Result output directory')
    
    args = parser.parse_args()
    chat_engine = args.engine
    sm_mode = args.sm_mode
    n_trials = args.n_trials
    n_initial = args.n_initial
    seed = args.seed
    n_candidates = args.n_candidates
    
    # Ensure sm_mode is valid
    assert sm_mode in ['discriminative', 'generative']
    if sm_mode == 'generative':
        top_pct = 0.25
    else:
        top_pct = None
    
    # Load data
    dataset_path = os.path.join(project_root, 'custom_perovskite_dataset/defectsAndDoping.xlsx')
    data = load_defects_doping_data(dataset_path)
    feature_cols = data['feature_cols']
    
    # Define task context
    task_context = {
        'model': 'defects_doping',  # Add model name
        'task': 'regression',
        'metric': 'neg_mean_squared_error',
        'tot_feats': data['train_x'].shape[1],
        'cat_feats': 0,
        'num_feats': data['train_x'].shape[1],
        'n_classes': 1,
        'lower_is_better': False,  # We want to maximize eta
        'num_samples': data['train_x'].shape[0],
        'feature_cols': feature_cols,
        'hyperparameter_constraints': {},
        'df': data['df'],  # Add original DataFrame
        'target_col': data['target_col']  # Add target column name
    }
    
    # Set parameter constraints based on dataset
    for i, col in enumerate(feature_cols):
        min_val = min(np.min(data['train_x'][:, i]), np.min(data['test_x'][:, i]))
        max_val = max(np.max(data['train_x'][:, i]), np.max(data['test_x'][:, i]))
        task_context['hyperparameter_constraints'][col] = ['float', 'linear', [min_val, max_val]]
    
    # Setup logging
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_res_dir = f'{args.output_dir}/results_{sm_mode}/defects_doping'
    if not os.path.exists(save_res_dir):
        os.makedirs(save_res_dir)
    
    logging_fpath = f'{args.output_dir}/logs_{sm_mode}/defects_doping.log'
    if not os.path.exists(os.path.dirname(logging_fpath)):
        os.makedirs(os.path.dirname(logging_fpath))
    setup_logging(logging_fpath)
    
    # Initialize optimizer
    optimizer = DefectsDopingOptimizer(task_context, data, seed)
    
    # Instantiate PVKBO
    pvkbo = CustomPVKBO(
        task_context=task_context,
        sm_mode=sm_mode,
        n_candidates=n_candidates,
        n_templates=2,
        n_gens=5,
        alpha=0.1,
        n_initial_samples=n_initial,
        n_trials=n_trials,
        init_f=optimizer.generate_initialization,
        bbox_eval_f=optimizer.evaluate_point,
        chat_engine=chat_engine,
        top_pct=top_pct
    )
    
    # Set random seed
    pvkbo.seed = seed
    
    # Run optimization
    logger.info('='*100)
    logger.info(f'Running PVKBO ({sm_mode}) optimization for defects and doping parameters, seed: {seed}')
    logger.info(f'Task context: {task_context}')
    
    configs, fvals = pvkbo.optimize()
    
    # Save search history
    search_history = pd.concat([configs, fvals], axis=1)
    search_history.to_csv(f'{save_res_dir}/{seed}.csv', index=False)
    
    logger.info(search_history)
    logger.info(f'[PVKBO] Run completed, results saved to {save_res_dir}')
    
    # Save search information
    search_info = {
        'llm_query_cost_breakdown': pvkbo.llm_query_cost,
        'llm_query_time_breakdown': pvkbo.llm_query_time,
        'llm_query_cost': sum(pvkbo.llm_query_cost),
        'llm_query_time': sum(pvkbo.llm_query_time),
    }
    
    with open(f'{save_res_dir}/{seed}_search_info.json', 'w') as f:
        json.dump(search_info, f)
    
    # Find best configuration
    best_idx = fvals['score'].idxmax()
    best_config = configs.iloc[best_idx].to_dict()
    best_score = fvals.iloc[best_idx]['score']
    
    logger.info('='*100)
    logger.info(f'Best configuration: {best_config}')
    logger.info(f'Best eta value: {best_score:.4f}')
    
    # Print best results for user convenience
    print("\n" + "=" * 100)
    print("Optimization complete! Best configuration:")
    for key, value in best_config.items():
        print(f"{key}: {value:.6f}")
    print(f"Best eta value: {best_score:.6f}")
    print("=" * 100)
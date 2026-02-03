# Defects and Doping Optimization

## Task Description

The defects and doping optimization task aims to maximize the power conversion efficiency (eta) of perovskite solar cells by adjusting defect density and doping concentration parameters. This task uses the PVK-BO framework for Bayesian optimization.

## Optimization Parameters

This task optimizes the following 8 defects and doping parameters:

| Parameter | Description | Unit |
|------|------|------|
| `Nt_PVK` | Defect density in perovskite layer | cm⁻³ |
| `Nt_ETL` | Defect density in electron transport layer | cm⁻³ |
| `Nt_HTL` | Defect density in hole transport layer | cm⁻³ |
| `Nt_HTL/PVK` | Interface defect density at HTL/PVK interface | cm⁻² |
| `Nt_PVK/ETL` | Interface defect density at PVK/ETL interface | cm⁻² |
| `Na_PVK` | Acceptor doping concentration in perovskite layer | cm⁻³ |
| `Nd_PVK` | Donor doping concentration in perovskite layer | cm⁻³ |
| `Na_HTL` | Acceptor doping concentration in hole transport layer | cm⁻³ |

## Objective Function

**Maximize**: Cell power conversion efficiency `eta` (%)

## Dataset

Dataset file: `custom_perovskite_dataset/defectsAndDoping.xlsx`

This dataset contains cell efficiency data for different defect density and doping concentration configurations.

## How to Run

### Using Bash Script (Recommended)

Run from the project root directory:

```bash
./run_defects_doping.sh
```

### Custom Parameters

Override default parameters using environment variables:

```bash
# Use OpenChat model instead of GPT-4
ENGINE=openchat ./run_defects_doping.sh

# Use generative surrogate model with 50 iterations
SM_MODE=generative N_TRIALS=50 ./run_defects_doping.sh

# Set more initial samples
N_INITIAL=10 ./run_defects_doping.sh

# Set different random seed and output directory
SEED=999 OUTPUT_DIR=my_results/defects ./run_defects_doping.sh
```

### Direct Python Script Execution

```bash
python defects_doping_opt/optimize_defects_doping.py \
    --engine gpt-4 \
    --sm_mode discriminative \
    --n_trials 20 \
    --n_initial 5 \
    --seed 42 \
    --output_dir results/defects_doping
```

## Parameter Description

- `--engine`: Large language model engine (e.g., `gpt-4`, `gpt-3.5-turbo`, `openchat`)
- `--sm_mode`: Surrogate model mode
  - `discriminative`: Discriminative model (default)
  - `generative`: Generative model
- `--n_trials`: Number of optimization iterations (default: 20)
- `--n_initial`: Number of initial sampling points (default: 5)
- `--seed`: Random seed for result reproducibility (default: 42)
- `--output_dir`: Result output directory (default: results/defects_doping)

## Output Results

After optimization completes, results will be saved in the specified output directory, including:

- `optimization_history.pkl`: Complete optimization history data (pickle format)
- `optimization_history.csv`: Optimization history data (CSV format)
- `best_configuration.json`: Optimal parameter configuration
- `convergence_plot.png`: Convergence curve plot
- `optimization.log`: Detailed execution log

## Result Analysis

Example of optimal configuration:

```json
{
  "Nt_PVK": 1e15,
  "Nt_ETL": 5e14,
  "Nt_HTL": 3e14,
  "Nt_HTL/PVK": 1e11,
  "Nt_PVK/ETL": 8e10,
  "Na_PVK": 1e16,
  "Nd_PVK": 0,
  "Na_HTL": 1e18,
  "eta": 23.8
}
```

## Algorithm Workflow

1. **Initialization**: Select initial sample points from the dataset
2. **Iterative Optimization**:
   - Build surrogate model using LLM (discriminative or generative)
   - Select next evaluation point using LLM-driven acquisition function
   - Evaluate performance of new point
   - Update observation dataset
3. **Convergence**: Reach preset iteration count or other termination criteria

## Physical Significance

### Defect Density (Nt)
- **Bulk Defects** (Nt_PVK, Nt_ETL, Nt_HTL): Defect concentration within the material, affecting carrier recombination
- **Interface Defects** (Nt_HTL/PVK, Nt_PVK/ETL): Defect density at layer interfaces, affecting carrier transport

### Doping Concentration (Na, Nd)
- **Acceptor Doping** (Na): p-type doping, increases hole concentration
- **Donor Doping** (Nd): n-type doping, increases electron concentration

The optimization goal is to find the optimal balance of defect density and doping concentration to maximize cell efficiency.

## Important Notes

1. **API Key**: Ensure `OPENAI_API_KEY` is correctly set in the `.env` file
2. **Dataset Path**: Script automatically locates dataset file from project root directory
3. **Parameter Space**: Defect density and doping concentration typically span multiple orders of magnitude, using logarithmic scale
4. **Convergence Speed**: Due to the larger parameter space (8 dimensions), more iterations may be needed for convergence
5. **Physical Constraints**: Physical reasonability of parameters is considered during optimization

## Troubleshooting

### API Key Error
```
Error: OPENAI_API_KEY is not set!
```
**Solution**: Check if `.env` file exists and contains a valid API key

### Dataset Not Found
```
FileNotFoundError: custom_perovskite_dataset/defectsAndDoping.xlsx
```
**Solution**: Ensure script is run from project root directory, or check if dataset file exists

### Slow Optimization Convergence
```
Optimization progress is slow
```
**Solution**:
- Increase `N_TRIALS` parameter
- Try using generative surrogate model (`SM_MODE=generative`)
- Adjust initial sample count (`N_INITIAL`)

### LLM Timeout or Rate Limiting
```
Rate limit exceeded
```
**Solution**: Wait a moment and retry, or adjust `OPENAI_API_BASE` in `.env` to another endpoint

## Advanced Usage

### Multi-Objective Optimization

If you need to simultaneously consider efficiency and other metrics (such as stability, cost), you can modify the objective function:

```python
# Modify in optimize_defects_doping.py
def multi_objective_score(eta, stability, cost):
    return 0.6 * eta + 0.3 * stability - 0.1 * cost
```

### Constrained Optimization

Add physical constraint conditions:

```python
# Ensure doping concentration is within reasonable range
if Na_PVK < 1e14 or Na_PVK > 1e18:
    return -float('inf')  # Invalid configuration
```

## References

To cite this work, please refer to the citation information in the main README.

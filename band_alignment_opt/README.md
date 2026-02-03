# Band Alignment Optimization

## Task Description

The band alignment optimization task aims to maximize the power conversion efficiency (eta) of perovskite solar cells by adjusting band alignment parameters. This task uses the PVK-BO framework for Bayesian optimization.

## Optimization Parameters

This task optimizes the following 5 band alignment parameters:

| Parameter | Description | Unit |
|------|------|------|
| `CHI_PVK` | Electron affinity of perovskite layer | eV |
| `Eg_HTL` | Band gap of hole transport layer (HTL) | eV |
| `CHI_HTL` | Electron affinity of hole transport layer | eV |
| `Eg_ETL` | Band gap of electron transport layer (ETL) | eV |
| `CHI_ETL` | Electron affinity of electron transport layer | eV |

## Objective Function

**Maximize**: Cell power conversion efficiency `eta` (%)

## Dataset

Dataset file: `custom_perovskite_dataset/bandAlignment.xlsx`

This dataset contains cell efficiency data for different band alignment parameter configurations.

## How to Run

### Using Bash Script (Recommended)

Run from the project root directory:

```bash
./run_band_alignment.sh
```

### Custom Parameters

Override default parameters using environment variables:

```bash
# Use GPT-4 model with 50 iterations
ENGINE=gpt-4 N_TRIALS=50 ./run_band_alignment.sh

# Use generative surrogate model
SM_MODE=generative ./run_band_alignment.sh

# Set different initial sample count and random seed
N_INITIAL=10 SEED=123 ./run_band_alignment.sh

# Custom output directory
OUTPUT_DIR=my_results ./run_band_alignment.sh
```

### Direct Python Script Execution

```bash
python band_alignment_opt/optimize_band_alignment.py \
    --engine openchat \
    --sm_mode discriminative \
    --n_trials 20 \
    --n_initial 5 \
    --seed 42 \
    --output_dir results/band_alignment
```

## Parameter Description

- `--engine`: Large language model engine (e.g., `openchat`, `gpt-4`, `gpt-3.5-turbo`)
- `--sm_mode`: Surrogate model mode
  - `discriminative`: Discriminative model (default)
  - `generative`: Generative model
- `--n_trials`: Number of optimization iterations (default: 20)
- `--n_initial`: Number of initial sampling points (default: 5)
- `--seed`: Random seed for result reproducibility (default: 42)
- `--output_dir`: Result output directory (default: results/band_alignment)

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
  "CHI_PVK": 4.2,
  "Eg_HTL": 3.1,
  "CHI_HTL": 2.5,
  "Eg_ETL": 3.8,
  "CHI_ETL": 4.0,
  "eta": 22.5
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

## Important Notes

1. **API Key**: Ensure `OPENAI_API_KEY` is correctly set in the `.env` file
2. **Dataset Path**: Script automatically locates dataset file from project root directory
3. **Computational Resources**: Optimization process may take considerable time, depending on iteration count and LLM response speed
4. **Result Reproducibility**: Using the same random seed produces consistent results

## Troubleshooting

### API Key Error
```
Error: OPENAI_API_KEY is not set!
```
**Solution**: Check if `.env` file exists and contains a valid API key

### Dataset Not Found
```
FileNotFoundError: custom_perovskite_dataset/bandAlignment.xlsx
```
**Solution**: Ensure script is run from project root directory, or check if dataset file exists

### LLM Timeout or Rate Limiting
```
Rate limit exceeded
```
**Solution**: Wait a moment and retry, or adjust `OPENAI_API_BASE` in `.env` to another endpoint

## References

To cite this work, please refer to the citation information in the main README.

# A Hierarchical Bayesian Optimization Workflow driven by PVK-LLM

PVK-BO is a Large Language Model (LLM)-based Bayesian optimization framework designed for parameter optimization of perovskite solar cells.
Our project can be seen in https://sites.google.com/view/pvk-llm/main-page

## Project Structure

```
PVK-BO/
├── pvk_bo/                          # Core optimization framework
│   ├── pvk_bo.py                    # Main PVKBO class
│   ├── acquisition_function.py      # LLM-driven acquisition function
│   ├── generative_sm.py             # Generative surrogate model
│   ├── discriminative_sm.py         # Discriminative surrogate model
│   ├── generative_sm_utils.py       # Generative model utilities
│   ├── discriminative_sm_utils.py   # Discriminative model utilities
│   ├── rate_limiter.py              # API rate limiter
│   └── warping.py                   # Numerical transformation utilities
├── band_alignment_opt/              # Band alignment optimization task
│   ├── optimize_band_alignment.py   # Band alignment optimization script
│   └── README.md                    # Task documentation
├── defects_doping_opt/              # Defects and doping optimization task
│   ├── optimize_defects_doping.py   # Defects and doping optimization script
│   └── README.md                    # Task documentation
├── custom_perovskite_dataset/       # Perovskite datasets
│   ├── bandAlignment.xlsx           # Band alignment data
│   └── defectsAndDoping.xlsx        # Defects and doping data
├── run_band_alignment.sh            # Band alignment optimization entry point
├── run_defects_doping.sh            # Defects and doping optimization entry point
├── .env.example                     # Environment variable configuration template
├── .gitignore                       # Git ignore file
└── README.md                        # Project documentation
```

## Optimization Tasks

### 1. Band Alignment Optimization

Optimize band alignment parameters in perovskite solar cells to maximize cell efficiency (eta).

**Optimization Parameters (5 parameters):**
- `CHI_PVK`: Electron affinity of perovskite layer
- `Eg_HTL`: Band gap of hole transport layer
- `CHI_HTL`: Electron affinity of hole transport layer
- `Eg_ETL`: Band gap of electron transport layer
- `CHI_ETL`: Electron affinity of electron transport layer

**How to Run:**
```bash
./run_band_alignment.sh
```

### 2. Defects and Doping Optimization

Optimize defect density and doping concentration parameters in perovskite solar cells to maximize cell efficiency (eta).

**Optimization Parameters (8 parameters):**
- `Nt_PVK`: Defect density in perovskite layer
- `Nt_ETL`: Defect density in electron transport layer
- `Nt_HTL`: Defect density in hole transport layer
- `Nt_HTL/PVK`: Interface defect density at HTL/PVK interface
- `Nt_PVK/ETL`: Interface defect density at PVK/ETL interface
- `Na_PVK`: Acceptor doping concentration in perovskite layer
- `Nd_PVK`: Donor doping concentration in perovskite layer
- `Na_HTL`: Acceptor doping concentration in hole transport layer

**How to Run:**
```bash
./run_defects_doping.sh
```

## Quick Start

### 1. Environment Setup

**Install Dependencies:**
```bash
pip install numpy pandas scipy openai langchain openpyxl aiohttp
```

### 2. Configure API Key

Copy the environment variable template and enter your API key:

```bash
cp .env.example .env
# Edit the .env file and set OPENAI_API_KEY
```

**.env File Example:**
```bash
OPENAI_API_KEY=your_actual_api_key_here
OPENAI_API_BASE=http://localhost:8000/v1
```

**Important Note:** 
- The `.env` file contains sensitive information and is excluded by `.gitignore`, so it won't be committed to version control
- Please keep your API key secure

### 3. Run Optimization Tasks

**Band Alignment Optimization:**
```bash
./run_band_alignment.sh
```

**Defects and Doping Optimization:**
```bash
./run_defects_doping.sh
```

### 4. Custom Parameters

You can override default parameters using environment variables:

```bash
ENGINE=openchat N_INITIAL=10 SEED=123 ./run_defects_doping.sh
```

**Available Parameters:**
- `ENGINE`: LLM engine (default: openchat for band_alignment, gpt-4 for defects_doping)
- `SM_MODE`: Surrogate model mode, either `discriminative` or `generative` (default: discriminative)
- `N_TRIALS`: Number of optimization iterations (default: 20)
- `N_INITIAL`: Number of initial samples (default: 5)
- `SEED`: Random seed (default: 42)
- `OUTPUT_DIR`: Result output directory (default: results/<task_name>)

## PVK-BO Framework Features

### Surrogate Model

PVK-BO provides two surrogate model modes:

1. **Discriminative Model**: Uses LLM to perform pairwise comparisons of candidate points, predicting which point is better
2. **Generative Model**: Uses LLM to directly predict the distribution of target values

### Acquisition Function

Uses an LLM-driven acquisition function to select the most promising points from a set of candidates for evaluation.

### Warping

Supports numerical transformations such as logarithmic transformation of input space to improve optimization efficiency.

## Output Results

Optimization results will be saved in the specified output directory (default: `results/<task_name>/`), including:

- Optimization history data
- Optimal parameter configuration
- Performance curve charts
- Log files

## Acknowledgements

This project is inspired by and builds upon [LLAMBO](https://github.com/tennisonliu/LLAMBO). We acknowledge and thank the original authors for their excellent work, which provided valuable insights and code foundations for our perovskite solar cell optimization framework.

## License

Please refer to the project license file.

## Contact

For questions or suggestions, please contact us through Issues or Pull Requests.

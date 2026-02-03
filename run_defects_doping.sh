#!/bin/bash
# Defects and Doping Optimization Entry Point
# This script runs the defects and doping optimization task using PVK-BO

# Check if .env file exists and load environment variables
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(cat .env | grep -v '^#' | xargs)
else
    echo "Warning: .env file not found. Using default values."
    echo "Please create .env file from .env.example and set OPENAI_API_KEY."
fi

# Check if OPENAI_API_KEY is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "Error: OPENAI_API_KEY is not set!"
    echo "Please set it in .env file or export it as an environment variable."
    exit 1
fi

# Default parameters
ENGINE=${ENGINE:-"gpt-4"}
SM_MODE=${SM_MODE:-"discriminative"}
N_TRIALS=${N_TRIALS:-20}
N_INITIAL=${N_INITIAL:-5}
SEED=${SEED:-42}
OUTPUT_DIR=${OUTPUT_DIR:-"results/defects_doping"}

echo "=================================="
echo "Defects and Doping Optimization"
echo "=================================="
echo "Model Engine: $ENGINE"
echo "Surrogate Model Mode: $SM_MODE"
echo "Number of Trials: $N_TRIALS"
echo "Initial Samples: $N_INITIAL"
echo "Random Seed: $SEED"
echo "Output Directory: $OUTPUT_DIR"
echo "=================================="

# Run the optimization
python defects_doping_opt/optimize_defects_doping.py \
    --engine "$ENGINE" \
    --sm_mode "$SM_MODE" \
    --n_trials "$N_TRIALS" \
    --n_initial "$N_INITIAL" \
    --seed "$SEED" \
    --output_dir "$OUTPUT_DIR"

echo "Optimization completed! Results saved to $OUTPUT_DIR"

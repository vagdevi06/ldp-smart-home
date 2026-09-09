# Privacy-Preserving Data Sharing for Smart Home IoT
# Using Local Differential Privacy at the Edge

Masters Project | September 2026

## Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## Run
python experiments/run_all.py
python -m pytest tests/ -v

## Results at epsilon = 1.0
Randomized Response  -> Frequency Error : 0.0000
Piecewise Mechanism  -> Normalized MAE  : 40.88%
RAPPOR               -> F1-score        : 0.4349
All mechanisms       -> Latency         : under 0.02ms (target is 10ms)

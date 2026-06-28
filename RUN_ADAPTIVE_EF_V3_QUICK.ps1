$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
$env:NUMEXPR_NUM_THREADS="4"
python -u experiments/run_adaptive_ef_v3_quick.py *>&1 | Tee-Object -Append adaptive_ef_v3_quick_console.log

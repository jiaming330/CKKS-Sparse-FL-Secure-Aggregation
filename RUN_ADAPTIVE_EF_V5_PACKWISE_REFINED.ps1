$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
$env:NUMEXPR_NUM_THREADS="4"
python -u experiments/run_adaptive_ef_v5_packwise_refined.py *>&1 | Tee-Object -Append adaptive_ef_v5_packwise_refined_console.log

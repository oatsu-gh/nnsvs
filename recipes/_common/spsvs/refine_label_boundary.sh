# NOTE: the script is supposed to be used called from nnsvs recipes (end of stage 0).
# Please don't try to run the shell script directory.
#
# Label boundary refinement by the llsm HNR V/UV (nnsvs.label_refine): vowel <->
# unvoiced consonant and pau -> vowel boundaries of data/acoustic/label_phone_align
# move to the V/UV switch; data/duration and data/timelag get the same moves.
# Originals: <label dir>_orig. Report: $out_dir/refine_label_boundary.{json,txt}.
# The F0 margin / V/UV threshold are fitted once on the original labels and saved to
# $out_dir/llsm_fit.json, which stage 1 (llsm) reuses instead of nnsvs-fit-llsm-vuv.
#
# config.yaml: refine_label_boundary (true / false), refine_label_boundary_dry_run,
# refine_label_boundary_f0_scan_method (harvest / dio), refine_label_boundary_num_workers

if [ "${refine_label_boundary:-false}" = true ]; then
    if [ -f conf/prepare_features/acoustic/${acoustic_features}.yaml ]; then
        acoustic_config=conf/prepare_features/acoustic/${acoustic_features}.yaml
    else
        acoustic_config=$NNSVS_ROOT/nnsvs/bin/conf/prepare_features/acoustic/${acoustic_features}.yaml
    fi
    refine_args="--in-place"
    if [ "${refine_label_boundary_dry_run:-false}" = true ]; then
        refine_args="--dry-run"
    fi
    rm -f $out_dir/llsm_fit.json
    xrun python $NNSVS_ROOT/nnsvs/bin/refine_label_boundary.py \
        --wav-dir $out_dir/acoustic/wav --lab-dir $out_dir/acoustic/label_phone_align \
        --sync-dir $out_dir/duration/label_phone_align \
        --sync-dir $out_dir/timelag/label_phone_align \
        --acoustic-config $acoustic_config --sample-rate $sample_rate \
        --f0-scan-method ${refine_label_boundary_f0_scan_method:-harvest} \
        --num-workers ${refine_label_boundary_num_workers:-$(nproc)} \
        --fit-json $out_dir/llsm_fit.json --report $out_dir/refine_label_boundary.json \
        $refine_args
fi

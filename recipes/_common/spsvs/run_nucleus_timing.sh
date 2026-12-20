#!/bin/bash
# Prepare data for and train the nucleus timing model (replaces timelag + duration).
# Run from a recipe directory after stage 0 (data/acoustic/label_phone_{score,align}):
#   bash ../../_common/spsvs/run_nucleus_timing.sh [extra train.py overrides]
# Uses conf/train/nucleus_timing/{model,train,data}; train config: nucleus_timing_train
# in config.yaml (default myconfig_earlystop). Set CUDA_VISIBLE_DEVICES= for CPU.
# Default: Laplace regression with log consonant durations. The old MDN setup:
#   nucleus_timing_model: nucleus_timing_vp_mdn and nucleus_timing_linear_consonant: true
#   in config.yaml (train.feats_criterion is ignored by MDN models).
# With `nucleus_refine: true` in config.yaml, also trains the second-stage note
# context refiner ({expdir}/{model}/refine; default off).
set -euo pipefail

NNSVS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
. "$NNSVS_ROOT/utils/yaml_parser.sh"
eval "$(parse_yaml ./config.yaml "")"

model=${nucleus_timing_model:-nucleus_timing_vp_laplace}
expdir=exp/${spk}${tag:+_$tag}
dump_norm_dir=dump/$spk/norm

python "$NNSVS_ROOT/nnsvs/bin/prepare_nucleus_timing.py" \
    --question_path "$question_path" --dump_dir "dump/$spk" \
    --data_dir data/nucleus_timing \
    $([ "${nucleus_timing_linear_consonant:-false}" = true ] && echo --linear_consonant) \
    $([ -n "${score_features:-}" ] && [ "${score_features}" != null ] && echo --score_features "$score_features")

python "$NNSVS_ROOT/nnsvs/bin/train.py" --config-dir conf/train/nucleus_timing \
    model=$model train=${nucleus_timing_train:-myconfig_earlystop} data=myconfig \
    data.train_no_dev.in_dir=$dump_norm_dir/train_no_dev/in_nucleus_timing/ \
    data.train_no_dev.out_dir=$dump_norm_dir/train_no_dev/out_nucleus_timing/ \
    data.dev.in_dir=$dump_norm_dir/dev/in_nucleus_timing/ \
    data.dev.out_dir=$dump_norm_dir/dev/out_nucleus_timing/ \
    data.in_scaler_path=$dump_norm_dir/in_nucleus_timing_scaler.joblib \
    data.out_scaler_path=$dump_norm_dir/out_nucleus_timing_scaler.joblib \
    train.out_dir=$expdir/$model \
    train.log_dir=tensorboard/${spk}_$model "$@"

cp -v $dump_norm_dir/*_nucleus_timing_scaler.joblib \
    $dump_norm_dir/out_nucleus_timing_role_stats.json $expdir/$model/

if [ "${nucleus_refine:-false}" = true ]; then
    python "$NNSVS_ROOT/nnsvs/bin/train_nucleus_refine.py" \
        --question_path "$question_path" --exp_dir $expdir/$model \
        --checkpoint "${nucleus_refine_checkpoint:-best_loss.pth}"
fi

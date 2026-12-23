#!/bin/bash

set -u

# --- PATHS
ROOT="/home/egiancarli/lem-x"
RUN_MODEL_ROOT="${ROOT}/SoftwareDev/SparkLab/DevModel"
RCLONE_ROOT="inaf_gdrive:Docs/iros-jd-diffusion"

DOCS_PATH="${ROOT}/docs"
CHKPNT_PATH="${ROOT}/IROS_Diffusion/ModelChkPoints"
SCRIPT_PATH="${RUN_MODEL_ROOT}/train_unet.py"

# --- FILES
WNB_KEY="${DOCS_PATH}/wandb_api.json"
MASK_PATTERN="mask_050_1040x17_20260129_ELXDIM_250um.fits"

# --- VARS
PROJECT="Src-Joint-Diffusion"
TEST_ID="Unet_prod_test_1"

EPOCHS=500
LR_PATIENCE=25
TIMESTEPS=3000
LOG_CKPNT_EVERY=50
LOG_BESTMODEL_EVERY=100
CHECK_TRAIN_EVERY=50

BATCH=4
ACC_GRAD_EVERY=8


# --- PARSE FLAGS
usage() {
    cat <<EOF
    Usage: $0 [OPTIONS]

Options:
    --test_id NAME                Test identifier (default: ${TEST_ID})
    --epochs N                    Number of epochs (default: ${EPOCHS})
    --lr_patience N               LR scheduler patience (default: ${LR_PATIENCE})
    --timesteps N                 Diffusion timesteps (default: ${TIMESTEPS})
    --log_ckpnt_every N           Checkpoint logging interval (default: ${LOG_CKPNT_EVERY})
    --log_bestmodel_every N       Best model logging interval (default: ${LOG_BESTMODEL_EVERY})
    --check_train_every N         Training check interval (default: ${CHECK_TRAIN_EVERY})
    --batch N                     Batch size (default: ${BATCH})
    --acc_grad_every N            Grad accumulation steps (default: ${ACC_GRAD_EVERY})
    -h | --help                   Show this help message
EOF
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --test_id)                                  TEST_ID="${2:?Missing value for $1}"; shift 2 ;;
        --epochs)                                   EPOCHS="${2:?Missing value for $1}"; shift 2 ;;
        --lr_patience)                              LR_PATIENCE="${2:?Missing value for $1}"; shift 2 ;;
        --timesteps)                                TIMESTEPS="${2:?Missing value for $1}"; shift 2 ;;
        --log_ckpnt_every)                          LOG_CKPNT_EVERY="${2:?Missing value for $1}"; shift 2 ;;
        --log_bestmodel_every)                      LOG_BESTMODEL_EVERY="${2:?Missing value for $1}"; shift 2 ;;
        --check_train_every|--check_training_every) CHECK_TRAIN_EVERY="${2:?Missing value for $1}"; shift 2 ;;
        --batch|--batch_size)                       BATCH="${2:?Missing value for $1}"; shift 2 ;;
        --acc_grad_every|--accumulate_grad_every)   ACC_GRAD_EVERY="${2:?Missing value for $1}"; shift 2 ;;
        -h|--help)                                  usage; exit 0 ;;
        *)                                          echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

log_init_msg() {
    local msg="$1"
    echo "TESTING MODEL TRAINING AND PERFORMANCE"
    echo ""
    echo "Running IROS source joint-diffusion..."
    echo ""
    echo ""
    echo -e "${msg}"
    echo ""
    cat <<EOF
- EPOCHS=${EPOCHS}
- LR_PATIENCE=${LR_PATIENCE}
- TIMESTEPS=${TIMESTEPS}
- LOG_CKPNT_EVERY=${LOG_CKPNT_EVERY}
- LOG_BESTMODEL_EVERY=${LOG_BESTMODEL_EVERY}
- CHECK_TRAIN_EVERY=${CHECK_TRAIN_EVERY}
- BATCH=${BATCH}
- ACC_GRAD_EVERY=${ACC_GRAD_EVERY}
EOF
    echo ""
}
log_end_msg() {
    echo ""
    echo ""
    echo -e "\nFinished model training - TESTING MODEL TRAINING AND PERFORMANCE!"
    echo ""
}


# --- NO PINN TERM
RUN_ID="${TEST_ID}_noPINN"
RUN_OUT_DIR="${CHKPNT_PATH}/${PROJECT}/${RUN_ID}"
LOGFILE="${DOCS_PATH}/log_${RUN_ID}.txt"

{
    log_init_msg "\n# --- NO PINN TERM --- #\n"

    uv run "${SCRIPT_PATH}" \
        --project "${PROJECT}" \
        --runID "${RUN_ID}" \
        --wnbkeypath "${WNB_KEY}" \
        --epochs "${EPOCHS}" \
        --lr 0.001 \
        --lr_patience "${LR_PATIENCE}" \
        --batch_size "${BATCH}" \
        --valid_size 0.2 \
        --timesteps "${TIMESTEPS}" \
        --mask_pattern "${MASK_PATTERN}" \
        --wfm_crop_bulk_els_fine 0.0 \
        --wfm_crop_bulk_els_coarse 1.0 \
        --log_ckpnt_every "${LOG_CKPNT_EVERY}" \
        --log_bestmodel_every "${LOG_BESTMODEL_EVERY}" \
        --check_training_every "${CHECK_TRAIN_EVERY}" \
        --compile_model \
        --accumulate_grad_every "${ACC_GRAD_EVERY}"

    log_end_msg

} 2>&1 | tee "${LOGFILE}"

mv "${LOGFILE}" "${RUN_OUT_DIR}/"
mv "${RUN_MODEL_ROOT}/wandb/" "${RUN_OUT_DIR}/wandb/"
rclone copy "${RUN_OUT_DIR}/" "${RCLONE_ROOT}/${PROJECT}/${RUN_ID}/"


# --- WITH PINN TERM
RUN_ID="${TEST_ID}_wPINN"
RUN_OUT_DIR="${CHKPNT_PATH}/${PROJECT}/${RUN_ID}"
LOGFILE="${DOCS_PATH}/log_${RUN_ID}.txt"

{
    log_init_msg "\n# --- WITH PINN TERM --- #\n"

    uv run "${SCRIPT_PATH}" \
        --project "${PROJECT}" \
        --runID "${RUN_ID}" \
        --wnbkeypath "${WNB_KEY}" \
        --epochs "${EPOCHS}" \
        --lr 0.001 \
        --lr_patience "${LR_PATIENCE}" \
        --include_pinn_term \
        --batch_size "${BATCH}" \
        --valid_size 0.2 \
        --timesteps "${TIMESTEPS}" \
        --mask_pattern "${MASK_PATTERN}" \
        --wfm_crop_bulk_els_fine 0.0 \
        --wfm_crop_bulk_els_coarse 1.0 \
        --log_ckpnt_every "${LOG_CKPNT_EVERY}" \
        --log_bestmodel_every "${LOG_BESTMODEL_EVERY}" \
        --check_training_every "${CHECK_TRAIN_EVERY}" \
        --compile_model \
        --accumulate_grad_every "${ACC_GRAD_EVERY}"

    log_end_msg

} 2>&1 | tee "${LOGFILE}"

mv "${LOGFILE}" "${RUN_OUT_DIR}/"
mv "${RUN_MODEL_ROOT}/wandb/" "${RUN_OUT_DIR}/wandb/"
rclone copy "${RUN_OUT_DIR}/" "${RCLONE_ROOT}/${PROJECT}/${RUN_ID}/"


# end
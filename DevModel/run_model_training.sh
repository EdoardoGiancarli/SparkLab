#!/bin/bash

set -u

log_init_msg() {
    local msg="$1"
    echo "TESTING MODEL TRAINING AND PERFORMANCE"
    echo ""
    echo "Running IROS source joint-diffusion..."
    echo ""
    echo ""
    echo -e "${msg}"
}
log_end_msg() {
    echo ""
    echo ""
    echo -e "\nFinished model training - TESTING MODEL TRAINING AND PERFORMANCE!"
    echo ""
}

# --- PATHS
ROOT="/home/egiancarli/lem-x"
RCLONE_ROOT="inaf_gdrive:Docs/iros-jd-diffusion"

DOCS_PATH="${ROOT}/docs"
CHKPNT_PATH="${ROOT}/IROS_Diffusion/ModelChkPoints"
SCRIPT_PATH="${ROOT}/SoftwareDev/SparkLab/DevModel/train_unet.py"

# --- FILES
WNB_KEY="${DOCS_PATH}/wandb_api.json"
MASK_PATTERN="mask_050_1040x17_20260129_ELXDIM_250um.fits"

# --- VARS
PROJECT="Src-Joint-Diffusion"
TEST_ID="Unet_prod_test_1"

EPOCHS=5
LR_PATIENCE=2
TIMESTEPS=3000
LOG_CKPNT_EVERY=2
LOG_BESTMODEL_EVERY=2
CHECK_TRAIN_EVERY=2

BATCH=4
ACC_GRAD_EVERY=8


# --- NO PINN TERM
RUN_ID="${TEST_ID}_noPINN"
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

mv "${LOGFILE}" "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/"
mv "./wandb/" "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/wandb/"
rclone copy "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/" "${RCLONE_ROOT}/${PROJECT}/${RUN_ID}/"


# --- WITH PINN TERM
RUN_ID="${TEST_ID}_wPINN"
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

mv "${LOGFILE}" "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/"
mv "./wandb/" "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/wandb/"
rclone copy "${CHKPNT_PATH}/${PROJECT}/${RUN_ID}/" "${RCLONE_ROOT}/${PROJECT}/${RUN_ID}/"


# end
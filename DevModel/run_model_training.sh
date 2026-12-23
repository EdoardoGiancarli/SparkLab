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
SCRIPT_PATH="/home/egiancarli/lem-x/SoftwareDev/SparkLab/DevModel/train_unet.py"
DOCS_ROOT="/home/egiancarli/lem-x/docs"
RCLONE_ROOT="inaf_gdrive:Docs/iros-jd-diffusion"
# --- FILES
WNB_KEY="${DOCS_ROOT}/wandb_api.json"
MASK_PATTERN="mask_050_1040x17_20260129_ELXDIM_250um.fits"
# --- VARS
TEST_ID="Unet_prod_test_1"
EPOCHS=20
LR_PATIENCE=5
TIMESTEPS=3000
LOG_CKPNT_EVERY=10
LOG_BESTMODEL_EVERY=10
CHECK_TRAIN_EVERY=10


# --- NO PINN TERM --- #
RUN_ID="${TEST_ID}_noPINN"
LOGFILE="${DOCS_ROOT}/${RUN_ID}.txt"

{
    log_init_msg "\n# --- NO PINN TERM --- #\n"

    uv run "${SCRIPT_PATH}" \
        --project "Src-Joint-Diffusion" \
        --runID "${RUN_ID}" \
        --wnbkeypath "${WNB_KEY}" \
        --epochs "${EPOCHS}" \
        --lr 0.001 \
        --lr_patience "${LR_PATIENCE}" \
        --batch_size 16 \
        --valid_size 0.2 \
        --timesteps "${TIMESTEPS}" \
        --mask_pattern "${MASK_PATTERN}" \
        --wfm_crop_bulk_els_fine 0.0 \
        --wfm_crop_bulk_els_coarse 1.0 \
        --log_ckpnt_every "${LOG_CKPNT_EVERY}" \
        --log_bestmodel_every "${LOG_BESTMODEL_EVERY}" \
        --check_training_every "${CHECK_TRAIN_EVERY}" \
        --compile_model \
        --accumulate_grad_every 2

    log_end_msg

} 2>&1 | tee "${LOGFILE}"

rclone copy "$LOGFILE" "${RCLONE_ROOT}/${RUN_ID}/" && rm "$LOGFILE"
rclone copy "/home/egiancarli/lem-x/IROS_Diffusion/ModelCheckpoints/" "${RCLONE_ROOT}/${RUN_ID}/chkpnts/"
rclone copy "./wandb/" "${RCLONE_ROOT}/${RUN_ID}/wandb/"


# --- WITH PINN TERM --- #
RUN_ID="${TEST_ID}_wPINN"
LOGFILE="${DOCS_ROOT}/${RUN_ID}.txt"

{
    log_init_msg "\n# --- WITH PINN TERM --- #\n"

    uv run "${SCRIPT_PATH}" \
        --project "Src-Joint-Diffusion" \
        --runID "${RUN_ID}" \
        --wnbkeypath "${WNB_KEY}" \
        --epochs "${EPOCHS}" \
        --lr 0.001 \
        --lr_patience "${LR_PATIENCE}" \
        --include_pinn_term \
        --batch_size 16 \
        --valid_size 0.2 \
        --timesteps "${TIMESTEPS}" \
        --mask_pattern "${MASK_PATTERN}" \
        --wfm_crop_bulk_els_fine 0.0 \
        --wfm_crop_bulk_els_coarse 1.0 \
        --log_ckpnt_every "${LOG_CKPNT_EVERY}" \
        --log_bestmodel_every "${LOG_BESTMODEL_EVERY}" \
        --check_training_every "${CHECK_TRAIN_EVERY}" \
        --compile_model \
        --accumulate_grad_every 2

    log_end_msg

} 2>&1 | tee "${LOGFILE}"

rclone copy "$LOGFILE" "${RCLONE_ROOT}/${RUN_ID}/" && rm "$LOGFILE"
rclone copy "/home/egiancarli/lem-x/IROS_Diffusion/ModelCheckpoints/" "${RCLONE_ROOT}/${RUN_ID}/chkpnts/"
rclone copy "./wandb/" "${RCLONE_ROOT}/${RUN_ID}/wandb/"


# end
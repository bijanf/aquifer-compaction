#!/bin/bash
set -euo pipefail

BASE="${CMIP6_ROOT:-CMIP6}"
OUTDIR=/tmp/cmip6_anomalies_$$
mkdir -p "$OUTDIR"
LOG="$OUTDIR/compute.log"

declare -A INST_CMIP INST_SSP RUN_ID
INST_CMIP[ACCESS-CM2]=CSIRO-ARCCSS;       INST_SSP[ACCESS-CM2]=CSIRO-ARCCSS;       RUN_ID[ACCESS-CM2]=r1i1p1f1
INST_CMIP[ACCESS-ESM1-5]=CSIRO;           INST_SSP[ACCESS-ESM1-5]=CSIRO;           RUN_ID[ACCESS-ESM1-5]=r1i1p1f1
INST_CMIP[AWI-CM-1-1-MR]=AWI;             INST_SSP[AWI-CM-1-1-MR]=AWI;             RUN_ID[AWI-CM-1-1-MR]=r1i1p1f1
INST_CMIP[BCC-CSM2-MR]=BCC;               INST_SSP[BCC-CSM2-MR]=BCC;               RUN_ID[BCC-CSM2-MR]=r1i1p1f1
INST_CMIP[CAMS-CSM1-0]=CAMS;              INST_SSP[CAMS-CSM1-0]=CAMS;              RUN_ID[CAMS-CSM1-0]=r1i1p1f1
INST_CMIP[CanESM5]=CCCma;                 INST_SSP[CanESM5]=CCCma;                 RUN_ID[CanESM5]=r1i1p1f1
INST_CMIP[CanESM5-CanOE]=CCCma;           INST_SSP[CanESM5-CanOE]=CCCma;           RUN_ID[CanESM5-CanOE]=r1i1p2f1
INST_CMIP[CESM2-WACCM]=NCAR;             INST_SSP[CESM2-WACCM]=NCAR;             RUN_ID[CESM2-WACCM]=r1i1p1f1
INST_CMIP[CNRM-CM6-1]=CNRM-CERFACS;      INST_SSP[CNRM-CM6-1]=CNRM-CERFACS;      RUN_ID[CNRM-CM6-1]=r1i1p1f2
INST_CMIP[CNRM-ESM2-1]=CNRM-CERFACS;     INST_SSP[CNRM-ESM2-1]=CNRM-CERFACS;     RUN_ID[CNRM-ESM2-1]=r1i1p1f2
INST_CMIP[EC-Earth3]=EC-Earth-Consortium;  INST_SSP[EC-Earth3]=EC-Earth-Consortium;  RUN_ID[EC-Earth3]=r1i1p1f1
INST_CMIP[EC-Earth3-Veg]=EC-Earth-Consortium; INST_SSP[EC-Earth3-Veg]=EC-Earth-Consortium; RUN_ID[EC-Earth3-Veg]=r1i1p1f1
INST_CMIP[EC-Earth3-Veg-LR]=EC-Earth-Consortium; INST_SSP[EC-Earth3-Veg-LR]=EC-Earth-Consortium; RUN_ID[EC-Earth3-Veg-LR]=r1i1p1f1
INST_CMIP[FGOALS-f3-L]=CAS;              INST_SSP[FGOALS-f3-L]=CAS;              RUN_ID[FGOALS-f3-L]=r1i1p1f1
INST_CMIP[FGOALS-g3]=CAS;                INST_SSP[FGOALS-g3]=CAS;                RUN_ID[FGOALS-g3]=r1i1p1f1
INST_CMIP[GFDL-ESM4]=NOAA-GFDL;          INST_SSP[GFDL-ESM4]=NOAA-GFDL;          RUN_ID[GFDL-ESM4]=r1i1p1f1
INST_CMIP[INM-CM4-8]=INM;                INST_SSP[INM-CM4-8]=INM;                RUN_ID[INM-CM4-8]=r1i1p1f1
INST_CMIP[INM-CM5-0]=INM;                INST_SSP[INM-CM5-0]=INM;                RUN_ID[INM-CM5-0]=r1i1p1f1
INST_CMIP[IPSL-CM6A-LR]=IPSL;            INST_SSP[IPSL-CM6A-LR]=IPSL;            RUN_ID[IPSL-CM6A-LR]=r1i1p1f1
INST_CMIP[MCM-UA-1-0]=UA;                INST_SSP[MCM-UA-1-0]=UA;                RUN_ID[MCM-UA-1-0]=r1i1p1f2
INST_CMIP[MIROC6]=MIROC;                 INST_SSP[MIROC6]=MIROC;                 RUN_ID[MIROC6]=r1i1p1f1
INST_CMIP[MIROC-ES2L]=MIROC;             INST_SSP[MIROC-ES2L]=MIROC;             RUN_ID[MIROC-ES2L]=r1i1p1f2
INST_CMIP[MPI-ESM1-2-HR]=MPI-M;          INST_SSP[MPI-ESM1-2-HR]=DKRZ;           RUN_ID[MPI-ESM1-2-HR]=r1i1p1f1
INST_CMIP[MPI-ESM1-2-LR]=MPI-M;          INST_SSP[MPI-ESM1-2-LR]=MPI-M;          RUN_ID[MPI-ESM1-2-LR]=r1i1p1f1
INST_CMIP[MRI-ESM2-0]=MRI;               INST_SSP[MRI-ESM2-0]=MRI;               RUN_ID[MRI-ESM2-0]=r1i1p1f1
INST_CMIP[NorESM2-LM]=NCC;               INST_SSP[NorESM2-LM]=NCC;               RUN_ID[NorESM2-LM]=r1i1p1f1
INST_CMIP[NorESM2-MM]=NCC;               INST_SSP[NorESM2-MM]=NCC;               RUN_ID[NorESM2-MM]=r1i1p1f1
INST_CMIP[UKESM1-0-LL]=MOHC;             INST_SSP[UKESM1-0-LL]=MOHC;             RUN_ID[UKESM1-0-LL]=r1i1p1f2

MODELS_ALL="ACCESS-CM2 ACCESS-ESM1-5 AWI-CM-1-1-MR BCC-CSM2-MR CAMS-CSM1-0 CanESM5 CanESM5-CanOE CESM2-WACCM CNRM-CM6-1 CNRM-ESM2-1 EC-Earth3 EC-Earth3-Veg EC-Earth3-Veg-LR FGOALS-f3-L FGOALS-g3 GFDL-ESM4 INM-CM4-8 INM-CM5-0 IPSL-CM6A-LR MCM-UA-1-0 MIROC6 MIROC-ES2L MPI-ESM1-2-HR MPI-ESM1-2-LR MRI-ESM2-0 NorESM2-LM NorESM2-MM UKESM1-0-LL"
MODELS_SSP119="CAMS-CSM1-0 CanESM5 CNRM-ESM2-1 EC-Earth3 EC-Earth3-Veg EC-Earth3-Veg-LR GFDL-ESM4 IPSL-CM6A-LR MIROC6 MIROC-ES2L MRI-ESM2-0 UKESM1-0-LL"

declare -A SSP_RUN_OVERRIDE
SSP_RUN_OVERRIDE[ACCESS-ESM1-5_ssp585]=r10i1p1f1
SSP_RUN_OVERRIDE[CanESM5_ssp585]=r10i1p1f1
SSP_RUN_OVERRIDE[EC-Earth3_ssp119]=r4i1p1f1
SSP_RUN_OVERRIDE[EC-Earth3_ssp585]=r101i1p1f1

find_nc_files() {
    local vardir="$1"
    find "$vardir" -name "*.nc" -type f 2>/dev/null | sort
}

make_merged_input() {
    local files="$1"
    local nfiles
    nfiles=$(echo "$files" | wc -l)
    if [ "$nfiles" -eq 1 ]; then
        echo "$files"
    else
        echo "$files" | tr '\n' ' '
    fi
}

compute_timmean() {
    local vardir="$1"
    local date_sel="$2"
    local outfile="$3"

    local files
    files=$(find_nc_files "$vardir")
    if [ -z "$files" ]; then
        echo "NO_FILES in $vardir" >> "$LOG"
        return 1
    fi

    local nfiles
    nfiles=$(echo "$files" | wc -l)

    if [ "$nfiles" -eq 1 ]; then
        cdo -s -timmean -seldate,"$date_sel" "$files" "$outfile" 2>>"$LOG"
    else
        local merged
        merged=$(echo "$files" | tr '\n' ' ')
        cdo -s -timmean -seldate,"$date_sel" -cat $merged "$outfile" 2>>"$LOG"
    fi
}

n_ok=0
n_fail=0
n_skip=0

for ssp in ssp119 ssp126 ssp245 ssp370 ssp585; do
    mkdir -p "$OUTDIR/$ssp"

    if [ "$ssp" = "ssp119" ]; then
        model_list="$MODELS_SSP119"
    else
        model_list="$MODELS_ALL"
    fi

    for model in $model_list; do
        ic=${INST_CMIP[$model]}
        is=${INST_SSP[$model]}
        run=${RUN_ID[$model]}

        ssp_run_key="${model}_${ssp}"
        if [ -n "${SSP_RUN_OVERRIDE[$ssp_run_key]+x}" ]; then
            ssp_run=${SSP_RUN_OVERRIDE[$ssp_run_key]}
        else
            ssp_run=$run
        fi

        for var in tas pr; do
            hist_dir="$BASE/CMIP/$ic/$model/historical/$run/Amon/$var"
            ssp_dir="$BASE/ScenarioMIP/$is/$model/$ssp/$ssp_run/Amon/$var"

            if [ ! -d "$hist_dir" ]; then
                echo "SKIP $model $ssp $var: no hist dir $hist_dir" >> "$LOG"
                n_skip=$((n_skip + 1))
                continue
            fi
            if [ ! -d "$ssp_dir" ]; then
                echo "SKIP $model $ssp $var: no ssp dir $ssp_dir" >> "$LOG"
                n_skip=$((n_skip + 1))
                continue
            fi

            outfile="$OUTDIR/$ssp/${model}_${var}_anom.nc"
            hist_tmp="$OUTDIR/hist_${model}_${var}.nc"
            fut_tmp="$OUTDIR/fut_${model}_${ssp}_${var}.nc"

            if [ -f "$outfile" ]; then
                n_ok=$((n_ok + 1))
                continue
            fi

            if ! compute_timmean "$hist_dir" "1995-01-01,2014-12-31" "$hist_tmp"; then
                echo "FAIL hist timmean $model $var" >> "$LOG"
                n_fail=$((n_fail + 1))
                continue
            fi

            if ! compute_timmean "$ssp_dir" "2041-01-01,2060-12-31" "$fut_tmp"; then
                echo "FAIL ssp timmean $model $ssp $var" >> "$LOG"
                rm -f "$hist_tmp"
                n_fail=$((n_fail + 1))
                continue
            fi

            if cdo -s sub "$fut_tmp" "$hist_tmp" "$outfile" 2>>"$LOG"; then
                echo "OK $model $ssp $var" >> "$LOG"
                n_ok=$((n_ok + 1))
            else
                echo "FAIL sub $model $ssp $var" >> "$LOG"
                n_fail=$((n_fail + 1))
            fi

            rm -f "$hist_tmp" "$fut_tmp"
        done
    done
done

echo "DONE: ok=$n_ok fail=$n_fail skip=$n_skip outdir=$OUTDIR"
cat "$LOG" | grep -c "^OK " || echo "0 OK lines"
cat "$LOG" | grep -c "^FAIL " || echo "0 FAIL lines"
cat "$LOG" | grep -c "^SKIP " || echo "0 SKIP lines"
echo "OUTPUT_DIR=$OUTDIR"

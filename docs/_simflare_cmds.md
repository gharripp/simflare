simflare notes:


# ---- flare analysis run ----
JSON=/data/common/raffael.wendlinger/data/jellyfish/singular.json NO_SKIP=1 bash workflows/flare_analysis/sbatch/flare_analysis.sh

JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=origami NO_SKIP=1 bash workflows/flare_analysis/sbatch/flare_analysis.sh

# ---- FIREFLY ---- 
JSON=/data/common/raffael.wendlinger/data/jellyfish/singular.json \
STEPS="mmesh" NT=180 NP=200 \
  bash workflows/firefly_analysis/sbatch/firefly_analysis.sh
  
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=extended bash  \
STEPS="mmesh" NT=180 NP=200 \
  bash workflows/firefly_analysis/sbatch/firefly_analysis.sh
  
 
# ---- EMC3-LITE ----
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=extended bash workflows/emc3_lite/emc3_lite.sh
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=origami  bash workflows/emc3_lite/emc3_lite.sh
	
JSON=/data/common/raffael.wendlinger/data/jellyfish/singular.json    	bash workflows/emc3_lite/emc3_lite.sh
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json 	bash workflows/emc3_lite/emc3_lite.sh

 
# ---- EMC3-EIRENE ----
sbatch workflows/emc3_eirene/sbatch/emc3_setup.sbatch \
	--json /data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json \
	--vessel /data/common/raffael.wendlinger/data/boundries/extended_vessel.kisslinger
	
# ---- HINT (free-boundary equilibrium) ----
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json bash workflows/hint/hint.sh
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=origami  bash workflows/hint/hint.sh
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json VESSEL=extended KPROCS=8 TIME=08:00:00 bash workflows/hint/hint.sh


# ---- STANDARD ANALYSIS (unified dashboard: ballooning + flare + firefly) ----
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json bash workflows/standard_analysis/sbatch/standard_analysis.sh
# rebuild just the montage from existing outputs (no SLURM):
DASH_ONLY=1 JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json bash workflows/standard_analysis/sbatch/standard_analysis.sh


# ---- BALLOONING (ideal ballooning stability scan) ----
JSON=/data/common/raffael.wendlinger/data/pf_star_flake/pf_star_flake.json SMOKE=1 bash workflows/ballooning/sbatch/ballooning.sh
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json BETA_PERCENT=0.5 bash workflows/ballooning/sbatch/ballooning.sh


# ---- PyOculus ----
JSON=/data/common/raffael.wendlinger/data/jellyfish/singular.json VESSEL=json   bash workflows/manifolds/sbatch/manifolds.sh
JSON=/data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json VESSEL=json bash workflows/manifolds/sbatch/manifolds.sh

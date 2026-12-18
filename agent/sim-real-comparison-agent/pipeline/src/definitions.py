import os

import assets
import dagster as dg
import maintenance
import review
from compute import JobRunner

defs = dg.Definitions(
    assets=dg.load_assets_from_modules([assets]),
    asset_checks=dg.load_asset_checks_from_modules([assets]),
    jobs=[review.review_pair, maintenance.store_maintenance],
    schedules=[maintenance.daily_store_maintenance],
    # kuberay in the cluster (set in the Dagster Helm values); a local process elsewhere
    resources={
        "compute": JobRunner(backend=os.environ.get("COMPUTE_BACKEND", "subprocess")),
    },
)

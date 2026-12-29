"""Configuration and design-vector utilities for the joint native-EGO workflow."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import numpy as np
from hydesign.thesis_paths import output_directory, _output_path

NATIVE_SETTINGS = ("n_procs", "n_doe", "n_clusters", "npred", "n_seed",
                   "max_iter", "tol", "min_conv_iter")
ROOT = Path(__file__).resolve().parent.parent
CAPACITY_VARIABLES = ("Nwt", "solar_MW [MW AC]", "b_P [MW]", "b_E_h [h]")
VARIABLE_NAMES = (
    "clearance [m]", "sp [W/m2]", "p_rated [MW]", "Nwt",
    "wind_MW_per_km2 [MW/km2]", "solar_MW [MW AC]", "surface_tilt [deg]",
    "surface_azimuth [deg]", "DC_AC_ratio", "b_P [MW]", "b_E_h [h]",
)

def notebook_variables(plant):
    """Convert the common notebook table (status, value, bounds) to native inputs."""
    variables = {}
    for name, (status, value, bounds) in plant.items():
        if status == "design" and bounds is None:
            raise ValueError(f"{name} is fixed-only in the joint runner")
        var = dict(var_type=status, value=value)
        if bounds is not None:
            var.update(limits=bounds, types="int" if name == "Nwt" else "float")
        variables[name] = var
    return variables


def reference_summary(variables, pue, wcr, active_power_factor, firm_rate, flexible_share=0., factor=1.):
    """Label the configured point separately from any subsequent sizing incumbent."""
    from hydesign.metrics_simple_datacenter import dc_reference
    value = {k: v["value"] for k, v in variables.items()}
    capacity = value["it_capacity_mw [MW_IT]"]
    ref = dc_reference(capacity, pue, wcr, active_power_factor)
    return {
        "Nominal IT [MW IT-eq.]": capacity, "Nominal facility [MW]": ref["nominal_facility_capacity_mw"],
        "WCR": wcr, "Active power factor": active_power_factor, "PUE": pue,
        "Incoming work [MWh IT-eq./h]": ref["incoming_workload_per_hour"],
        "Computational headroom [MW IT-eq.]": ref["computational_headroom_mw"],
        "Reference facility demand [MW]": ref["reference_facility_demand_mw"],
        "Maximum facility power [MW]": ref["max_facility_power_mw"],
        "Firm arrivals only [MW facility]": (1-flexible_share)*ref["reference_facility_demand_mw"],
        "Firm rate [EUR/MWh IT-eq.]": firm_rate,
        **({"Flexible rate [EUR/MWh IT-eq.]": factor*firm_rate} if flexible_share else {}),
        "Wind [MW]": value["Nwt"]*value["p_rated [MW]"], "PV [MW AC]": value["solar_MW [MW AC]"],
        "Battery [MW]": value["b_P [MW]"], "Battery [MWh]": value["b_P [MW]"]*value["b_E_h [h]"],
    }


def read_configuration(path):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def prepare_configuration(config_path, overrides=None):
    """Resolve YAML plus explicit overrides, without selecting sizing flags for users."""
    config = read_configuration(config_path)
    config.update(deepcopy(overrides or {}))
    config["hpp_sizing_output_dir"] = str(output_directory(config.get("hpp_sizing_output_dir")))
    limit = config.get("hpp_sizing_time_limit_seconds")
    if limit is not None and (isinstance(limit, bool) or not math.isfinite(limit) or limit <= 0):
        raise ValueError("hpp_sizing_time_limit_seconds must be positive, or None to disable")
    variables = config["variables"]
    if set(variables) != set(VARIABLE_NAMES):
        raise ValueError("Variable names must match the fixed-load assembly")
    for name, var in variables.items():
        if var["var_type"] not in ("fixed", "design"):
            raise ValueError(f"Invalid var_type: {name}")
        if var["var_type"] == "design":
            if name not in CAPACITY_VARIABLES:
                raise ValueError(f"Only the four HPP capacity variables can be optimized: {name}")
            lo, hi = var["limits"]
            if not all(math.isfinite(x) for x in (lo, hi)) or not 0 <= lo < hi:
                raise ValueError(f"Invalid design bounds: {name}")
            if var["types"] != ("int" if name == "Nwt" else "float"):
                raise ValueError(f"Invalid native variable type: {name}")
            if name == "Nwt" and any(x != round(x) for x in (lo, hi)):
                raise ValueError("Turbine-count limits must be integers")
        else:
            value = var["value"]
            if not math.isfinite(value) or value < 0 or (name == "Nwt" and value != round(value)):
                raise ValueError(f"Invalid fixed value: {name}")
    for name in NATIVE_SETTINGS:
        value = config[name]
        minimum = 0 if name in ("max_iter", "n_seed") else 1
        if name == "tol":
            if not math.isfinite(value) or value <= 0:
                raise ValueError("tol must be positive and finite")
        elif isinstance(value, bool) or not math.isfinite(value) or int(value) != value or value < minimum:
            raise ValueError(f"Invalid native setting: {name}")
        else:
            config[name] = int(value)
    # Method switches and custom search controls have no role in this baseline.
    return {k: v for k, v in config.items()
            if k != "optimization_method" and not k.startswith("fa_")}


def physical_inputs(config_path, config, run_dir):
    """Forward ALL effective model assumptions, including notebook economic overrides."""
    import pandas as pd
    sites = pd.read_csv(ROOT / "hydesign/examples/examples_sites.csv", sep=";")
    site = sites.loc[sites["name"] == config["hpp_sizing_site"]].iloc[0]
    inputs = {k: v for k, v in config.items()
              if k not in NATIVE_SETTINGS and k != "variables" and not k.startswith("hpp_sizing_")}
    inputs.update({
        "sim_pars_fn": str(Path(config_path).resolve()),
        "input_ts_fn": str(Path(config.get("input_ts_fn") or
                               ROOT / "hydesign/examples" / site["input_ts_fn"]).resolve()),
        "latitude": float(config.get("latitude", site["latitude"])),
        "longitude": float(config.get("longitude", site["longitude"])),
        "altitude": float(config.get("altitude", site["altitude"])),
        "name": config["hpp_sizing_site"], "work_dir": str(run_dir) + os.sep,
    })
    inputs.pop("verbose", None)  # Native model_evaluation supplies verbose=False.
    return inputs


def write_json_atomic(path, value):
    """Publish one complete record; interrupted temporary files are never read."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False,
                  default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

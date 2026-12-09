"""Balanced saved-dispatch fixtures shared by current thesis regression tests."""
from contextlib import contextmanager
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
from hydesign.thesis_paths import results_path

@contextmanager
def scratch_directory():
    parent = (results_path('optimization/hpp_sizing_runs')).resolve()
    parent.mkdir(exist_ok=True)
    directory = (parent / ("test_hpp_sizing_base_" + uuid4().hex)).resolve()
    assert directory.parent == parent and directory.name.startswith("test_hpp_sizing_base_")
    directory.mkdir()
    try:
        yield str(directory)
    finally:
        shutil.rmtree(directory)


def physical_result(failed_hours=0):
    """A balanced full-year fixture with no battery and known failed-hour count."""
    load = np.full(8760, 16.0)
    supplied = load.copy()
    supplied[:failed_hours] = 15.0
    zero = np.zeros(8760)
    hourly = {
        "wind_mw": supplied, "pv_mw": zero, "renewable_available_mw": supplied,
        "facility_load_mw": load, "served_facility_mw": supplied,
        "unserved_facility_mw": load - supplied, "firm_demand_it_mw": load / 1.15,
        "served_firm_it_mw": supplied / 1.15, "unserved_firm_it_mw": (load - supplied) / 1.15,
        "charge_mw": zero, "discharge_mw": zero, "curtailment_mw": zero,
    }
    return SimpleNamespace(
        sim_pars={"facility_load_mw": 16, "reliability_target": .99, "pue": 1.15,
                  "battery_depth_of_discharge": .9, "battery_charge_efficiency": np.sqrt(.86),
                  "battery_initial_soc": .5, "epsilon_mw": .001},
        hourly=hourly, soc_mwh=np.zeros(8761), solver_status={"optimal": True},
        economics={"CAPEX_hpp": 1e8, "annualized_cost_hpp": 1e7},
    )

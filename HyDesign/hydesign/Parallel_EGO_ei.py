"""Optional updated-incumbent EI; native Parallel_EGO.py remains unchanged.

The run() method is copied from hydesign/Parallel_EGO.py:469-721 on ego-ei.
Source SHA256: 236de723c7086028d70837d9208af9e0ad9fd0267eddea07bc97ecba66295e30
Only the conditional reference refresh and one diagnostic print are added.
All surrogate/acquisition/refinement/evaluation helpers are imported unchanged.
Keep this small diff explicit when updating the native implementation.
"""
import time

import numpy as np
import pandas as pd
from numpy import newaxis as na
from sklearn.preprocessing import MinMaxScaler

from hydesign.Parallel_EGO import (
    EfficientGlobalOptimizationDriver as NativeDriver,
    ParallelEvaluator, get_design_vars, get_xlimits, get_xtypes,
    get_mixint_context, get_sampling, model_evaluation, get_sm,
    surrogate_evaluation, get_candiate_points, perturbe_around_point,
    extreme_around_point, cast_to_mixint, drop_duplicates,
    concat_to_existing, expand_x_for_model_eval,
)


class EfficientGlobalOptimizationDriver(NativeDriver):
    def __init__(self, ego_update_ei_incumbent=False, **kwargs):
        if not isinstance(ego_update_ei_incumbent, bool):
            raise ValueError("ego_update_ei_incumbent must be boolean")
        self.ego_update_ei_incumbent = ego_update_ei_incumbent
        super().__init__(**kwargs)

    def run(self):
        kwargs = self.kwargs
        recorder = {
            "time": [],
            "yopt": [],
        }
        # -----------------
        # INPUTS
        # -----------------

        ### paralel EGO parameters
        # n_procs = 31 # number of parallel process. Max number of processors - 1.
        # n_doe = n_procs*2
        # n_clusters = int(n_procs/2)
        # npred = 1e4
        # npred = 1e5
        # tol = 1e-6
        # min_conv_iter = 3

        start_total = time.time()

        variables = kwargs["variables"]
        design_vars, fixed_vars = get_design_vars(variables)
        xlimits = get_xlimits(variables, design_vars)
        xtypes = get_xtypes(variables, design_vars)

        # Scale design variables
        scaler = MinMaxScaler()
        scaler.fit(xlimits.T)

        # START Parallel-EGO optimization
        # -------------------------------------------------------

        # LHS intial doe
        mixint = get_mixint_context(kwargs["variables"], kwargs["n_seed"])
        sampling = get_sampling(mixint, seed=kwargs["n_seed"], criterion="maximin")
        xdoe = sampling(kwargs["n_doe"])
        xdoe = np.array(mixint.design_space.decode_values(xdoe))

        # store intial DOE
        self.xdoe = xdoe

        xdoe = scaler.transform(xdoe)
        # -----------------
        # HPP model
        # -----------------
        name = kwargs["name"]
        print("\n\n\n")
        print(f"Sizing a HPP plant at {name}:")
        print()
        list_minimize = ["LCOE [Euro/MWh]"]

        # Get index of output var to optimize
        # Get sign to always write the optimization as minimize
        opt_var = kwargs["opt_var"]
        opt_sign = -1
        if opt_var in list_minimize:
            opt_sign = 1

        kwargs["opt_sign"] = opt_sign
        kwargs["scaler"] = scaler
        kwargs["xtypes"] = xtypes
        kwargs["xlimits"] = xlimits

        hpp_m = kwargs["hpp_model"](**kwargs)
        # Update kwargs to use input file generated when extracting weather
        kwargs["input_ts_fn"] = hpp_m.input_ts_fn
        kwargs["altitude"] = hpp_m.altitude
        kwargs["price_fn"] = None

        print("\n\n")

        # Lists of all possible outputs, inputs to the hpp model
        # -------------------------------------------------------
        list_vars = hpp_m.list_vars
        list_out_vars = hpp_m.list_out_vars
        op_var_index = list_out_vars.index(opt_var)
        kwargs.update({"op_var_index": op_var_index})
        # Stablish types for design variables

        kwargs["list_vars"] = list_vars
        kwargs["design_vars"] = design_vars
        kwargs["fixed_vars"] = fixed_vars

        # Evaluate model at initial doe
        start = time.time()
        n_procs = kwargs["n_procs"]
        PE = ParallelEvaluator(n_procs=n_procs)
        ydoe = PE.run_ydoe(fun=model_evaluation, x=xdoe, **kwargs)

        lapse = np.round((time.time() - start) / 60, 2)
        print(f"Initial {xdoe.shape[0]} simulations took {lapse} minutes")

        # Initialize iterative optimization
        itr = 0
        error = 1e10
        conv_iter = 0
        xopt = xdoe[[np.argmin(ydoe)], :]
        yopt = ydoe[[np.argmin(ydoe)], :]
        kwargs["yopt"] = yopt
        yold = np.copy(yopt)
        # xold = None
        print(
            f"  Current solution {opt_sign}*{opt_var} = {float(np.squeeze(yopt)):.3E}".replace(
                "1*", ""
            )
        )
        print(f"  Current No. model evals: {xdoe.shape[0]}\n")
        recorder["time"].append(time.time())
        recorder["yopt"].append(float(np.squeeze(yopt)))
        sm_args = {"n_comp": min(len(design_vars), 4)}
        sm_args.update(
            {k: v for k, v in kwargs.items() if k in ["theta_bounds", "n_comp"]}
        )
        while itr < kwargs["max_iter"]:
            # Iteration
            start_iter = time.time()

            # Train surrogate model
            np.random.seed(kwargs["n_seed"])
            sm = get_sm(xdoe, ydoe, **sm_args)
            kwargs["sm"] = sm

            # Evaluate surrogate model in a large number of design points
            # in parallel
            start = time.time()
            if self.ego_update_ei_incumbent:
                kwargs["yopt"] = yopt.copy()
            print(
                f"Iteration {itr + 1} | EI reference (minimize): "
                f"{float(kwargs['yopt'][0, 0]):.12g} | "
                f"Incumbent: {float(yopt[0, 0]):.12g}",
                flush=True,
            )
            both = PE.run_both(surrogate_evaluation, itr, **kwargs)
            # with Pool(n_procs) as p:
            #     both = ( p.map(fun_par, (np.arange(n_procs)+itr*100) * 100 + itr) )
            xpred = np.vstack([both[ii][0] for ii in range(len(both))])
            ypred_LB = np.vstack([both[ii][1] for ii in range(len(both))])

            # Get candidate points from clustering all sm evalautions
            n_clusters = kwargs["n_clusters"]
            xnew = get_candiate_points(
                xpred, ypred_LB, n_clusters=n_clusters, quantile=1e-2  # n_clusters - 1,
            )  # 1/(kwargs['npred']/n_clusters) )
            # request candidate points based on global evaluation of current surrogate
            # returns best designs in n_cluster of points with outputs bellow a quantile
            lapse = np.round((time.time() - start) / 60, 2)
            print(f"Update sm and extract candidate points took {lapse} minutes")

            # -------------------
            # Refinement
            # -------------------
            # # optimize the sm starting on the cluster based candidates and the best design
            # xnew, _ = concat_to_existing(xnew, _, xopt, _)
            # xopt_iter = PE.run_xopt_iter(surrogate_optimization, xnew, **kwargs)

            # 2C)
            if np.abs(error) < kwargs["tol"]:
                # add refinement around the opt
                np.random.seed(
                    kwargs["n_seed"] * 100 + itr
                )  # to have a different refinement per iteration
                step = np.random.uniform(low=0.05, high=0.25)
                xopt_iter = perturbe_around_point(xopt, step=step)
            else:
                # add extremes on each opt_var (one at a time) around the opt
                xopt_iter = extreme_around_point(xopt)

            xopt_iter = scaler.inverse_transform(xopt_iter)
            xopt_iter = cast_to_mixint(xopt_iter, kwargs["variables"])
            xopt_iter = scaler.transform(xopt_iter)
            xopt_iter, _ = drop_duplicates(xopt_iter, np.zeros_like(xopt_iter))
            xopt_iter, _ = concat_to_existing(
                xnew, np.zeros_like(xnew), xopt_iter, np.zeros_like(xopt_iter)
            )

            # run model at all candidate points
            start = time.time()
            yopt_iter = PE.run_ydoe(fun=model_evaluation, x=xopt_iter, **kwargs)

            lapse = np.round((time.time() - start) / 60, 2)
            print(
                f"Check-optimal candidates: new {xopt_iter.shape[0]} simulations took {lapse} minutes"
            )

            # update the db of model evaluations, xdoe and ydoe
            xdoe_upd, ydoe_upd = concat_to_existing(xdoe, ydoe, xopt_iter, yopt_iter)
            xdoe_upd, ydoe_upd = drop_duplicates(xdoe_upd, ydoe_upd)

            # Drop yopt if it is not better than best design seen
            xopt = xdoe_upd[[np.argmin(ydoe_upd)], :]
            yopt = ydoe_upd[[np.argmin(ydoe_upd)], :]

            recorder["time"].append(time.time())
            recorder["yopt"].append(float(np.squeeze(yopt)))

            # if itr > 0:
            error = opt_sign * float(1 - (np.squeeze(yold) / np.squeeze(yopt)))

            xdoe = np.copy(xdoe_upd)
            ydoe = np.copy(ydoe_upd)
            # xold = np.copy(xopt)
            yold = np.copy(yopt)
            itr = itr + 1
            lapse = np.round((time.time() - start_iter) / 60, 2)

            print(
                f"  Current solution {opt_sign}*{opt_var} = {float(np.squeeze(yopt)):.3E}".replace(
                    "1*", ""
                )
            )
            print(f"  Current No. model evals: {xdoe.shape[0]}")
            print(f"  rel_yopt_change = {error:.2E}")
            print(f"Iteration {itr} took {lapse} minutes\n")

            if np.abs(error) < kwargs["tol"]:
                conv_iter += 1
                if conv_iter >= kwargs["min_conv_iter"]:
                    print("Surrogate based optimization is converged.")
                    break
            else:
                conv_iter = 0

        xopt = scaler.inverse_transform(xopt)
        xopt = expand_x_for_model_eval(xopt, kwargs)

        # Re-Evaluate the last design to get all outputs
        outs = hpp_m.evaluate(*xopt[0, :])
        yopt = np.array(opt_sign * outs[[op_var_index]])[:, na]
        hpp_m.print_design(xopt[0, :], outs)

        recorder["time"].append(time.time())
        recorder["yopt"].append(float(np.squeeze(yopt)))

        n_model_evals = xdoe.shape[0]

        lapse = np.round((time.time() - start_total) / 60, 2)
        print(
            f"Optimization with {itr} iterations and {n_model_evals} model evaluations took {lapse} minutes\n"
        )

        # Store results
        # -----------------
        design_df = pd.DataFrame(columns=list_vars, index=[name])
        for var_ in ["name", "longitude", "latitude", "altitude"]:
            design_df[var_] = kwargs[var_]
        for iv, var in enumerate(list_vars):
            design_df[var] = xopt[0, iv]
        for iv, var in enumerate(list_out_vars):
            design_df[var] = outs[iv]

        design_df["design obj"] = opt_var
        design_df["opt time [min]"] = lapse
        design_df["n_model_evals"] = n_model_evals

        design_df.T.to_csv(kwargs["final_design_fn"])
        self.result = design_df
        # store final model, to check or extract additional variables
        self.hpp_m = hpp_m
        self.recorder = recorder


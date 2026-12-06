"""Aggregate the archived evaluation and the matched disturbance sweep by clip and case."""

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RIG = HERE.parent.parent
PROFILES = ("training_range", "nominal_hover", "lower_dynamics")
METRICS = ("endpoint", "wrong_grip", "all_planned_holds", "target_lift", "setdown", "regrasp",
           "five_faces", "physical_handoff", "final_held", "clean_physical_handoff")


def subsets(rows):
    return {
        "all": rows,
        "original_bank": [r for r in rows if r["clip_id"] < 10000],
        "wide_additions": [r for r in rows if r["clip_id"] >= 10000],
        "within_20mm": [r for r in rows if r["nominal_radius_mm"] <= 20],
        "20_to_40mm": [r for r in rows if 20 < r["nominal_radius_mm"] <= 40],
        "over_40mm": [r for r in rows if r["nominal_radius_mm"] > 40],
        "within_20mm_wide_additions": [r for r in rows if r["clip_id"] >= 10000 and r["nominal_radius_mm"] <= 20],
        "blocked": [r for r in rows if r["blocked"]],
        "unblocked": [r for r in rows if not r["blocked"]],
    }


def totals(rows, metrics):
    clips, indices = np.unique([r["clip_id"] for r in rows], return_inverse=True)
    n_by_clip = np.bincount(indices)
    picks = np.random.default_rng(2026).integers(len(clips), size=(10000, len(clips)))
    intervals = {}
    for metric in ("endpoint", "clean_physical_handoff"):
        if metric in metrics:
            counts = np.bincount(indices, weights=[r[metric] for r in rows])
            rates = counts[picks].sum(axis=1) / n_by_clip[picks].sum(axis=1)
            intervals[metric] = (100 * np.quantile(rates, [0.025, 0.975])).round(2).tolist()
    return dict(cases=len(rows), clips=len(clips), **{m: sum(r[m] for r in rows) for m in metrics},
                clip_bootstrap_95pct=intervals)


def paired(first, second):
    pairs = list(zip(first, second, strict=True))
    for a, b in pairs:
        assert (a["case_id"], a["clip_id"]) == (b["case_id"], b["clip_id"])
    pairs = [(a, b) for a, b in pairs if a["layout_seed"] == b["layout_seed"]
             and a["brick_state_sha"] == b["brick_state_sha"]]
    clip_ids, ci = np.unique([a["clip_id"] for a, _ in pairs], return_inverse=True)
    clip_counts = np.bincount(ci)
    rng = np.random.default_rng(10621)
    picks = rng.integers(len(clip_ids), size=(10000, len(clip_ids)))
    results = {}
    for key in ("endpoint", "clean_physical_handoff"):
        diff = np.array([int(b[key]) - int(a[key]) for a, b in pairs])
        gains = np.bincount(ci, weights=diff, minlength=len(clip_ids))
        estimates = gains[picks].sum(axis=1) / clip_counts[picks].sum(axis=1)
        results[key] = dict(first=sum(a[key] for a, _ in pairs), second=sum(b[key] for _, b in pairs),
                            gained=int((diff > 0).sum()), lost=int((diff < 0).sum()), net_pp=round(100 * diff.mean(), 2),
                            clip_bootstrap_95pct_pp=(100 * np.quantile(estimates, [0.025, 0.975])).round(2).tolist())
    return dict(total=len(first), matched_initial_brick_poses=len(pairs), metrics=results)


def plot(agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    groups = ("within_20mm", "20_to_40mm", "over_40mm")
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.24, top=0.77, wspace=0.10)
    labels = ("Training range", "Smaller hover error", "Smaller hover, mass and friction ranges")
    for ax, metric, title in zip(axes, ("endpoint", "clean_physical_handoff"),
                                 ("Object tracking through the clip", "Five-face inspection and clean handoff"), strict=True):
        for i, (profile, label, color) in enumerate(zip(PROFILES, labels, ("#374d72", "#bb672b", "#007c73"), strict=True)):
            values = [agg[profile]["groups"][key] for key in groups]
            rate = np.array([100 * v[metric] / v["cases"] for v in values])
            low, high = np.array([v["clip_bootstrap_95pct"][metric] for v in values]).T
            ax.errorbar(x + 0.15 * (i - 1), rate, yerr=[rate - low, high - rate], color=color,
                        marker=("s", "^", "o")[i], ls="none", capsize=3.5, markersize=6, label=label)
        ax.set(xticks=x, xticklabels=["≤20 mm", "20–40 mm", ">40 mm"], ylim=(0, 100), xlim=(-0.43, 2.43))
        ax.set_title(title, fontsize=12, loc="left")
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Reference pickup distance from plate center", fontsize=10)
    axes[0].set_ylabel("Share of trials")
    fig.suptitle("SO-101 teacher at update 1000", x=0.075, ha="left", y=0.98, fontsize=17)
    fig.text(0.075, 0.875, "472 fresh starts per condition across 236 held-out clips. Bars show 95% intervals resampled by clip.",
             fontsize=10, color="#425163")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.015), ncol=3, frameon=False)
    fig.savefig(HERE / "performance_by_radius.png", dpi=170)
    plt.close(fig)


def main():
    radii = {}
    for name, offset in (("bank", 0), ("bank_wide", 10000)):
        for row in json.loads((RIG / name / "audit.json").read_text()):
            if row["certified"]:
                # Yellow plate centre in twocam_scene.LAYOUT, in robot base coordinates.
                xy = np.asarray(row["spawn_xy_m"]) - [0.1788, -0.028]
                radii[row["clip_id"] + offset] = float(np.linalg.norm(xy) * 1000)
    archived = json.loads((HERE.parent / "u1000/evaluation.json").read_text())
    rows = []
    for row in archived["trials"]:
        clip = int(row["clip_id"])
        rows.append(dict(case_id=row["case_id"], clip_id=clip, nominal_radius_mm=radii[clip],
                         blocked=row["initially_blocked"], endpoint=row["ppo_endpoint"],
                         wrong_grip=row["ppo_wrong_grip"],
                         endpoint_without_wrong_grip=row["ppo_endpoint"] and not row["ppo_wrong_grip"]))
    archive = {key: totals(group, ("endpoint", "wrong_grip", "endpoint_without_wrong_grip"))
               for key, group in subsets(rows).items()}
    agg, by_profile = {}, {}
    common = None
    for profile in PROFILES:
        source = json.loads(next(HERE.glob(f"{profile}_0_*.json")).read_text())
        identity = (source["checkpoint_sha256"], source["bank_sha256"], source["seed"])
        if common is not None:
            assert identity == common
        common = identity
        trials = source["trials"]
        assert len(trials) == len({r["case_id"] for r in trials}) == source["cases"]
        assert all(abs(r["nominal_radius_mm"] - radii[r["clip_id"]]) < 0.05 for r in trials)
        group_metrics = {key: totals(v, METRICS) for key, v in subsets(trials).items()}
        hover = np.array([r["hover_offset_m"] for r in trials]) * 1000
        agg[profile] = dict(groups=group_metrics, xy_error_median_mm=float(np.median(np.linalg.norm(hover[:, :2], axis=1))),
                            absolute_height_error_median_mm=float(np.median(abs(hover[:, 2]))))
        by_profile[profile] = trials
    a, b, c = (by_profile[k] for k in PROFILES)
    assert all(abs(x["mass"] - y["mass"]) < 1e-6 and np.allclose(x["friction_scale"], y["friction_scale"])
               for x, y in zip(a, b, strict=True))
    assert all(np.allclose(x["hover_offset_m"], y["hover_offset_m"], atol=1e-6)
               and abs(1 + (x["mass"] - 1) / 6 - y["mass"]) < 1e-6
               and np.allclose(0.95 + (np.array(x["friction_scale"]) - 0.6) * 0.1 / 0.65, y["friction_scale"], atol=1e-6)
               for x, y in zip(b, c, strict=True))
    comparisons = {f"{x}_to_{y}": paired(by_profile[x], by_profile[y])
                   for x, y in ((PROFILES[0], PROFILES[1]), (PROFILES[1], PROFILES[2]), (PROFILES[0], PROFILES[2]))}
    report = dict(teacher_run_id="2y2ksw89", archived_eval_run_id="5jsa5az6", archived=archive,
                  checkpoint_sha256=common[0], bank_sha256=common[1], new_seed=common[2],
                  profiles=agg, comparisons=comparisons)
    (HERE / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(agg)
    for name, value in agg.items():
        print(name, json.dumps(value["groups"]["all"]))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()

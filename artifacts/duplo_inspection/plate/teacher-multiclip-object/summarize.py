"""Summarize the completed PPO experiment and its locked, paired evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plate_contact_audit import bank_contact_report, policy_contact_report, training_contact_report

HERE = Path(__file__).resolve().parent
PLATE = HERE.parent


def read(path):
    return json.loads(path.read_text())


def moving_sum(values, width=20):
    return np.convolve(values, np.ones(width), mode="valid")


def draw_history(rows):
    steps = np.asarray([row["allocation/delivered_transitions"] for row in rows])
    touch = np.rint(steps * [row["contact/bystander_jaw_step_fraction"] for row in rows])
    touch_cutoff = np.rint(steps * [row["contact/bystander_jaw_and_target_cutoff_step_fraction"] for row in rows])
    cutoffs = np.asarray([row["sampling/failures_at_ends"] for row in rows])
    rewards = [row["mean_reward"] for row in rows]
    updates = [row["iteration"] for row in rows]
    smoothed_x = updates[19:]
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True, layout="constrained")
    axes[0].plot(updates, rewards, color="#a7bac1", linewidth=0.8, label="Each update")
    axes[0].plot(smoothed_x, moving_sum(rewards) / 20, color="#174c60", linewidth=2, label="20-update mean")
    axes[0].set(ylabel="Reward per decision", title="Target tracking during residual PPO")
    axes[1].plot(
        smoothed_x,
        100 * moving_sum(touch_cutoff) / moving_sum(touch),
        color="#a84b22",
        label="Jaw touching a bystander",
    )
    axes[1].plot(
        smoothed_x,
        100 * moving_sum(cutoffs - touch_cutoff) / moving_sum(steps - touch),
        color="#174c60",
        label="No jaw contact with a bystander",
    )
    axes[1].set(
        xlabel="Completed PPO updates",
        ylabel="Decisions crossing cutoff (%)",
        title="Target pose crossed the training tolerance · rolling 20 updates",
    )
    for ax in axes:
        for checkpoint in (40, 80):
            ax.axvline(checkpoint, color="#7d8588", linestyle=":", linewidth=0.8)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(HERE / "reward_and_collisions.png", dpi=160)
    plt.close(fig)


def main(publish):
    protocol = read(HERE / "protocol.json")
    rows = [json.loads(line) for line in (HERE / "training.jsonl").read_text().splitlines()]
    updates = protocol["training"]["updates"]
    expected = protocol["training"]["worlds"] * protocol["training"]["steps"]
    if [row["iteration"] for row in rows] != list(range(1, updates + 1)):
        raise ValueError("The study requires every planned update exactly once")
    if any(row["allocation/delivered_transitions"] != expected for row in rows):
        raise ValueError("The rollout did not deliver its declared transition budget")
    final_scores = read(HERE / "final_scores.json")
    chosen = final_scores["selected_update"]
    validation = {
        update: read(HERE / f"validation-{update}/plate_audit.json")["ppo_trajectories"]["summary"]
        for update in protocol["validation"]["checkpoints"]
    }

    def rank(update):
        score = validation[update]
        return (
            score["physical_inspections"],
            score["inspections_all_distractors_inside"],
            -score["wrong_brick_lifts"],
            score["cleared_and_inspected"],
            -update,
        )

    if chosen != max(validation, key=rank):
        raise ValueError("The frozen winner must match selection from the audited validation rollouts")
    (HERE / "validation_scores.json").write_text(json.dumps(validation, indent=2) + "\n")
    (HERE / "selected.json").write_text(json.dumps({"update": chosen, "validation": validation[chosen]}, indent=2) + "\n")
    references = PLATE / "clutter-references/augmented.npz"
    policy = policy_contact_report(HERE / "final/ppo_trajectories.npz", references)
    contacts = training_contact_report(HERE / "training.jsonl")
    bank = bank_contact_report(HERE / f"plate_checkpoint_{updates:06d}.pt")
    hold = {key: value for key, value in read(HERE / "final-hold/hold.json").items() if key != "cases"}
    restores = int(sum(row["sampling/accepted_bank_starts"] for row in rows))
    starts = int(sum(row["sampling/accepted_starts"] for row in rows))
    links = {
        "training": read(HERE / "plate_teacher_wandb.json")["url"],
        "heldout": read(HERE / "final/audit_wandb.json")["url"],
        "videos": read(HERE / "final/videos/videos_wandb.json")["url"],
        "reference_contacts": read(PLATE / "contact-audit/contact_audit_wandb.json")["url"],
        "4096_worlds": read(PLATE / "teacher-capacity-4096/plate_teacher_wandb.json")["url"],
        "hold": read(HERE / "final-hold/audit_wandb.json")["url"],
    }
    result = {
        "selected_update": chosen,
        "updates": updates,
        "ppo_training_s": rows[-1]["elapsed_s"],
        "minimum_clips_delivering_per_update": min(row["allocation/clips_delivering_transitions"] for row in rows),
        "rebalance_updates": sorted({row["allocation/last_rebalance"] for row in rows} - {0}),
        "restored_starts": restores,
        "accepted_starts": starts,
        "mean_reward_first20": float(np.mean([row["mean_reward"] for row in rows[:20]])),
        "mean_reward_last20": float(np.mean([row["mean_reward"] for row in rows[-20:]])),
        "contacts_in_training": contacts,
        "final_bank": bank,
        "heldout_ppo_contacts": policy,
        "validation": validation,
        "heldout_hold_repeat": hold,
        "heldout": final_scores["controllers"],
        "links": links,
    }
    draw_history(rows)
    (HERE / "study_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if publish:
        import wandb
        from plate_wandb import ENTITY, PROJECT

        api = wandb.Api(timeout=30)
        recorded = read(HERE / "plate_teacher_wandb.json")
        project = api._service_api.execute_graphql(
            "query($e:String!,$p:String!){project(entityName:$e,name:$p){access entityName}}",
            {"e": ENTITY, "p": PROJECT},
        )
        if project.get("project") != {"access": "PRIVATE", "entityName": ENTITY}:
            raise ValueError("The teacher project must be private under fsandco")
        run = api.run(f"{ENTITY}/{PROJECT}/{recorded['run_id']}")
        if run.state != "finished" or run.entity != ENTITY or recorded["status"] != "finished":
            raise ValueError("Only publish the completed study to its original private teacher run")
        metrics = {
            "study/selected_update": chosen,
            "study/heldout_cases": policy["cases"],
            "study/heldout_audit": links["heldout"],
            "study/heldout_videos": links["videos"],
            "study/contacts_audit": links["reference_contacts"],
            "study/4096_worlds": links["4096_worlds"],
            "study/heldout_hold_repeat": links["hold"],
            "heldout_hold/nominal_completions": hold["before"],
            "heldout_hold/settled_completions": hold["after"],
            "study/decisions_with_bystander_jaw_contact": contacts["with_bystander_jaw_contact"],
            "study/target_cutoff_percent_when_touching": contacts["percent_cutoff_given_contact"],
            "study/target_cutoff_percent_when_clear": contacts["percent_cutoff_given_no_contact"],
            "study/confirmed_bank_states_touching_neighbors": bank["states_with_jaw_bystander_load"],
            "study/accepted_bank_starts": restores,
            "study/accepted_starts": starts,
        }
        for mode, controller in result["heldout"].items():
            for name, count in controller["all"].items():
                metrics[f"heldout/{mode}/{name}"] = count
        run.summary.update(metrics)
    print(json.dumps({key: result[key] for key in ("updates", "selected_update", "ppo_training_s", "restored_starts")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wandb", action="store_true", help="Add study results to the private trainer summary")
    main(parser.parse_args().wandb)

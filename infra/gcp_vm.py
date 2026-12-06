import argparse
import shutil
import subprocess

from infra.budget import (
    DEFAULT_LEDGER_PATH,
    HARD_CAP_CAD,
    HOURLY_USD,
    USD_TO_CAD,
    check_launch_budget,
    estimate_cost_usd,
    load_ledger,
)

DEFAULT_PROJECT = "project-7c68856f-e234-47cc-b2a"
DEFAULT_REGION = "us-central1"
DEFAULT_ZONE = "us-central1-a"
DEFAULT_GPU_IMAGE_FAMILY = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580"


def build_create_vm_cmd(
    name: str,
    machine_type: str,
    max_minutes: int,
    max_cost_usd: float = 0.70,
    accelerator: str | None = None,
    boot_disk_gb: int = 100,
    project: str = DEFAULT_PROJECT,
    zone: str = DEFAULT_ZONE,
    image_family: str = DEFAULT_GPU_IMAGE_FAMILY,
    image_project: str = "deeplearning-platform-release",
    termination_action: str = "STOP",
    startup_script_file: str | None = None,
    prior_spend_cad: float = 0.0,
    hard_cap_cad: float = HARD_CAP_CAD,
) -> list[str]:
    """Build a cost-capped Spot `gcloud compute instances create` command."""
    est_usd = estimate_cost_usd(machine_type, max_minutes)
    if est_usd > max_cost_usd:
        raise ValueError(
            f"Estimated cost ${est_usd:.2f} USD exceeds max_cost_usd=${max_cost_usd:.2f}; lower --max-minutes"
        )
    check_launch_budget(
        machine_type,
        max_minutes,
        prior_spend_cad=prior_spend_cad,
        hard_cap_cad=hard_cap_cad,
    )
    if accelerator and machine_type.startswith("a2-"):
        raise ValueError("a2-* machine types bundle A100 GPUs and must not specify --accelerator")

    cmd = [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        f"--project={project}",
        f"--zone={zone}",
        f"--machine-type={machine_type}",
        "--provisioning-model=SPOT",
        f"--instance-termination-action={termination_action}",
        f"--max-run-duration={max_minutes}m",
        "--maintenance-policy=TERMINATE",
        f"--boot-disk-size={boot_disk_gb}GB",
        f"--image-family={image_family}",
        f"--image-project={image_project}",
        "--scopes=cloud-platform",
    ]
    if accelerator:
        cmd.append(f"--accelerator={accelerator}")
    if startup_script_file:
        cmd.append(f"--metadata-from-file=startup-script={startup_script_file}")
    return cmd


def build_bucket_cmd(bucket: str, project: str = DEFAULT_PROJECT, location: str = DEFAULT_REGION) -> list[str]:
    uri = bucket if bucket.startswith("gs://") else f"gs://{bucket}"
    return ["gcloud", "storage", "buckets", "create", uri, f"--project={project}", f"--location={location}"]


def build_grant_bucket_sa_cmd(bucket: str, service_account: str, project: str = DEFAULT_PROJECT) -> list[str]:
    uri = bucket if bucket.startswith("gs://") else f"gs://{bucket}"
    return [
        "gcloud",
        "storage",
        "buckets",
        "add-iam-policy-binding",
        uri,
        f"--project={project}",
        f"--member=serviceAccount:{service_account}",
        "--role=roles/storage.objectAdmin",
    ]


def build_stop_vm_cmd(name: str, project: str = DEFAULT_PROJECT, zone: str = DEFAULT_ZONE) -> list[str]:
    return ["gcloud", "compute", "instances", "stop", name, f"--project={project}", f"--zone={zone}"]


def build_delete_vm_cmd(name: str, project: str = DEFAULT_PROJECT, zone: str = DEFAULT_ZONE) -> list[str]:
    return ["gcloud", "compute", "instances", "delete", name, f"--project={project}", f"--zone={zone}", "--quiet"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cost-guarded GCP Spot VM command builder (dry-run by default).")
    parser.add_argument("action", choices=("create", "stop", "delete", "bucket"))
    parser.add_argument("--name", default="geoguessr-worker")
    parser.add_argument("--machine-type", default="e2-standard-8", choices=tuple(HOURLY_USD))
    parser.add_argument("--max-minutes", type=int, default=30)
    parser.add_argument("--max-cost-usd", type=float, default=0.70)
    parser.add_argument("--prior-spend-cad", type=float, default=None)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--accelerator", default=None)
    parser.add_argument("--boot-disk-gb", type=int, default=100)
    parser.add_argument("--image-family", default=DEFAULT_GPU_IMAGE_FAMILY)
    parser.add_argument("--image-project", default="deeplearning-platform-release")
    parser.add_argument("--termination-action", choices=("STOP", "DELETE"), default="STOP")
    parser.add_argument("--startup-script-file", default=None)
    parser.add_argument("--bucket", default=f"{DEFAULT_PROJECT}-geoguessr")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--zone", default=DEFAULT_ZONE)
    parser.add_argument("--execute", action="store_true", help="Actually invoke gcloud (default is dry-run)")
    args = parser.parse_args(argv)

    if args.action == "create":
        prior_cad = (
            float(args.prior_spend_cad)
            if args.prior_spend_cad is not None
            else float(load_ledger(DEFAULT_LEDGER_PATH)["total_cad"])
        )
        est_usd = estimate_cost_usd(args.machine_type, args.max_minutes)
        print(f"Estimated max cost: ${est_usd:.2f} USD (~${est_usd * USD_TO_CAD:.2f} CAD)")
        cmd = build_create_vm_cmd(
            args.name,
            args.machine_type,
            args.max_minutes,
            max_cost_usd=args.max_cost_usd,
            accelerator=args.accelerator,
            boot_disk_gb=args.boot_disk_gb,
            project=args.project,
            zone=args.zone,
            image_family=args.image_family,
            image_project=args.image_project,
            termination_action=args.termination_action,
            startup_script_file=args.startup_script_file,
            prior_spend_cad=prior_cad,
            hard_cap_cad=args.hard_cap_cad,
        )
    elif args.action == "stop":
        cmd = build_stop_vm_cmd(args.name, project=args.project, zone=args.zone)
    elif args.action == "delete":
        cmd = build_delete_vm_cmd(args.name, project=args.project, zone=args.zone)
    else:
        cmd = build_bucket_cmd(args.bucket, project=args.project, location=DEFAULT_REGION)

    print(" ".join(cmd))
    if args.execute:
        gcloud = shutil.which("gcloud") or shutil.which("gcloud.cmd")
        if not gcloud:
            raise FileNotFoundError("gcloud CLI not found on PATH")
        subprocess.run([gcloud, *cmd[1:]], check=True)


if __name__ == "__main__":
    main()

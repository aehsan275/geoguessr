import argparse
import shutil
import subprocess

DEFAULT_PROJECT = "project-7c68856f-e234-47cc-b2a"
DEFAULT_REGION = "us-central1"
DEFAULT_ZONE = "us-central1-a"
DEFAULT_GPU_IMAGE_FAMILY = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580"
USD_TO_CAD = 1.42
HOURLY_USD = {
    "c3-standard-8": 0.12,
    "e2-standard-8": 0.09,
    "a2-highgpu-1g": 1.25,
}


def estimate_cost_usd(machine_type: str, max_minutes: int) -> float:
    """Return conservative worst-case USD cost for `max_minutes` on `machine_type`."""
    if max_minutes <= 0:
        raise ValueError(f"max_minutes must be positive, got {max_minutes}")
    if machine_type not in HOURLY_USD:
        raise ValueError(f"Unknown machine_type {machine_type!r}; allowed: {sorted(HOURLY_USD)}")
    return round(HOURLY_USD[machine_type] * (max_minutes / 60.0), 4)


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
) -> list[str]:
    """Build a cost-capped Spot `gcloud compute instances create` command."""
    est_usd = estimate_cost_usd(machine_type, max_minutes)
    if est_usd > max_cost_usd:
        raise ValueError(
            f"Estimated cost ${est_usd:.2f} USD exceeds max_cost_usd=${max_cost_usd:.2f}; lower --max-minutes"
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
    parser.add_argument("--accelerator", default=None)
    parser.add_argument("--bucket", default=f"{DEFAULT_PROJECT}-geoguessr")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--zone", default=DEFAULT_ZONE)
    parser.add_argument("--execute", action="store_true", help="Actually invoke gcloud (default is dry-run)")
    args = parser.parse_args(argv)

    if args.action == "create":
        est_usd = estimate_cost_usd(args.machine_type, args.max_minutes)
        print(f"Estimated max cost: ${est_usd:.2f} USD (~${est_usd * USD_TO_CAD:.2f} CAD)")
        cmd = build_create_vm_cmd(
            args.name,
            args.machine_type,
            args.max_minutes,
            max_cost_usd=args.max_cost_usd,
            accelerator=args.accelerator,
            project=args.project,
            zone=args.zone,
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

import importlib
import sys

COMMANDS = {
    "splits": "data.prepare_splits",
    "geocells": "data.build_geocells",
    "pack": "data.pack_images",
    "pack-gsv": "data.pack_gsv",
    "pack-blalexa": "data.pack_blalexa",
    "smoke": "instinct.smoke_test",
    "train-instinct": "instinct.train_instinct",
    "eval-instinct": "instinct.infer_candidates",
    "eval-ensemble": "instinct.ensemble",
    "train-active-zoom": "instinct.train_active_zoom",
    "eval-active-zoom": "instinct.eval_active_zoom",
    "model-soup": "instinct.model_soup",
    "knn": "instinct.knn_retrieval",
    "select-detective": "detective.select_samples",
    "eval-detective": "detective.eval_detective",
    "train-sft": "detective.train_sft",
    "train-grpo": "detective.train_grpo",
    "export-duel-pack": "eval.export_duel_pack",
    "audit-weaknesses": "eval.audit_weaknesses",
    "predict": "serve.predict",
    "serve": "serve.web_app",
    "budget": "infra.budget",
    "gcp": "infra.gcp_vm",
}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help") or args[0] not in COMMANDS:
        names = "|".join(COMMANDS)
        print(f"usage: python main.py <{names}> [args...]")
        return 0 if args and args[0] in ("-h", "--help") else 2
    mod = importlib.import_module(COMMANDS[args[0]])
    mod.main(args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

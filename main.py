import sys

from data.build_geocells import main as geocells_main
from data.pack_images import main as pack_main
from data.prepare_splits import main as splits_main
from infra.gcp_vm import main as gcp_main
from instinct.smoke_test import main as smoke_main

COMMANDS = {
    "splits": splits_main,
    "geocells": geocells_main,
    "pack": pack_main,
    "smoke": smoke_main,
    "gcp": gcp_main,
}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help") or args[0] not in COMMANDS:
        names = "|".join(COMMANDS)
        print(f"usage: python main.py <{names}> [args...]")
        return 0 if args and args[0] in ("-h", "--help") else 2
    COMMANDS[args[0]](args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
